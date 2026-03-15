"""
TSV dataset loader for PII-annotated corpora.

Expected TSV format
───────────────────
The file is tab-separated with **no header row** (or an optional header that
is auto-detected).  Each row contains at least two columns:

    <text>  <entities_repr>

where ``<entities_repr>`` is either:
- a Python-repr list of tuples: ``[(71, 75, 'Category'), (82, 88, 'Cat2')]``
- an empty list literal:         ``[]``
- an empty / whitespace string   (treated as no entities)

Additional columns are ignored.

The loader is deliberately lenient: rows with unparseable entity columns are
logged as warnings and skipped (or kept with an empty entity list, depending
on ``on_error``).

Usage
─────
    from src.data.loaders import TsvDatasetLoader

    loader = TsvDatasetLoader("data/raw/train_dataset.tsv")
    df = loader.load()               # pandas DataFrame
    records = loader.as_records()    # list[RawRecord]
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Literal

import pandas as pd
from loguru import logger

from src.schema.entities import SpanList

# ---------------------------------------------------------------------------
# Internal record type (pre-validation)
# ---------------------------------------------------------------------------

OnError = Literal["skip", "empty", "raise"]


@dataclass
class RawRecord:
    """One row from the TSV before full validation."""

    row_idx: int
    text: str
    raw_entities: str            # original string from the TSV column
    entities: SpanList           # parsed (start, end, label) tuples
    parse_error: str | None = field(default=None, repr=False)


# ---------------------------------------------------------------------------
# Entity column parser
# ---------------------------------------------------------------------------

_TUPLE_PATTERN = re.compile(
    r"\(\s*(\d+)\s*,\s*(\d+)\s*,\s*['\"](.+?)['\"](?:\s*,\s*)?\s*\)"
)


def parse_entities_column(raw: str) -> SpanList:
    """Parse a single TSV entity column into a list of (start, end, label) tuples.

    Supports two strategies in order:

    1. ``ast.literal_eval`` — handles valid Python list literals exactly.
    2. Regex fallback — extracts ``(int, int, str)`` tuples even from
       slightly malformed strings.

    Parameters
    ----------
    raw:
        Raw string value from the entity column.

    Returns
    -------
    SpanList
        Possibly empty list of ``(start, end, label)`` tuples.

    Raises
    ------
    ValueError
        When the string cannot be parsed by either strategy.
    """
    raw = raw.strip()
    if not raw or raw in ("[]", "None", "nan"):
        return []

    # Strategy 1: ast.literal_eval
    try:
        value = ast.literal_eval(raw)
        if not isinstance(value, list):
            raise ValueError(f"Expected list, got {type(value).__name__}")
        spans: SpanList = []
        for item in value:
            if (
                isinstance(item, (list, tuple))
                and len(item) == 3
                and isinstance(item[0], int)
                and isinstance(item[1], int)
                and isinstance(item[2], str)
            ):
                spans.append((int(item[0]), int(item[1]), str(item[2])))
            else:
                raise ValueError(f"Unexpected span format: {item!r}")
        return spans
    except (ValueError, SyntaxError, TypeError):
        pass

    # Strategy 2: regex extraction
    matches = _TUPLE_PATTERN.findall(raw)
    if matches:
        return [(int(s), int(e), lbl) for s, e, lbl in matches]

    raise ValueError(f"Cannot parse entity column: {raw!r}")


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


class TsvDatasetLoader:
    """Load and lightly validate a PII-annotated TSV file.

    Parameters
    ----------
    path:
        Path to the ``.tsv`` file.
    text_col:
        Column index (0-based) or name for the text field.
    entities_col:
        Column index (0-based) or name for the entity annotations.
    sep:
        Column separator (default: tab).
    has_header:
        ``True``  — first row is a header.
        ``False`` — no header (default; safe for most NLP datasets).
        ``None``  — auto-detect: header only when the first cell is a short
                    purely alpha-only token AND the file has at least two rows.
    on_error:
        What to do when the entity column cannot be parsed:
        - ``"skip"``  — drop the row (default)
        - ``"empty"`` — keep the row with an empty entity list
        - ``"raise"`` — propagate the exception
    encoding:
        File encoding (default: utf-8).
    """

    def __init__(
        self,
        path: str | Path,
        *,
        text_col: int | str = 0,
        entities_col: int | str = 1,
        sep: str = "\t",
        has_header: bool | None = False,
        on_error: OnError = "skip",
        encoding: str = "utf-8",
    ) -> None:
        self.path = Path(path)
        self.text_col = text_col
        self.entities_col = entities_col
        self.sep = sep
        self.has_header = has_header
        self.on_error = on_error
        self.encoding = encoding

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self) -> pd.DataFrame:
        """Load TSV and return a validated ``DataFrame``.

        Columns in the returned frame:
            - ``text``         (str)
            - ``entities_raw`` (str)   — original entity column value
            - ``entities``     (object) — list of ``(start, end, label)`` tuples
            - ``row_idx``      (int)   — original 0-based row index
            - ``parse_error``  (str | None)
        """
        raw_df = self._read_tsv()
        return self._build_dataframe(raw_df)

    def as_records(self) -> list[RawRecord]:
        """Load TSV and return a list of :class:`RawRecord` objects."""
        df = self.load()
        records: list[RawRecord] = []
        for _, row in df.iterrows():
            records.append(
                RawRecord(
                    row_idx=int(row["row_idx"]),
                    text=str(row["text"]),
                    raw_entities=str(row["entities_raw"]),
                    entities=row["entities"],
                    parse_error=row["parse_error"],
                )
            )
        return records

    def iter_records(self) -> Iterator[RawRecord]:
        """Memory-efficient row-by-row iteration."""
        yield from self.as_records()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _detect_header(self, path: Path) -> int | None:
        """Return pandas ``header`` argument: 0 = first row is header, None = no header."""
        if self.has_header is True:
            return 0
        if self.has_header is False:
            return None

        # Auto-detect (has_header=None): read first two lines
        with open(path, encoding=self.encoding) as fh:
            first_line = fh.readline()
            second_line = fh.readline()

        # Single-line file: treat as data
        if not second_line.strip():
            return None

        first_cell = first_line.split(self.sep)[0].strip().strip('"').strip("'")

        # Any digit or bracket → almost certainly a data value, not a column name
        if any(ch.isdigit() or ch in "[(" for ch in first_cell):
            return None
        # Long text is always data
        if len(first_cell) > 40:
            return None

        # Short alpha-only cell that could be a column name
        return 0

    def _read_tsv(self) -> pd.DataFrame:
        if not self.path.exists():
            raise FileNotFoundError(f"TSV file not found: {self.path}")

        header = self._detect_header(self.path)
        df = pd.read_csv(
            self.path,
            sep=self.sep,
            header=header,
            dtype=str,
            keep_default_na=False,
            encoding=self.encoding,
        )
        logger.debug(
            "Loaded TSV {} — {} rows × {} cols (header={})",
            self.path.name, len(df), len(df.columns), header,
        )
        return df

    def _resolve_col(self, df: pd.DataFrame, col: int | str) -> str:
        """Return column name regardless of whether ``col`` is an int or str."""
        if isinstance(col, int):
            return df.columns[col]
        if col not in df.columns:
            raise KeyError(f"Column {col!r} not found. Available: {list(df.columns)}")
        return col

    def _build_dataframe(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        text_col = self._resolve_col(raw_df, self.text_col)
        ent_col = self._resolve_col(raw_df, self.entities_col)

        rows: list[dict[str, Any]] = []
        n_skipped = 0

        for row_idx, row in raw_df.iterrows():
            text = str(row[text_col]).strip()
            raw_ent = str(row[ent_col]).strip()
            parse_error: str | None = None
            entities: SpanList = []

            try:
                entities = parse_entities_column(raw_ent)
            except ValueError as exc:
                parse_error = str(exc)
                if self.on_error == "raise":
                    raise
                if self.on_error == "skip":
                    logger.warning(
                        "Row {}: skipping — entity parse error: {}", row_idx, exc
                    )
                    n_skipped += 1
                    continue
                # on_error == "empty": keep row with empty list
                logger.warning(
                    "Row {}: keeping with empty entities — parse error: {}", row_idx, exc
                )

            rows.append(
                {
                    "row_idx": int(row_idx),  # type: ignore[arg-type]
                    "text": text,
                    "entities_raw": raw_ent,
                    "entities": entities,
                    "parse_error": parse_error,
                }
            )

        if n_skipped:
            logger.info(
                "Skipped {} / {} rows due to entity parse errors",
                n_skipped, len(raw_df),
            )

        return pd.DataFrame(rows)
