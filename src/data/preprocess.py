"""
Dataset preprocessing: raw records → validated internal format + statistics.

Pipeline
────────
    RawRecord (from loaders.py)
        │
        ▼
    validate_span()        — check offsets are in-bounds, end > start
        │
        ▼
    EntitySpan             — typed, validated span
        │
        ▼
    ProcessedDocument      — text + list[EntitySpan]
        │
        ▼
    DatasetStats           — row counts, category frequencies, length stats

Usage
─────
    from src.data.loaders import TsvDatasetLoader
    from src.data.preprocess import Preprocessor

    loader = TsvDatasetLoader("data/raw/train_dataset.tsv")
    records = loader.as_records()

    pp = Preprocessor()
    docs, stats = pp.run(records)
    stats.print()

    # Export to JSONL
    pp.to_jsonl(docs, "data/processed/train.jsonl")
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from src.data.loaders import RawRecord
from src.schema.entities import SpanList
from src.utils.text import normalize_text


# ---------------------------------------------------------------------------
# Typed span for internal use
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EntitySpan:
    """Validated PII span in character-offset coordinates."""

    start: int
    end: int
    label: str

    def to_tuple(self) -> tuple[int, int, str]:
        return (self.start, self.end, self.label)

    def length(self) -> int:
        return self.end - self.start

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError(f"start must be >= 0, got {self.start}")
        if self.end <= self.start:
            raise ValueError(
                f"end ({self.end}) must be > start ({self.start})"
            )


# ---------------------------------------------------------------------------
# Processed document
# ---------------------------------------------------------------------------


@dataclass
class ProcessedDocument:
    """One fully-validated dataset example."""

    doc_id: str
    text: str
    entities: list[EntitySpan]

    @property
    def spans(self) -> SpanList:
        return [e.to_tuple() for e in self.entities]

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "text": self.text,
            "entities": [
                {"start": e.start, "end": e.end, "label": e.label}
                for e in self.entities
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProcessedDocument":
        entities = [
            EntitySpan(start=e["start"], end=e["end"], label=e["label"])
            for e in data.get("entities", [])
        ]
        return cls(
            doc_id=data.get("doc_id", ""),
            text=data["text"],
            entities=entities,
        )


# ---------------------------------------------------------------------------
# Dataset statistics
# ---------------------------------------------------------------------------


@dataclass
class DatasetStats:
    """Descriptive statistics for a preprocessed dataset."""

    total_rows: int = 0
    empty_rows: int = 0       # rows with no entities
    invalid_rows: int = 0     # rows dropped due to validation errors
    total_entities: int = 0
    category_freq: Counter[str] = field(default_factory=Counter)
    text_lengths: list[int] = field(default_factory=list)

    @property
    def non_empty_rows(self) -> int:
        return self.total_rows - self.empty_rows

    @property
    def avg_text_length(self) -> float:
        return statistics.mean(self.text_lengths) if self.text_lengths else 0.0

    @property
    def median_text_length(self) -> float:
        return float(statistics.median(self.text_lengths)) if self.text_lengths else 0.0

    @property
    def avg_entities_per_doc(self) -> float:
        return self.total_entities / self.total_rows if self.total_rows else 0.0

    def print(self) -> None:
        """Print a human-readable summary to stdout."""
        try:
            from rich.console import Console
            from rich.table import Table

            console = Console()
            console.print(f"\n[bold cyan]Dataset Statistics[/bold cyan]")
            console.print(f"  Total rows:            {self.total_rows}")
            console.print(f"  Rows with entities:    {self.non_empty_rows}")
            console.print(f"  Empty rows:            {self.empty_rows}")
            console.print(f"  Invalid/dropped rows:  {self.invalid_rows}")
            console.print(f"  Total entities:        {self.total_entities}")
            console.print(f"  Avg entities / doc:    {self.avg_entities_per_doc:.2f}")
            console.print(f"  Avg text length:       {self.avg_text_length:.1f} chars")
            console.print(f"  Median text length:    {self.median_text_length:.1f} chars")

            if self.category_freq:
                table = Table(title="Category Frequencies", show_lines=False)
                table.add_column("Category", style="cyan")
                table.add_column("Count", justify="right")
                table.add_column("%", justify="right")
                for cat, cnt in self.category_freq.most_common():
                    pct = 100.0 * cnt / self.total_entities if self.total_entities else 0.0
                    table.add_row(cat, str(cnt), f"{pct:.1f}%")
                console.print(table)

        except ImportError:
            print("\nDataset Statistics")
            print(f"  Total rows:         {self.total_rows}")
            print(f"  Rows with entities: {self.non_empty_rows}")
            print(f"  Empty rows:         {self.empty_rows}")
            print(f"  Invalid rows:       {self.invalid_rows}")
            print(f"  Total entities:     {self.total_entities}")
            print(f"  Avg text length:    {self.avg_text_length:.1f}")
            if self.category_freq:
                print("\nCategory Frequencies:")
                for cat, cnt in self.category_freq.most_common():
                    print(f"  {cat:<40} {cnt:>6}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_rows": self.total_rows,
            "empty_rows": self.empty_rows,
            "invalid_rows": self.invalid_rows,
            "total_entities": self.total_entities,
            "avg_text_length": self.avg_text_length,
            "median_text_length": self.median_text_length,
            "avg_entities_per_doc": self.avg_entities_per_doc,
            "category_freq": dict(self.category_freq),
        }


# ---------------------------------------------------------------------------
# Span validator
# ---------------------------------------------------------------------------


class SpanValidationError(ValueError):
    """Raised when a span fails validation against its document text."""


def validate_span(
    span: tuple[int, int, str],
    text: str,
    *,
    row_idx: int = -1,
) -> EntitySpan:
    """Validate a raw span tuple against *text*.

    Checks:
    - start >= 0
    - end > start
    - end <= len(text)
    - label is a non-empty string

    Parameters
    ----------
    span:
        ``(start, end, label)`` tuple.
    text:
        The source text the span refers to.
    row_idx:
        Row number for error messages.

    Returns
    -------
    EntitySpan
        Validated span.

    Raises
    ------
    SpanValidationError
        On any validation failure.
    """
    start, end, label = span
    prefix = f"Row {row_idx}: " if row_idx >= 0 else ""

    if not isinstance(label, str) or not label.strip():
        raise SpanValidationError(f"{prefix}label must be a non-empty string, got {label!r}")
    if start < 0:
        raise SpanValidationError(f"{prefix}start={start} < 0")
    if end <= start:
        raise SpanValidationError(f"{prefix}end={end} <= start={start}")
    if end > len(text):
        raise SpanValidationError(
            f"{prefix}end={end} > len(text)={len(text)} for label={label!r}"
        )

    return EntitySpan(start=start, end=end, label=label.strip())


# ---------------------------------------------------------------------------
# Preprocessor
# ---------------------------------------------------------------------------


class Preprocessor:
    """Convert raw loaded records into validated :class:`ProcessedDocument` objects.

    Parameters
    ----------
    normalize:
        Apply Unicode NFC normalisation to text before processing.
    drop_invalid_spans:
        When True (default), invalid spans are dropped and a warning is logged.
        When False, any invalid span causes the entire document to be dropped.
    """

    def __init__(
        self,
        *,
        normalize: bool = True,
        drop_invalid_spans: bool = True,
    ) -> None:
        self.normalize = normalize
        self.drop_invalid_spans = drop_invalid_spans

    def process_record(
        self,
        record: RawRecord,
    ) -> ProcessedDocument | None:
        """Process a single :class:`RawRecord` into a :class:`ProcessedDocument`.

        Returns ``None`` when the record is entirely invalid.
        """
        text = normalize_text(record.text) if self.normalize else record.text

        valid_spans: list[EntitySpan] = []
        for raw_span in record.entities:
            try:
                span = validate_span(raw_span, text, row_idx=record.row_idx)
                valid_spans.append(span)
            except SpanValidationError as exc:
                if self.drop_invalid_spans:
                    logger.warning("Dropping span {} — {}", raw_span, exc)
                else:
                    logger.warning("Dropping document {} — {}", record.row_idx, exc)
                    return None

        return ProcessedDocument(
            doc_id=str(record.row_idx),
            text=text,
            entities=valid_spans,
        )

    def run(
        self,
        records: list[RawRecord],
    ) -> tuple[list[ProcessedDocument], DatasetStats]:
        """Process a full list of records and collect statistics.

        Parameters
        ----------
        records:
            Output of :class:`~src.data.loaders.TsvDatasetLoader`.

        Returns
        -------
        tuple[list[ProcessedDocument], DatasetStats]
            Validated documents and descriptive statistics.
        """
        docs: list[ProcessedDocument] = []
        stats = DatasetStats()

        for record in records:
            doc = self.process_record(record)
            if doc is None:
                stats.invalid_rows += 1
                continue

            stats.total_rows += 1
            stats.text_lengths.append(len(doc.text))

            if not doc.entities:
                stats.empty_rows += 1
            else:
                stats.total_entities += len(doc.entities)
                for span in doc.entities:
                    stats.category_freq[span.label] += 1

            docs.append(doc)

        logger.info(
            "Preprocessed {} docs — {} valid, {} empty, {} invalid",
            len(records), len(docs), stats.empty_rows, stats.invalid_rows,
        )
        return docs, stats

    # ------------------------------------------------------------------
    # JSONL export / import
    # ------------------------------------------------------------------

    @staticmethod
    def to_jsonl(docs: list[ProcessedDocument], path: str | Path) -> None:
        """Write documents to a JSONL file (one JSON object per line)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            for doc in docs:
                fh.write(json.dumps(doc.to_dict(), ensure_ascii=False) + "\n")
        logger.info("Saved {} documents → {}", len(docs), out)

    @staticmethod
    def from_jsonl(path: str | Path) -> list[ProcessedDocument]:
        """Load documents from a JSONL file written by :meth:`to_jsonl`."""
        docs: list[ProcessedDocument] = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    docs.append(ProcessedDocument.from_dict(json.loads(line)))
        logger.info("Loaded {} documents ← {}", len(docs), path)
        return docs
