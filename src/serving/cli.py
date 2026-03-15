"""
Submission pipeline for the Kaggle PII-detection competition.

Provides the building blocks to:
1. Build a :class:`HybridPredictor` from command-line / config arguments
   without needing a trained model (rules-only mode works out of the box).
2. Read a test CSV (columns: ``id``, ``text``).
3. Run inference on every row.
4. Format predictions as Python-repr span lists — the format expected by
   the leaderboard scorer.
5. Validate the submission dataframe before saving.
6. Write the final CSV (columns: ``id``, ``target``).

Typical flow
────────────
    cfg = SubmissionConfig(
        input_file="data/raw/private_test_dataset.csv",
        output_file="submission.csv",
        mode="rules_only",
    )
    predictor = PredictorFactory.build(cfg)
    pipeline  = SubmissionPipeline(predictor, cfg)
    result_df = pipeline.execute()
"""

from __future__ import annotations

import ast
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import pandas as pd
from loguru import logger
from tqdm import tqdm

from src.data.preprocess import EntitySpan
from src.pipeline.conflict_resolver import (
    DEFAULT_RULES_PRIORITY_LABELS,
    OverlapStrategy,
    ResolverConfig,
)
from src.pipeline.predictor import HybridPredictor, PredictorConfig, PredictorMode


# ---------------------------------------------------------------------------
# Prediction formatting
# ---------------------------------------------------------------------------


def format_prediction(spans: Sequence[EntitySpan]) -> str:
    """Serialise a span list to the competition target string format.

    The output is a Python-repr list of 3-tuples:
    ``[(start, end, 'Label'), ...]`` or ``[]`` when no PII is detected.

    The spans are assumed to already be sorted by ``(start, end, label)``
    (which is guaranteed by :class:`~src.pipeline.predictor.HybridPredictor`).

    Parameters
    ----------
    spans:
        Sequence of :class:`~src.data.preprocess.EntitySpan` objects.

    Returns
    -------
    str
        Python-repr string, e.g. ``"[(0, 5, 'ФИО'), (10, 20, 'Email')]"``.
    """
    if not spans:
        return "[]"
    tuples = [(s.start, s.end, s.label) for s in spans]
    return repr(tuples)


# ---------------------------------------------------------------------------
# Submission validation
# ---------------------------------------------------------------------------


def validate_submission(
    df: pd.DataFrame,
    *,
    id_col: str = "id",
    target_col: str = "Prediction",
    expected_ids: Sequence[int | str] | None = None,
) -> list[str]:
    """Validate a submission dataframe.  Returns a list of error messages.

    Checks performed
    ────────────────
    * Required columns exist.
    * No duplicate IDs.
    * All expected IDs present (when *expected_ids* is given).
    * Every ``target`` value is a parseable Python literal representing a
      list of ``(int, int, str)`` 3-tuples with ``start < end``.
    * Spans within a row are non-overlapping and sorted by start.

    Parameters
    ----------
    df:
        The submission dataframe to validate.
    id_col:
        Name of the ID column (default ``"id"``).
    target_col:
        Name of the target column (default ``"target"``).
    expected_ids:
        When provided, checks that every expected ID appears in the
        submission exactly once.

    Returns
    -------
    list[str]
        Empty list ⟹ submission is valid.
    """
    errors: list[str] = []

    # ── Column presence ───────────────────────────────────────────────────────
    if id_col not in df.columns:
        errors.append(f"Missing required column: {id_col!r}")
    if target_col not in df.columns:
        errors.append(f"Missing required column: {target_col!r}")
    if errors:
        return errors  # further checks would fail

    # ── Duplicate IDs ─────────────────────────────────────────────────────────
    dup_mask = df[id_col].duplicated()
    if dup_mask.any():
        dups = df.loc[dup_mask, id_col].tolist()
        errors.append(f"Duplicate IDs found: {dups}")

    # ── Missing expected IDs ──────────────────────────────────────────────────
    if expected_ids is not None:
        present = set(df[id_col].tolist())
        missing = [i for i in expected_ids if i not in present]
        if missing:
            errors.append(f"Missing IDs in submission ({len(missing)}): {missing[:10]}…")

    # ── Per-row target format ─────────────────────────────────────────────────
    for pos, (_, row) in enumerate(df.iterrows()):
        raw = str(row[target_col])
        try:
            parsed = ast.literal_eval(raw)
        except (ValueError, SyntaxError) as exc:
            errors.append(f"Row {pos} (id={row[id_col]}): cannot parse target: {exc}")
            continue

        if not isinstance(parsed, list):
            errors.append(
                f"Row {pos} (id={row[id_col]}): target must be a list, got {type(parsed).__name__}"
            )
            continue

        prev_end = -1
        for i, span in enumerate(parsed):
            if not isinstance(span, (tuple, list)) or len(span) != 3:
                errors.append(
                    f"Row {pos} (id={row[id_col]}): span[{i}] must be a 3-element tuple"
                )
                continue

            s, e, label = span
            if not isinstance(s, int):
                errors.append(
                    f"Row {pos} (id={row[id_col]}): span[{i}].start must be int, got {type(s).__name__}"
                )
            if not isinstance(e, int):
                errors.append(
                    f"Row {pos} (id={row[id_col]}): span[{i}].end must be int, got {type(e).__name__}"
                )
            if not isinstance(label, str):
                errors.append(
                    f"Row {pos} (id={row[id_col]}): span[{i}].label must be str, got {type(label).__name__}"
                )
            if isinstance(s, int) and isinstance(e, int):
                if s < 0:
                    errors.append(
                        f"Row {pos} (id={row[id_col]}): span[{i}].start < 0 ({s})"
                    )
                if e <= s:
                    errors.append(
                        f"Row {pos} (id={row[id_col]}): span[{i}].end <= start ({e} <= {s})"
                    )
                if s < prev_end:
                    errors.append(
                        f"Row {pos} (id={row[id_col]}): span[{i}] overlaps previous span"
                    )
                prev_end = e

    return errors


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class SubmissionConfig:
    """All parameters for :class:`SubmissionPipeline`.

    Attributes
    ----------
    input_file:
        Path to the test CSV (must contain ``id_col`` and ``text_col``).
    output_file:
        Where to write the submission CSV.
    mode:
        ``"rules_only"`` (default), ``"model_only"``, or ``"hybrid"``.
    model_path:
        Path to a trained HuggingFace token-classification model directory.
        Required when *mode* is ``"model_only"`` or ``"hybrid"``.
    batch_size:
        Number of texts per batch passed to ``batch_predict``.
    id_col:
        Name of the ID column in the test CSV.
    text_col:
        Name of the text column in the test CSV.
    target_col:
        Name of the prediction column in the output CSV.
    encoding:
        File encoding for reading the CSV (default ``"utf-8"``).
    strategy:
        Overlap resolution strategy for :class:`ConflictResolver`.
        One of ``"confidence"``, ``"longest"``, ``"shortest"``,
        ``"label_priority"``.
    min_confidence:
        Minimum span confidence to include in the output.
    rules_priority_labels:
        Labels for which rule-source spans unconditionally win.
        ``None`` uses the project-wide defaults.
    validate_output:
        Run :func:`validate_submission` after inference and log any warnings.
    show_progress:
        Display a ``tqdm`` progress bar during inference.
    """

    input_file: str
    output_file: str
    mode: PredictorMode = "rules_only"
    model_path: str | None = None
    model_type: str = "tokencls"
    """NER model backend: ``"tokencls"`` (HuggingFace BIO) or ``"gliner"``."""
    batch_size: int = 64
    id_col: str = "id"
    text_col: str = "text"
    target_col: str = "Prediction"
    encoding: str = "utf-8"
    strategy: str = "confidence"
    min_confidence: float = 0.0
    rules_priority_labels: frozenset[str] | None = None
    validate_output: bool = True
    show_progress: bool = True


# ---------------------------------------------------------------------------
# Predictor factory
# ---------------------------------------------------------------------------


class PredictorFactory:
    """Build a :class:`HybridPredictor` from a :class:`SubmissionConfig`.

    This factory is intentionally **lazy** about loading the model: the
    ``TokenClsAdapter`` uses ``_ensure_loaded()`` on first call, so the
    model weights are only pulled into memory when inference actually starts.
    """

    @staticmethod
    def build(cfg: SubmissionConfig) -> HybridPredictor:
        """Construct a :class:`HybridPredictor` from submission config.

        Parameters
        ----------
        cfg:
            Submission configuration.

        Returns
        -------
        HybridPredictor
            Ready-to-use predictor (model not yet loaded for GPU adapters).

        Raises
        ------
        ValueError
            When ``model_path`` is missing for model-requiring modes.
        """
        from src.rules.recognizers import RulesPipeline  # local import avoids heavy load at import

        rules = None
        model = None

        if cfg.mode in ("rules_only", "hybrid"):
            rules = RulesPipeline()
            logger.info("Rules pipeline: {} recognizers", len(rules._recognizers))

        model_list: list = []

        if cfg.mode in ("model_only", "hybrid"):
            model_type = (cfg.model_type or "tokencls").lower()

            if model_type == "spacy+gliner":
                # High-recall cascade: SpaCy (fast) + GLiNER (zero-shot)
                from src.models.spacy_adapter import SpaCyAdapter, SpaCyConfig  # noqa: PLC0415
                from src.models.gliner_adapter import GLiNERAdapter, GLiNERConfig  # noqa: PLC0415

                spacy_model = SpaCyAdapter(SpaCyConfig())
                model_list.append(spacy_model)
                logger.info("SpaCy adapter added (ru_core_news_lg)")

                gliner_path = cfg.model_path or "urchade/gliner_multi-v2.1"
                gliner_model = GLiNERAdapter(GLiNERConfig(model_name_or_path=gliner_path))
                model_list.append(gliner_model)
                logger.info("GLiNER adapter added: {!r}", gliner_path)

            elif model_type == "spacy":
                from src.models.spacy_adapter import SpaCyAdapter, SpaCyConfig  # noqa: PLC0415

                spacy_model = SpaCyAdapter(SpaCyConfig())
                model_list.append(spacy_model)
                logger.info("SpaCy adapter added (ru_core_news_lg)")

            elif model_type == "gliner":
                if not cfg.model_path:
                    raise ValueError(
                        "model_type='gliner' requires 'model_path' in SubmissionConfig."
                    )
                from src.models.gliner_adapter import GLiNERAdapter, GLiNERConfig  # noqa: PLC0415

                gliner_model = GLiNERAdapter(GLiNERConfig(model_name_or_path=cfg.model_path))
                model_list.append(gliner_model)
                logger.info("GLiNER adapter: {!r}", cfg.model_path)

            else:
                # Default: tokencls
                if not cfg.model_path:
                    raise ValueError(
                        f"model_type='tokencls' requires 'model_path' in SubmissionConfig."
                    )
                from src.models.tokencls_adapter import TokenClsAdapter, TokenClsConfig  # noqa: PLC0415

                tokencls_model = TokenClsAdapter(TokenClsConfig(model_name_or_path=cfg.model_path))
                model_list.append(tokencls_model)
                logger.info("TokenCls adapter: {!r}", cfg.model_path)

        priority_labels = (
            cfg.rules_priority_labels
            if cfg.rules_priority_labels is not None
            else DEFAULT_RULES_PRIORITY_LABELS
        )

        pred_cfg = PredictorConfig(
            mode=cfg.mode,
            refine_boundaries=True,
            resolver=ResolverConfig(
                strategy=OverlapStrategy(cfg.strategy),
                min_confidence=cfg.min_confidence,
                rules_priority_labels=priority_labels,
            ),
        )
        return HybridPredictor(
            rules=rules,
            models=model_list if model_list else None,
            config=pred_cfg,
        )


# ---------------------------------------------------------------------------
# Submission pipeline
# ---------------------------------------------------------------------------


class SubmissionPipeline:
    """End-to-end pipeline: test CSV → predictions → submission CSV.

    Parameters
    ----------
    predictor:
        Any object with a ``batch_predict(texts) -> list[list[EntitySpan]]``
        method.  Typically built via :class:`PredictorFactory`.
    config:
        Submission configuration.
    """

    def __init__(self, predictor: HybridPredictor, config: SubmissionConfig) -> None:
        self.predictor = predictor
        self.config = config

    # ------------------------------------------------------------------
    # I/O helpers
    # ------------------------------------------------------------------

    def read_input(self) -> pd.DataFrame:
        """Load and minimally validate the test CSV."""
        path = Path(self.config.input_file)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")

        # Detect separator from extension
        sep = "\t" if path.suffix in (".tsv", ".tab") else ","
        df = pd.read_csv(path, sep=sep, encoding=self.config.encoding)

        # Validate required columns
        for col in (self.config.id_col, self.config.text_col):
            if col not in df.columns:
                raise ValueError(
                    f"Required column {col!r} not found in {path}. "
                    f"Available columns: {df.columns.tolist()}"
                )

        logger.info("Loaded {} rows from {}", len(df), path)
        return df

    def save_output(self, df: pd.DataFrame) -> None:
        """Write the submission CSV."""
        out = Path(self.config.output_file)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False, encoding=self.config.encoding)
        logger.info("Submission saved → {}", out)

    # ------------------------------------------------------------------
    # Core pipeline
    # ------------------------------------------------------------------

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run inference on *df* and return the submission dataframe.

        Parameters
        ----------
        df:
            Input dataframe with ``id`` and ``text`` columns.

        Returns
        -------
        pd.DataFrame
            Two-column dataframe: ``id`` and ``target``.
        """
        cfg = self.config
        texts: list[str] = df[cfg.text_col].fillna("").tolist()
        ids = df[cfg.id_col].tolist()

        targets: list[str] = []
        t0 = time.perf_counter()

        # Process in batches with optional progress bar
        batch_size = max(1, cfg.batch_size)
        batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]

        iterator = tqdm(batches, desc="Inference", unit="batch") if cfg.show_progress else batches

        for batch in iterator:
            spans_list = self.predictor.batch_predict(batch)
            targets.extend(format_prediction(spans) for spans in spans_list)

        elapsed = time.perf_counter() - t0
        logger.info(
            "Inference done: {} texts in {:.1f}s ({:.0f} texts/s)",
            len(texts),
            elapsed,
            len(texts) / max(elapsed, 1e-9),
        )

        return pd.DataFrame({cfg.id_col: ids, cfg.target_col: targets})

    def execute(self) -> pd.DataFrame:
        """Full pipeline: read → predict → validate → save.

        Returns
        -------
        pd.DataFrame
            The final submission dataframe (also written to disk).
        """
        df_in = self.read_input()
        df_out = self.run(df_in)

        if self.config.validate_output:
            expected_ids = df_in[self.config.id_col].tolist()
            errors = validate_submission(
                df_out,
                id_col=self.config.id_col,
                target_col=self.config.target_col,
                expected_ids=expected_ids,
            )
            if errors:
                logger.warning(
                    "Submission validation found {} issue(s):", len(errors)
                )
                for err in errors:
                    logger.warning("  • {}", err)
            else:
                logger.info("Submission validation passed ({} rows).", len(df_out))

        self.save_output(df_out)
        return df_out
