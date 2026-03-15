"""
Per-label confidence threshold tuning for strict micro-F1 optimization.

Overview
────────
After the hybrid predictor collects spans from rules and/or model, each span
carries a ``score`` (confidence).  Setting a per-label confidence threshold
decides which spans survive before conflict resolution.

High thresholds → higher precision, lower recall.
Low thresholds  → higher recall, lower precision.

The optimal threshold differs by label:
- Structural regex rules (email, phone, СНИЛС) fire with high confidence
  and almost never need filtering — their threshold stays near 0.
- Model-based labels (full name, address, …) may produce many borderline
  predictions — a threshold around 0.3–0.6 can improve F1 substantially.

Algorithm: coordinate descent
─────────────────────────────
Full Cartesian-product grid search is intractable for 30+ labels.
Instead we use per-label coordinate descent:

1. Start with ``current_thresholds = {label: default_threshold}``
2. Optionally run a global sweep to find a good universal starting point.
3. For each label (sorted by gold-support descending):
   a. Try each candidate value for that label, hold others fixed.
   b. Keep the candidate that maximises corpus strict micro-F1.
4. Repeat for ``n_rounds`` rounds until convergence.

Usage
─────
    from src.tuning.thresholds import ThresholdTuner

    # 1. Cache scored predictions once
    raw_preds = [predictor.predict_scored(text) for text in val_texts]

    # 2. Build tuner
    tuner = ThresholdTuner(raw_preds, gold_corpus)

    # 3. Search
    result = tuner.coordinate_descent()

    # 4. Inspect & save
    print(f"F1 improved from {result.baseline_f1:.4f} to {result.scores.f1:.4f}")
    tuner.save(result.label_thresholds, "configs/thresholds.json")
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from loguru import logger

from src.eval.metrics import NerScores
from src.eval.per_class_report import ClassReport, build_per_class_report
from src.data.preprocess import EntitySpan
from src.eval.strict_f1 import evaluate_corpus
from src.pipeline.boundary_refiner import RefinedSpan
from src.pipeline.conflict_resolver import ConflictResolver, ResolverConfig
from src.schema.entities import SpanList


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ThresholdSearchResult:
    """Output of :meth:`ThresholdTuner.coordinate_descent`."""

    label_thresholds: dict[str, float]
    """Optimised per-label thresholds (label → min_confidence)."""

    scores: NerScores
    """Corpus-level strict micro-F1 scores at the optimised thresholds."""

    per_class: list[ClassReport]
    """Per-class breakdown at the optimised thresholds."""

    baseline_f1: float
    """Micro-F1 at the starting thresholds (before search)."""

    improvement: float
    """Absolute F1 gain over baseline (can be 0 or negative)."""

    history: list[dict]
    """All ``{label, threshold, f1}`` evaluations during search."""

    elapsed_sec: float = 0.0
    """Wall-clock seconds taken by the search."""


@dataclass
class GlobalSweepResult:
    """Output of :meth:`ThresholdTuner.global_sweep`."""

    best_threshold: float
    f1_by_threshold: dict[float, float]
    scores_at_best: NerScores


# ---------------------------------------------------------------------------
# Core tuner
# ---------------------------------------------------------------------------


class ThresholdTuner:
    """Per-label confidence threshold tuner optimising strict micro-F1.

    Parameters
    ----------
    raw_preds:
        Pre-computed scored spans for each document.
        Obtain via ``predictor.predict_scored(text)`` called once and cached.
        Order must match ``gold_corpus``.
    gold_corpus:
        Ground-truth span lists ``[(start, end, label), ...]`` per document.
    resolver_config:
        Config forwarded to :class:`~src.pipeline.conflict_resolver.ConflictResolver`.
        Defaults to ``ResolverConfig()`` (confidence-based overlap resolution).
    default_threshold:
        Starting threshold for all labels.  Spans with ``score < threshold``
        are dropped before conflict resolution.
    """

    _DEFAULT_CANDIDATES: list[float] = [
        0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35,
        0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95,
    ]

    def __init__(
        self,
        raw_preds: Sequence[list[RefinedSpan]],
        gold_corpus: Sequence[SpanList],
        *,
        resolver_config: ResolverConfig | None = None,
        default_threshold: float = 0.0,
    ) -> None:
        if len(raw_preds) != len(gold_corpus):
            raise ValueError(
                f"raw_preds length ({len(raw_preds)}) != "
                f"gold_corpus length ({len(gold_corpus)})"
            )
        self._raw_preds: list[list[RefinedSpan]] = list(raw_preds)
        self._gold_corpus: list[SpanList] = list(gold_corpus)
        self._resolver = ConflictResolver(resolver_config or ResolverConfig())
        self._default_threshold = default_threshold

        # Collect all labels seen in predictions (for search space)
        self._all_labels: list[str] = sorted(
            {s.label for doc_spans in self._raw_preds for s in doc_spans}
        )
        logger.info(
            "ThresholdTuner: {} docs, {} pred labels, default_thr={:.2f}",
            len(self._raw_preds),
            len(self._all_labels),
            default_threshold,
        )

    # ------------------------------------------------------------------
    # Public API — evaluation
    # ------------------------------------------------------------------

    def filter_spans(
        self,
        spans: list[RefinedSpan],
        label_thresholds: dict[str, float],
        *,
        global_threshold: float = 0.0,
    ) -> list[RefinedSpan]:
        """Drop spans whose score falls below the per-label threshold.

        Parameters
        ----------
        spans:
            Scored spans for a single document.
        label_thresholds:
            ``{label: min_score}`` mapping.  Labels not in this dict use
            ``global_threshold``.
        global_threshold:
            Fallback threshold for labels absent from ``label_thresholds``.

        Returns
        -------
        list[RefinedSpan]
            Filtered spans, order preserved.
        """
        return [
            s for s in spans
            if s.score >= label_thresholds.get(s.label, global_threshold)
        ]

    def apply_and_evaluate(
        self,
        label_thresholds: dict[str, float] | None = None,
        *,
        global_threshold: float = 0.0,
    ) -> NerScores:
        """Apply thresholds + conflict resolution and compute strict micro-F1.

        Parameters
        ----------
        label_thresholds:
            Per-label thresholds.  ``None`` is equivalent to ``{}``.
        global_threshold:
            Fallback for labels absent from ``label_thresholds``.

        Returns
        -------
        NerScores
            Corpus-level strict micro-F1 with ``per_category`` populated.
        """
        thr = label_thresholds or {}
        pred_corpus: list[SpanList] = []

        for doc_spans in self._raw_preds:
            filtered = self.filter_spans(doc_spans, thr, global_threshold=global_threshold)
            resolved = self._resolver.resolve(filtered)
            pred_corpus.append([s.to_tuple() for s in resolved])

        return evaluate_corpus(self._gold_corpus, pred_corpus)

    # ------------------------------------------------------------------
    # Global threshold sweep
    # ------------------------------------------------------------------

    def global_sweep(
        self,
        candidates: list[float] | None = None,
        *,
        verbose: bool = True,
    ) -> GlobalSweepResult:
        """Evaluate a single shared threshold for all labels.

        Useful as a fast baseline before per-label tuning.

        Parameters
        ----------
        candidates:
            Threshold values to try.  Defaults to :attr:`_DEFAULT_CANDIDATES`.
        verbose:
            Log progress.

        Returns
        -------
        GlobalSweepResult
        """
        cands = candidates if candidates is not None else self._DEFAULT_CANDIDATES
        f1_by_thr: dict[float, float] = {}
        best_thr = cands[0]
        best_f1 = -1.0

        for thr in cands:
            scores = self.apply_and_evaluate(global_threshold=thr)
            f1 = scores.f1
            f1_by_thr[thr] = f1
            if f1 > best_f1:
                best_f1 = f1
                best_thr = thr
            if verbose:
                logger.info("  global_thr={:.2f}  F1={:.4f}  P={:.4f}  R={:.4f}",
                            thr, scores.f1, scores.precision, scores.recall)

        best_scores = self.apply_and_evaluate(global_threshold=best_thr)
        return GlobalSweepResult(
            best_threshold=best_thr,
            f1_by_threshold=f1_by_thr,
            scores_at_best=best_scores,
        )

    # ------------------------------------------------------------------
    # Coordinate descent
    # ------------------------------------------------------------------

    def coordinate_descent(
        self,
        candidates: dict[str, list[float]] | None = None,
        *,
        global_candidates: list[float] | None = None,
        n_rounds: int = 2,
        verbose: bool = True,
    ) -> ThresholdSearchResult:
        """Search for best per-label thresholds via coordinate descent.

        Steps
        ─────
        0. Compute baseline F1 at default thresholds.
        1. (Optional) Global sweep to find a good universal starting point.
        2. For each label (sorted by gold support ↓), sweep candidate values.
        3. Repeat for ``n_rounds``.

        Parameters
        ----------
        candidates:
            ``{label: [threshold, ...]}`` mapping.  Labels not present use
            :attr:`_DEFAULT_CANDIDATES`.  Pass ``{}`` to disable per-label
            search and run only the global sweep.
        global_candidates:
            Threshold values for the optional global sweep at the start.
            ``None`` skips the global sweep.
        n_rounds:
            Number of full coordinate-descent passes.
        verbose:
            Log progress per label.

        Returns
        -------
        ThresholdSearchResult
        """
        t0 = time.perf_counter()
        cands = candidates or {}
        history: list[dict] = []

        # ── Baseline ──────────────────────────────────────────────────────────
        current_thr: dict[str, float] = {
            lbl: self._default_threshold for lbl in self._all_labels
        }
        baseline_scores = self.apply_and_evaluate(current_thr)
        baseline_f1 = baseline_scores.f1
        if verbose:
            logger.info("Baseline: F1={:.4f}  P={:.4f}  R={:.4f}",
                        baseline_f1, baseline_scores.precision, baseline_scores.recall)

        # ── Global sweep (optional warm-start) ───────────────────────────────
        if global_candidates is not None:
            if verbose:
                logger.info("Running global threshold sweep …")
            gsw = self.global_sweep(global_candidates, verbose=verbose)
            for lbl in self._all_labels:
                current_thr[lbl] = gsw.best_threshold
            if verbose:
                logger.info("Global best: thr={:.2f}  F1={:.4f}",
                            gsw.best_threshold, gsw.scores_at_best.f1)

        # ── Label priority: high-support labels first ─────────────────────────
        gold_support = self._gold_support()
        sorted_labels = sorted(
            self._all_labels,
            key=lambda lbl: gold_support.get(lbl, 0),
            reverse=True,
        )

        # ── Coordinate descent rounds ─────────────────────────────────────────
        for round_idx in range(n_rounds):
            round_improved = False
            if verbose:
                logger.info("─── Round {}/{} ───", round_idx + 1, n_rounds)

            for lbl in sorted_labels:
                lbl_cands = cands.get(lbl, self._DEFAULT_CANDIDATES)
                best_f1_for_lbl = -1.0
                best_thr_for_lbl = current_thr.get(lbl, self._default_threshold)
                original_thr = current_thr.get(lbl, self._default_threshold)

                for thr in lbl_cands:
                    current_thr[lbl] = thr
                    scores = self.apply_and_evaluate(current_thr)
                    f1 = scores.f1
                    history.append({"round": round_idx + 1, "label": lbl,
                                    "threshold": thr, "f1": f1})
                    if f1 > best_f1_for_lbl:
                        best_f1_for_lbl = f1
                        best_thr_for_lbl = thr

                current_thr[lbl] = best_thr_for_lbl
                if best_thr_for_lbl != original_thr:
                    round_improved = True
                if verbose and best_thr_for_lbl != original_thr:
                    logger.info(
                        "  {:50s} thr {:.2f} → {:.2f}  F1={:.4f}",
                        lbl[:50], original_thr, best_thr_for_lbl, best_f1_for_lbl,
                    )

            if not round_improved:
                logger.info("Converged after round {}.", round_idx + 1)
                break

        # ── Final evaluation ──────────────────────────────────────────────────
        final_scores = self.apply_and_evaluate(current_thr)
        per_class = build_per_class_report(final_scores, sort_by="f1")
        elapsed = time.perf_counter() - t0

        logger.info(
            "Done in {:.1f}s — F1: {:.4f} → {:.4f} (Δ{:+.4f})",
            elapsed, baseline_f1, final_scores.f1, final_scores.f1 - baseline_f1,
        )

        return ThresholdSearchResult(
            label_thresholds=dict(current_thr),
            scores=final_scores,
            per_class=per_class,
            baseline_f1=baseline_f1,
            improvement=final_scores.f1 - baseline_f1,
            history=history,
            elapsed_sec=elapsed,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _gold_support(self) -> dict[str, int]:
        """Count gold spans per label across the corpus."""
        support: dict[str, int] = {}
        for spans in self._gold_corpus:
            for _, _, lbl in spans:
                support[lbl] = support.get(lbl, 0) + 1
        return support

    def labels_in_predictions(self) -> list[str]:
        """Return sorted list of all labels seen in the raw prediction cache."""
        return list(self._all_labels)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    @staticmethod
    def save(
        thresholds: dict[str, float],
        path: str | Path,
        *,
        metadata: dict | None = None,
    ) -> None:
        """Save thresholds dict to a JSON file.

        Parameters
        ----------
        thresholds:
            ``{label: min_confidence}`` mapping.
        path:
            Output file path.  Parent directories are created automatically.
        metadata:
            Optional extra fields (e.g., ``{"baseline_f1": 0.8}``) merged
            into the JSON under a ``"_meta"`` key.
        """
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict = {"thresholds": thresholds}
        if metadata:
            payload["_meta"] = metadata
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Thresholds saved to {}", out_path)

    @staticmethod
    def load(path: str | Path) -> dict[str, float]:
        """Load thresholds from a JSON file saved by :meth:`save`.

        Parameters
        ----------
        path:
            Path to the JSON file.

        Returns
        -------
        dict[str, float]
            ``{label: min_confidence}`` mapping.
        """
        content = json.loads(Path(path).read_text(encoding="utf-8"))
        if "thresholds" in content:
            return {k: float(v) for k, v in content["thresholds"].items()}
        # Fallback: file is a plain dict
        return {k: float(v) for k, v in content.items()}

    @staticmethod
    def load_result_metadata(path: str | Path) -> dict:
        """Return the ``_meta`` block from a saved thresholds file (if present)."""
        content = json.loads(Path(path).read_text(encoding="utf-8"))
        return content.get("_meta", {})


# ---------------------------------------------------------------------------
# Convenience helpers
# ---------------------------------------------------------------------------


def apply_thresholds_to_spans(
    spans: list[RefinedSpan],
    label_thresholds: dict[str, float],
    *,
    default_threshold: float = 0.0,
) -> list[RefinedSpan]:
    """Filter a list of :class:`~src.pipeline.boundary_refiner.RefinedSpan`
    by per-label confidence thresholds.

    Parameters
    ----------
    spans:
        Scored spans for a single document.
    label_thresholds:
        ``{label: min_score}``.
    default_threshold:
        Fallback for labels absent from the mapping.

    Returns
    -------
    list[RefinedSpan]
        Spans with ``score >= threshold``, order preserved.
    """
    return [
        s for s in spans
        if s.score >= label_thresholds.get(s.label, default_threshold)
    ]


def predict_corpus_with_thresholds(
    raw_preds: list[list[RefinedSpan]],
    label_thresholds: dict[str, float],
    resolver: ConflictResolver | None = None,
    *,
    default_threshold: float = 0.0,
) -> list[list[EntitySpan]]:
    """Apply per-label thresholds + conflict resolution to a cached corpus.

    Parameters
    ----------
    raw_preds:
        Pre-computed scored spans per document (from ``predict_scored``).
    label_thresholds:
        ``{label: min_confidence}`` mapping.
    resolver:
        :class:`~src.pipeline.conflict_resolver.ConflictResolver` instance.
        Defaults to ``ConflictResolver(ResolverConfig())``.
    default_threshold:
        Fallback threshold for labels absent from ``label_thresholds``.

    Returns
    -------
    list[list[EntitySpan]]
        Resolved entity spans per document.
    """
    _resolver = resolver or ConflictResolver(ResolverConfig())
    result: list[list[EntitySpan]] = []
    for doc_spans in raw_preds:
        filtered = apply_thresholds_to_spans(
            doc_spans, label_thresholds, default_threshold=default_threshold
        )
        result.append(_resolver.resolve(filtered))
    return result
