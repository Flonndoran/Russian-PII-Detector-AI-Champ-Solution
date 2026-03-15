"""
Strict span+category evaluator for NER leaderboard scoring.

A predicted span ``(start, end, label)`` is counted as a **True Positive**
only when all three fields match the gold span exactly.  No partial credit.

This module provides:
- ``StrictSpanEvaluator``  — stateful evaluator that accumulates over a corpus
- ``evaluate_document``    — single-document helper function
- ``evaluate_corpus``      — corpus-level helper function (extends metrics.py)

Labels are treated as plain strings so the evaluator works with both
``PiiCategory`` enum values and arbitrary competition labels such as
"Паспортные данные РФ".

Usage
─────
    from src.eval.strict_f1 import StrictSpanEvaluator, evaluate_document

    evaluator = StrictSpanEvaluator()
    evaluator.add(gold=[(71, 75, "X"), (82, 88, "X")],
                  pred=[(71, 75, "X"), (82, 88, "Y")])
    scores = evaluator.compute()
    print(scores.f1)          # 0.5
    print(scores.precision)   # 0.5
    print(scores.recall)      # 0.5
"""

from __future__ import annotations

from typing import Sequence

from src.eval.metrics import NerScores
from src.schema.entities import SpanList

# Internal type alias: a frozenset of (start, end, label) tuples
_SpanSet = frozenset[tuple[int, int, str]]


def _to_span_set(spans: SpanList) -> _SpanSet:
    return frozenset((int(s), int(e), str(c)) for s, e, c in spans)


def evaluate_document(
    gold: SpanList,
    pred: SpanList,
) -> NerScores:
    """Compute strict TP / FP / FN counts for a single document.

    Parameters
    ----------
    gold:
        Ground-truth spans ``[(start, end, label), ...]``.
        An empty list is valid (document contains no PII).
    pred:
        Predicted spans in the same format.

    Returns
    -------
    NerScores
        Populated ``tp``, ``fp``, ``fn`` and ``per_category``.
        ``precision``, ``recall``, ``f1`` are derived properties.
    """
    gold_set = _to_span_set(gold)
    pred_set = _to_span_set(pred)

    tp_set = gold_set & pred_set
    fp_set = pred_set - gold_set
    fn_set = gold_set - pred_set

    scores = NerScores(tp=len(tp_set), fp=len(fp_set), fn=len(fn_set))

    # ── per-category breakdown ────────────────────────────────────────────
    all_labels: set[str] = {c for _, _, c in gold_set} | {c for _, _, c in pred_set}
    for label in all_labels:
        g = frozenset(t for t in gold_set if t[2] == label)
        p = frozenset(t for t in pred_set if t[2] == label)
        cat_entry = scores.per_category.setdefault(label, NerScores())
        cat_entry.tp += len(g & p)
        cat_entry.fp += len(p - g)
        cat_entry.fn += len(g - p)

    return scores


def evaluate_corpus(
    gold_corpus: Sequence[SpanList],
    pred_corpus: Sequence[SpanList],
) -> NerScores:
    """Aggregate strict micro-F1 over a full corpus.

    Parameters
    ----------
    gold_corpus:
        Sequence of per-document gold span lists.
    pred_corpus:
        Sequence of per-document predicted span lists.
        Must have the same length as *gold_corpus*.

    Returns
    -------
    NerScores
        Micro-aggregated scores with ``per_category`` populated.

    Raises
    ------
    ValueError
        When the two sequences have different lengths.
    """
    if len(gold_corpus) != len(pred_corpus):
        raise ValueError(
            f"Corpus length mismatch: gold={len(gold_corpus)}, pred={len(pred_corpus)}"
        )

    totals = NerScores()

    for gold, pred in zip(gold_corpus, pred_corpus):
        doc_scores = evaluate_document(gold, pred)
        totals.tp += doc_scores.tp
        totals.fp += doc_scores.fp
        totals.fn += doc_scores.fn

        for label, cat_scores in doc_scores.per_category.items():
            entry = totals.per_category.setdefault(label, NerScores())
            entry.tp += cat_scores.tp
            entry.fp += cat_scores.fp
            entry.fn += cat_scores.fn

    return totals


class StrictSpanEvaluator:
    """Stateful accumulator for strict span evaluation over a corpus.

    Designed for use inside training loops and evaluation scripts:

        evaluator = StrictSpanEvaluator()
        for gold, pred in zip(all_gold, all_pred):
            evaluator.add(gold, pred)
        scores = evaluator.compute()
        evaluator.reset()   # re-use for next epoch

    Thread-safety: not guaranteed — use one instance per worker.
    """

    def __init__(self) -> None:
        self._tp: int = 0
        self._fp: int = 0
        self._fn: int = 0
        self._per_category: dict[str, NerScores] = {}

    # ------------------------------------------------------------------
    # Accumulation
    # ------------------------------------------------------------------

    def add(self, gold: SpanList, pred: SpanList) -> NerScores:
        """Add one document's gold/pred pair and return its document-level scores."""
        doc = evaluate_document(gold, pred)

        self._tp += doc.tp
        self._fp += doc.fp
        self._fn += doc.fn

        for label, cat_scores in doc.per_category.items():
            entry = self._per_category.setdefault(label, NerScores())
            entry.tp += cat_scores.tp
            entry.fp += cat_scores.fp
            entry.fn += cat_scores.fn

        return doc

    def add_corpus(
        self,
        gold_corpus: Sequence[SpanList],
        pred_corpus: Sequence[SpanList],
    ) -> None:
        """Add all documents from a corpus at once."""
        if len(gold_corpus) != len(pred_corpus):
            raise ValueError(
                f"Corpus length mismatch: gold={len(gold_corpus)}, pred={len(pred_corpus)}"
            )
        for gold, pred in zip(gold_corpus, pred_corpus):
            self.add(gold, pred)

    # ------------------------------------------------------------------
    # Compute / reset
    # ------------------------------------------------------------------

    def compute(self) -> NerScores:
        """Return aggregated ``NerScores`` without resetting state."""
        scores = NerScores(tp=self._tp, fp=self._fp, fn=self._fn)
        scores.per_category = {k: NerScores(tp=v.tp, fp=v.fp, fn=v.fn)
                               for k, v in self._per_category.items()}
        return scores

    def reset(self) -> None:
        """Reset all accumulated counts."""
        self._tp = 0
        self._fp = 0
        self._fn = 0
        self._per_category.clear()

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @property
    def n_gold(self) -> int:
        """Total number of gold spans seen so far."""
        return self._tp + self._fn

    @property
    def n_pred(self) -> int:
        """Total number of predicted spans seen so far."""
        return self._tp + self._fp

    def __repr__(self) -> str:
        s = self.compute()
        return (
            f"StrictSpanEvaluator("
            f"tp={self._tp}, fp={self._fp}, fn={self._fn}, "
            f"P={s.precision:.4f}, R={s.recall:.4f}, F1={s.f1:.4f})"
        )
