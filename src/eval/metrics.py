"""
Strict micro-F1 for NER span evaluation.

A predicted span (start, end, category) is a True Positive only when
ALL THREE fields match the gold span exactly — no partial credit.

Usage
─────
    from src.eval.metrics import strict_micro_f1, evaluate_corpus

    # single document
    gold = [(0, 10, "PERSON_NAME"), (15, 25, "PHONE")]
    pred = [(0, 10, "PERSON_NAME"), (15, 26, "PHONE")]   # wrong end → FP + FN
    scores = strict_micro_f1(gold, pred)

    # full corpus
    scores = evaluate_corpus(gold_list, pred_list)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from src.schema.entities import SpanList


@dataclass
class NerScores:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    # per-category breakdown is populated in evaluate_corpus
    per_category: dict[str, "NerScores"] = field(default_factory=dict)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) > 0 else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) > 0 else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    def __add__(self, other: "NerScores") -> "NerScores":
        return NerScores(tp=self.tp + other.tp, fp=self.fp + other.fp, fn=self.fn + other.fn)

    def as_dict(self) -> dict[str, float]:
        return {"precision": self.precision, "recall": self.recall, "f1": self.f1}


def strict_micro_f1(
    gold: SpanList,
    pred: SpanList,
) -> NerScores:
    """Compute strict TP/FP/FN for a single document."""
    gold_set = set(map(tuple, gold))
    pred_set = set(map(tuple, pred))

    tp = len(gold_set & pred_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)

    return NerScores(tp=tp, fp=fp, fn=fn)


def evaluate_corpus(
    gold_corpus: Sequence[SpanList],
    pred_corpus: Sequence[SpanList],
) -> NerScores:
    """Aggregate strict micro-F1 over a corpus.

    Also populates NerScores.per_category with category-level breakdowns.
    """
    if len(gold_corpus) != len(pred_corpus):
        raise ValueError(
            f"Corpus length mismatch: gold={len(gold_corpus)}, pred={len(pred_corpus)}"
        )

    totals = NerScores()
    cat_scores: dict[str, NerScores] = {}

    for gold, pred in zip(gold_corpus, pred_corpus):
        gold_set: set[tuple[int, int, str]] = {(s, e, c) for s, e, c in gold}
        pred_set: set[tuple[int, int, str]] = {(s, e, c) for s, e, c in pred}

        totals.tp += len(gold_set & pred_set)
        totals.fp += len(pred_set - gold_set)
        totals.fn += len(gold_set - pred_set)

        # per-category
        all_cats = {c for _, _, c in gold_set} | {c for _, _, c in pred_set}
        for cat in all_cats:
            g = {(s, e, c) for s, e, c in gold_set if c == cat}
            p = {(s, e, c) for s, e, c in pred_set if c == cat}
            entry = cat_scores.setdefault(cat, NerScores())
            entry.tp += len(g & p)
            entry.fp += len(p - g)
            entry.fn += len(g - p)

    totals.per_category = cat_scores
    return totals
