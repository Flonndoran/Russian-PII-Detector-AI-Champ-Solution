"""
Error-bucket analysis for NER evaluation.

After the strict evaluator identifies which spans are FP and which are FN,
this module further classifies those errors into interpretable buckets:

correct_label_wrong_boundary
    Predicted and gold spans share the **same label** and **overlap** in
    character positions, but at least one of ``start`` / ``end`` differs.
    Typically a tokenisation or boundary detection issue.

correct_boundary_wrong_label
    Predicted and gold spans share the **exact same** ``(start, end)`` but
    have **different labels**.
    The model found the right span but misclassified it.

overlap_mismatch
    Predicted and gold spans **overlap** in character positions, but BOTH
    the boundary AND the label differ.
    Harder error: partial detection with wrong classification.

false_positive
    Predicted span that does not overlap with any gold span at all.
    Pure hallucination.

false_negative
    Gold span that was not covered (overlapped) by any predicted span.
    Missed entity.

Algorithm
─────────
Priority-ordered greedy matching over (fp_span, fn_span) pairs:

  1. Same (start, end), different label      → correct_boundary_wrong_label
  2. Same label, overlapping boundary        → correct_label_wrong_boundary
  3. Different label, overlapping boundary   → overlap_mismatch
  4. Unmatched FP                            → false_positive
  5. Unmatched FN                            → false_negative

Each FP and FN span is used at most once.

Usage
─────
    from src.eval.error_buckets import ErrorBucketAnalyzer

    analyzer = ErrorBucketAnalyzer()
    buckets = analyzer.analyze(gold, pred)
    print(buckets.summary())
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from src.schema.entities import SpanList

# Canonical span type used throughout
Span = tuple[int, int, str]


def _overlaps(a: Span, b: Span) -> bool:
    """Return True if character intervals of a and b overlap (non-zero intersection)."""
    return a[0] < b[1] and b[0] < a[1]


def _same_boundary(a: Span, b: Span) -> bool:
    return a[0] == b[0] and a[1] == b[1]


def _same_label(a: Span, b: Span) -> bool:
    return a[2] == b[2]


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class ErrorBuckets:
    """Counts and span lists for each error type in one or more documents."""

    correct_label_wrong_boundary: list[tuple[Span, Span]] = field(default_factory=list)
    """(fp_span, fn_span) pairs: same label, overlapping but different offsets."""

    correct_boundary_wrong_label: list[tuple[Span, Span]] = field(default_factory=list)
    """(fp_span, fn_span) pairs: same (start, end), different label."""

    overlap_mismatch: list[tuple[Span, Span]] = field(default_factory=list)
    """(fp_span, fn_span) pairs: overlapping, both boundary and label differ."""

    false_positive: list[Span] = field(default_factory=list)
    """Predicted spans with no overlap in gold at all."""

    false_negative: list[Span] = field(default_factory=list)
    """Gold spans with no overlap in predictions at all."""

    def counts(self) -> dict[str, int]:
        return {
            "correct_label_wrong_boundary": len(self.correct_label_wrong_boundary),
            "correct_boundary_wrong_label": len(self.correct_boundary_wrong_label),
            "overlap_mismatch": len(self.overlap_mismatch),
            "false_positive": len(self.false_positive),
            "false_negative": len(self.false_negative),
        }

    def summary(self) -> str:
        lines = ["ErrorBuckets:"]
        for name, count in self.counts().items():
            lines.append(f"  {name:<35} {count:>4}")
        return "\n".join(lines)

    def __add__(self, other: "ErrorBuckets") -> "ErrorBuckets":
        return ErrorBuckets(
            correct_label_wrong_boundary=(
                self.correct_label_wrong_boundary + other.correct_label_wrong_boundary
            ),
            correct_boundary_wrong_label=(
                self.correct_boundary_wrong_label + other.correct_boundary_wrong_label
            ),
            overlap_mismatch=self.overlap_mismatch + other.overlap_mismatch,
            false_positive=self.false_positive + other.false_positive,
            false_negative=self.false_negative + other.false_negative,
        )


# ---------------------------------------------------------------------------
# Analyzer
# ---------------------------------------------------------------------------


class ErrorBucketAnalyzer:
    """Classify FP and FN spans into interpretable error buckets."""

    # Priority order for matching: higher index = lower priority
    _PRIORITY = ["correct_boundary_wrong_label", "correct_label_wrong_boundary", "overlap_mismatch"]

    def analyze(self, gold: SpanList, pred: SpanList) -> ErrorBuckets:
        """Analyse a single document.

        Parameters
        ----------
        gold:
            Ground-truth spans ``[(start, end, label), ...]``.
        pred:
            Predicted spans in the same format.

        Returns
        -------
        ErrorBuckets
            Classified error spans for this document.
        """
        gold_set: set[Span] = {(int(s), int(e), str(c)) for s, e, c in gold}
        pred_set: set[Span] = {(int(s), int(e), str(c)) for s, e, c in pred}

        tp_set = gold_set & pred_set
        fp_spans: list[Span] = sorted(pred_set - tp_set)
        fn_spans: list[Span] = sorted(gold_set - tp_set)

        buckets = ErrorBuckets()
        used_fn: set[int] = set()  # indices into fn_spans already matched

        for fp in fp_spans:
            matched = False

            # 1. Same boundary, wrong label — highest priority
            for fn_idx, fn in enumerate(fn_spans):
                if fn_idx in used_fn:
                    continue
                if _same_boundary(fp, fn) and not _same_label(fp, fn):
                    buckets.correct_boundary_wrong_label.append((fp, fn))
                    used_fn.add(fn_idx)
                    matched = True
                    break

            if matched:
                continue

            # 2. Same label, overlapping boundary
            for fn_idx, fn in enumerate(fn_spans):
                if fn_idx in used_fn:
                    continue
                if _same_label(fp, fn) and _overlaps(fp, fn):
                    buckets.correct_label_wrong_boundary.append((fp, fn))
                    used_fn.add(fn_idx)
                    matched = True
                    break

            if matched:
                continue

            # 3. Different label, overlapping boundary
            for fn_idx, fn in enumerate(fn_spans):
                if fn_idx in used_fn:
                    continue
                if not _same_label(fp, fn) and _overlaps(fp, fn):
                    buckets.overlap_mismatch.append((fp, fn))
                    used_fn.add(fn_idx)
                    matched = True
                    break

            if not matched:
                buckets.false_positive.append(fp)

        # Unmatched FNs
        for fn_idx, fn in enumerate(fn_spans):
            if fn_idx not in used_fn:
                buckets.false_negative.append(fn)

        return buckets

    def analyze_corpus(
        self,
        gold_corpus: Sequence[SpanList],
        pred_corpus: Sequence[SpanList],
    ) -> ErrorBuckets:
        """Analyse an entire corpus and aggregate bucket counts.

        Raises
        ------
        ValueError
            When corpus sequences have different lengths.
        """
        if len(gold_corpus) != len(pred_corpus):
            raise ValueError(
                f"Corpus length mismatch: gold={len(gold_corpus)}, pred={len(pred_corpus)}"
            )

        result = ErrorBuckets()
        for gold, pred in zip(gold_corpus, pred_corpus):
            result = result + self.analyze(gold, pred)
        return result
