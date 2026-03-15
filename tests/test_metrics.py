"""
Comprehensive tests for the strict NER evaluation stack.

Covers:
- src/eval/strict_f1.py      — StrictSpanEvaluator, evaluate_document, evaluate_corpus
- src/eval/per_class_report.py — build_per_class_report, report_to_dict
- src/eval/error_buckets.py   — ErrorBucketAnalyzer

Test naming convention: test_<module>_<scenario>.
"""

from __future__ import annotations

import pytest

from src.eval.error_buckets import ErrorBucketAnalyzer, ErrorBuckets
from src.eval.metrics import NerScores
from src.eval.per_class_report import build_per_class_report, report_to_dict
from src.eval.strict_f1 import StrictSpanEvaluator, evaluate_corpus, evaluate_document

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

LABEL_A = "Паспортные данные РФ"
LABEL_B = "ИНН"
LABEL_C = "PHONE"


# ============================================================================
# evaluate_document
# ============================================================================


class TestEvaluateDocument:
    def test_official_example(self) -> None:
        """
        Official competition logic:
          gold: [(71,75,A), (82,88,A)]
          pred: [(71,75,A), (82,88,B)]
          expected: TP=1, FP=1, FN=1, P=0.5, R=0.5, F1=0.5
        """
        gold = [(71, 75, LABEL_A), (82, 88, LABEL_A)]
        pred = [(71, 75, LABEL_A), (82, 88, LABEL_B)]

        scores = evaluate_document(gold, pred)

        assert scores.tp == 1
        assert scores.fp == 1
        assert scores.fn == 1
        assert scores.precision == pytest.approx(0.5)
        assert scores.recall == pytest.approx(0.5)
        assert scores.f1 == pytest.approx(0.5)

    def test_perfect_match(self) -> None:
        gold = [(0, 5, LABEL_A), (10, 20, LABEL_C)]
        pred = [(0, 5, LABEL_A), (10, 20, LABEL_C)]
        scores = evaluate_document(gold, pred)
        assert scores.tp == 2
        assert scores.fp == 0
        assert scores.fn == 0
        assert scores.f1 == pytest.approx(1.0)

    def test_all_false_positive(self) -> None:
        gold: list[tuple[int, int, str]] = []
        pred = [(0, 5, LABEL_A)]
        scores = evaluate_document(gold, pred)
        assert scores.tp == 0
        assert scores.fp == 1
        assert scores.fn == 0
        assert scores.precision == 0.0
        assert scores.recall == 0.0

    def test_all_false_negative(self) -> None:
        gold = [(0, 5, LABEL_A)]
        pred: list[tuple[int, int, str]] = []
        scores = evaluate_document(gold, pred)
        assert scores.tp == 0
        assert scores.fp == 0
        assert scores.fn == 1

    def test_empty_gold_and_pred(self) -> None:
        scores = evaluate_document([], [])
        assert scores.tp == 0
        assert scores.fp == 0
        assert scores.fn == 0
        assert scores.f1 == 0.0

    def test_wrong_end_is_fp_and_fn(self) -> None:
        gold = [(0, 5, LABEL_C)]
        pred = [(0, 6, LABEL_C)]   # end differs by 1
        scores = evaluate_document(gold, pred)
        assert scores.tp == 0
        assert scores.fp == 1
        assert scores.fn == 1

    def test_wrong_start_is_fp_and_fn(self) -> None:
        gold = [(1, 5, LABEL_C)]
        pred = [(0, 5, LABEL_C)]   # start differs
        scores = evaluate_document(gold, pred)
        assert scores.tp == 0
        assert scores.fp == 1
        assert scores.fn == 1

    def test_wrong_label_exact_boundary(self) -> None:
        gold = [(0, 5, LABEL_A)]
        pred = [(0, 5, LABEL_B)]
        scores = evaluate_document(gold, pred)
        assert scores.tp == 0
        assert scores.fp == 1
        assert scores.fn == 1

    def test_per_category_populated(self) -> None:
        gold = [(0, 5, LABEL_A), (10, 15, LABEL_B)]
        pred = [(0, 5, LABEL_A), (10, 16, LABEL_B)]  # LABEL_B: wrong end
        scores = evaluate_document(gold, pred)
        assert LABEL_A in scores.per_category
        assert scores.per_category[LABEL_A].tp == 1
        assert LABEL_B in scores.per_category
        assert scores.per_category[LABEL_B].fn == 1
        assert scores.per_category[LABEL_B].fp == 1

    def test_duplicate_gold_spans_counted_once(self) -> None:
        """Duplicate spans in gold are deduplicated (set semantics)."""
        gold = [(0, 5, LABEL_A), (0, 5, LABEL_A)]
        pred = [(0, 5, LABEL_A)]
        scores = evaluate_document(gold, pred)
        assert scores.tp == 1
        assert scores.fn == 0


# ============================================================================
# evaluate_corpus
# ============================================================================


class TestEvaluateCorpus:
    def test_aggregates_multiple_documents(self) -> None:
        gold_corpus = [
            [(0, 5, LABEL_A)],
            [(10, 20, LABEL_B)],
        ]
        pred_corpus = [
            [(0, 5, LABEL_A)],   # TP
            [(10, 21, LABEL_B)], # wrong end → FP + FN
        ]
        scores = evaluate_corpus(gold_corpus, pred_corpus)
        assert scores.tp == 1
        assert scores.fp == 1
        assert scores.fn == 1
        assert scores.f1 == pytest.approx(0.5)

    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="length mismatch"):
            evaluate_corpus([[(0, 1, LABEL_A)]], [])

    def test_per_category_across_documents(self) -> None:
        gold_corpus = [[(0, 3, LABEL_A)], [(5, 8, LABEL_B)]]
        pred_corpus = [[(0, 3, LABEL_A)], []]   # LABEL_B missed
        scores = evaluate_corpus(gold_corpus, pred_corpus)
        assert scores.per_category[LABEL_A].tp == 1
        assert scores.per_category[LABEL_B].fn == 1

    def test_empty_corpus(self) -> None:
        scores = evaluate_corpus([], [])
        assert scores.tp == 0
        assert scores.f1 == 0.0


# ============================================================================
# StrictSpanEvaluator
# ============================================================================


class TestStrictSpanEvaluator:
    def test_single_add(self) -> None:
        ev = StrictSpanEvaluator()
        gold = [(71, 75, LABEL_A), (82, 88, LABEL_A)]
        pred = [(71, 75, LABEL_A), (82, 88, LABEL_B)]
        doc = ev.add(gold, pred)
        assert doc.tp == 1
        assert doc.fp == 1
        assert doc.fn == 1

    def test_compute_returns_accumulated(self) -> None:
        ev = StrictSpanEvaluator()
        ev.add([(0, 5, LABEL_A)], [(0, 5, LABEL_A)])  # TP=1
        ev.add([(0, 5, LABEL_B)], [(0, 6, LABEL_B)])  # FP=1, FN=1
        scores = ev.compute()
        assert scores.tp == 1
        assert scores.fp == 1
        assert scores.fn == 1

    def test_reset_clears_state(self) -> None:
        ev = StrictSpanEvaluator()
        ev.add([(0, 5, LABEL_A)], [(0, 5, LABEL_A)])
        ev.reset()
        scores = ev.compute()
        assert scores.tp == 0
        assert scores.fp == 0
        assert scores.fn == 0

    def test_add_corpus(self) -> None:
        ev = StrictSpanEvaluator()
        gold_corpus = [[(0, 5, LABEL_A)], [(6, 10, LABEL_B)]]
        pred_corpus = [[(0, 5, LABEL_A)], [(6, 10, LABEL_B)]]
        ev.add_corpus(gold_corpus, pred_corpus)
        scores = ev.compute()
        assert scores.tp == 2
        assert scores.f1 == pytest.approx(1.0)

    def test_add_corpus_length_mismatch(self) -> None:
        ev = StrictSpanEvaluator()
        with pytest.raises(ValueError, match="length mismatch"):
            ev.add_corpus([[(0, 1, LABEL_A)]], [])

    def test_n_gold_and_n_pred(self) -> None:
        ev = StrictSpanEvaluator()
        ev.add([(0, 5, LABEL_A), (6, 10, LABEL_B)], [(0, 5, LABEL_A)])
        assert ev.n_gold == 2
        assert ev.n_pred == 1

    def test_repr_contains_f1(self) -> None:
        ev = StrictSpanEvaluator()
        ev.add([(0, 5, LABEL_A)], [(0, 5, LABEL_A)])
        assert "F1=" in repr(ev)

    def test_idempotent_compute(self) -> None:
        """compute() must not mutate state."""
        ev = StrictSpanEvaluator()
        ev.add([(0, 5, LABEL_A)], [(0, 5, LABEL_A)])
        s1 = ev.compute()
        s2 = ev.compute()
        assert s1.tp == s2.tp

    def test_perfect_recall_zero_precision(self) -> None:
        ev = StrictSpanEvaluator()
        ev.add([(0, 5, LABEL_A)], [(0, 5, LABEL_A), (6, 10, LABEL_B)])
        scores = ev.compute()
        assert scores.recall == pytest.approx(1.0)
        assert scores.precision == pytest.approx(0.5)


# ============================================================================
# ErrorBucketAnalyzer
# ============================================================================


class TestErrorBucketAnalyzer:
    def setup_method(self) -> None:
        self.analyzer = ErrorBucketAnalyzer()

    def test_correct_boundary_wrong_label(self) -> None:
        gold = [(0, 5, LABEL_A)]
        pred = [(0, 5, LABEL_B)]   # same boundary, different label
        buckets = self.analyzer.analyze(gold, pred)
        assert len(buckets.correct_boundary_wrong_label) == 1
        assert len(buckets.false_positive) == 0
        assert len(buckets.false_negative) == 0
        fp_span, fn_span = buckets.correct_boundary_wrong_label[0]
        assert fp_span == (0, 5, LABEL_B)
        assert fn_span == (0, 5, LABEL_A)

    def test_correct_label_wrong_boundary(self) -> None:
        gold = [(0, 10, LABEL_A)]
        pred = [(0, 8, LABEL_A)]   # same label, overlapping, wrong end
        buckets = self.analyzer.analyze(gold, pred)
        assert len(buckets.correct_label_wrong_boundary) == 1
        assert len(buckets.false_positive) == 0
        assert len(buckets.false_negative) == 0

    def test_overlap_mismatch(self) -> None:
        gold = [(0, 10, LABEL_A)]
        pred = [(3, 15, LABEL_B)]  # overlapping, different label AND boundary
        buckets = self.analyzer.analyze(gold, pred)
        assert len(buckets.overlap_mismatch) == 1
        assert len(buckets.false_positive) == 0

    def test_false_positive_no_overlap(self) -> None:
        gold = [(50, 60, LABEL_A)]
        pred = [(0, 5, LABEL_B), (50, 60, LABEL_A)]
        buckets = self.analyzer.analyze(gold, pred)
        assert len(buckets.false_positive) == 1
        assert buckets.false_positive[0] == (0, 5, LABEL_B)

    def test_false_negative_no_coverage(self) -> None:
        gold = [(0, 5, LABEL_A), (50, 60, LABEL_B)]
        pred = [(0, 5, LABEL_A)]   # LABEL_B missed
        buckets = self.analyzer.analyze(gold, pred)
        assert len(buckets.false_negative) == 1
        assert buckets.false_negative[0] == (50, 60, LABEL_B)

    def test_empty_document(self) -> None:
        buckets = self.analyzer.analyze([], [])
        assert sum(buckets.counts().values()) == 0

    def test_official_example_buckets(self) -> None:
        """
        gold: [(71,75,A), (82,88,A)]
        pred: [(71,75,A), (82,88,B)]
        → (82,88,B) vs (82,88,A): correct_boundary_wrong_label
        """
        gold = [(71, 75, LABEL_A), (82, 88, LABEL_A)]
        pred = [(71, 75, LABEL_A), (82, 88, LABEL_B)]
        buckets = self.analyzer.analyze(gold, pred)
        assert len(buckets.correct_boundary_wrong_label) == 1
        assert len(buckets.correct_label_wrong_boundary) == 0
        assert len(buckets.overlap_mismatch) == 0
        assert len(buckets.false_positive) == 0
        assert len(buckets.false_negative) == 0

    def test_buckets_addition(self) -> None:
        b1 = self.analyzer.analyze([(0, 5, LABEL_A)], [(0, 5, LABEL_B)])
        b2 = self.analyzer.analyze([(0, 5, LABEL_A)], [(0, 5, LABEL_B)])
        combined = b1 + b2
        assert len(combined.correct_boundary_wrong_label) == 2

    def test_analyze_corpus(self) -> None:
        gold_corpus = [[(0, 5, LABEL_A)], [(0, 5, LABEL_B)]]
        pred_corpus = [[(0, 5, LABEL_B)], []]  # wrong label; then FN
        buckets = self.analyzer.analyze_corpus(gold_corpus, pred_corpus)
        assert len(buckets.correct_boundary_wrong_label) == 1
        assert len(buckets.false_negative) == 1

    def test_corpus_length_mismatch(self) -> None:
        with pytest.raises(ValueError, match="length mismatch"):
            self.analyzer.analyze_corpus([[(0, 1, LABEL_A)]], [])

    def test_counts_dict_keys(self) -> None:
        buckets = ErrorBuckets()
        keys = set(buckets.counts().keys())
        assert keys == {
            "correct_label_wrong_boundary",
            "correct_boundary_wrong_label",
            "overlap_mismatch",
            "false_positive",
            "false_negative",
        }

    def test_priority_boundary_over_label(self) -> None:
        """When a FP matches both rules, correct_boundary_wrong_label wins."""
        # pred span (0, 5, B) could match gold (0, 5, A) by boundary
        # OR gold (0, 8, B) by label — boundary match takes priority
        gold = [(0, 5, LABEL_A), (0, 8, LABEL_B)]
        pred = [(0, 5, LABEL_B)]
        buckets = self.analyzer.analyze(gold, pred)
        assert len(buckets.correct_boundary_wrong_label) == 1
        assert len(buckets.correct_label_wrong_boundary) == 0
        assert len(buckets.false_negative) == 1  # (0, 8, B) unmatched


# ============================================================================
# build_per_class_report / report_to_dict
# ============================================================================


class TestPerClassReport:
    def _make_scores(self) -> NerScores:
        ev = StrictSpanEvaluator()
        ev.add(
            gold=[(0, 5, LABEL_A), (6, 10, LABEL_B), (11, 15, LABEL_C)],
            pred=[(0, 5, LABEL_A), (6, 10, LABEL_B)],   # LABEL_C missed
        )
        return ev.compute()

    def test_report_has_correct_labels(self) -> None:
        scores = self._make_scores()
        report = build_per_class_report(scores)
        labels = {row.label for row in report}
        assert LABEL_A in labels
        assert LABEL_B in labels
        assert LABEL_C in labels

    def test_report_f1_values(self) -> None:
        scores = self._make_scores()
        report = build_per_class_report(scores)
        by_label = {row.label: row for row in report}
        assert by_label[LABEL_A].f1 == pytest.approx(1.0)
        assert by_label[LABEL_B].f1 == pytest.approx(1.0)
        assert by_label[LABEL_C].f1 == pytest.approx(0.0)

    def test_sort_by_f1(self) -> None:
        scores = self._make_scores()
        report = build_per_class_report(scores, sort_by="f1")
        # sort_by="f1" uses -f1 key → descending: highest F1 first
        assert report[0].f1 >= report[-1].f1

    def test_min_support_filters(self) -> None:
        scores = self._make_scores()
        report = build_per_class_report(scores, min_support=2)
        # All categories here have support=1, so all filtered
        assert report == []

    def test_report_to_dict_structure(self) -> None:
        scores = self._make_scores()
        report = build_per_class_report(scores)
        data = report_to_dict(report, micro_scores=scores)
        assert "MICRO" in data
        for key in ("precision", "recall", "f1", "tp", "fp", "fn", "support"):
            assert key in data["MICRO"]

    def test_report_support_equals_tp_plus_fn(self) -> None:
        scores = self._make_scores()
        report = build_per_class_report(scores)
        for row in report:
            assert row.support == row.tp + row.fn

    def test_empty_per_category(self) -> None:
        scores = NerScores(tp=0, fp=0, fn=0)
        report = build_per_class_report(scores)
        assert report == []


# ============================================================================
# NerScores arithmetic (imported from metrics)
# ============================================================================


class TestNerScoresArithmetic:
    def test_add_combines_counts(self) -> None:
        a = NerScores(tp=1, fp=2, fn=3)
        b = NerScores(tp=4, fp=5, fn=6)
        c = a + b
        assert c.tp == 5
        assert c.fp == 7
        assert c.fn == 9

    def test_precision_zero_denominator(self) -> None:
        s = NerScores(tp=0, fp=0, fn=5)
        assert s.precision == 0.0

    def test_recall_zero_denominator(self) -> None:
        s = NerScores(tp=0, fp=5, fn=0)
        assert s.recall == 0.0

    def test_f1_zero_both(self) -> None:
        s = NerScores(tp=0, fp=0, fn=0)
        assert s.f1 == 0.0
