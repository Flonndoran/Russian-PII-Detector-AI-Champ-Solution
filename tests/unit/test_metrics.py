"""Unit tests for strict micro-F1 metric."""

import pytest
from src.eval.metrics import NerScores, evaluate_corpus, strict_micro_f1


class TestStrictMicroF1:
    def test_perfect_match(self) -> None:
        gold = [(0, 5, "PERSON_NAME"), (10, 20, "PHONE")]
        pred = [(0, 5, "PERSON_NAME"), (10, 20, "PHONE")]
        scores = strict_micro_f1(gold, pred)
        assert scores.tp == 2
        assert scores.fp == 0
        assert scores.fn == 0
        assert scores.f1 == pytest.approx(1.0)

    def test_empty_both(self) -> None:
        scores = strict_micro_f1([], [])
        assert scores.tp == 0
        assert scores.f1 == 0.0

    def test_wrong_end_counts_as_fp_and_fn(self) -> None:
        gold = [(0, 5, "PHONE")]
        pred = [(0, 6, "PHONE")]  # end differs → no match
        scores = strict_micro_f1(gold, pred)
        assert scores.tp == 0
        assert scores.fp == 1
        assert scores.fn == 1

    def test_wrong_category(self) -> None:
        gold = [(0, 5, "PERSON_NAME")]
        pred = [(0, 5, "EMAIL")]
        scores = strict_micro_f1(gold, pred)
        assert scores.tp == 0

    def test_precision_recall_f1_arithmetic(self) -> None:
        scores = NerScores(tp=2, fp=2, fn=2)
        assert scores.precision == pytest.approx(0.5)
        assert scores.recall == pytest.approx(0.5)
        assert scores.f1 == pytest.approx(0.5)

    def test_zero_predicted(self) -> None:
        scores = NerScores(tp=0, fp=0, fn=3)
        assert scores.precision == 0.0
        assert scores.recall == 0.0
        assert scores.f1 == 0.0


class TestEvaluateCorpus:
    def test_corpus_aggregation(self) -> None:
        gold = [[(0, 3, "PHONE")], [(5, 10, "EMAIL")]]
        pred = [[(0, 3, "PHONE")], [(5, 11, "EMAIL")]]  # second doc — wrong end
        scores = evaluate_corpus(gold, pred)
        assert scores.tp == 1
        assert scores.fp == 1
        assert scores.fn == 1

    def test_corpus_length_mismatch(self) -> None:
        with pytest.raises(ValueError, match="length mismatch"):
            evaluate_corpus([[(0, 1, "DATE")]], [])

    def test_per_category_populated(self) -> None:
        gold = [[(0, 5, "PHONE"), (6, 10, "EMAIL")]]
        pred = [[(0, 5, "PHONE")]]
        scores = evaluate_corpus(gold, pred)
        assert "PHONE" in scores.per_category
        assert scores.per_category["PHONE"].tp == 1
        assert "EMAIL" in scores.per_category
        assert scores.per_category["EMAIL"].fn == 1
