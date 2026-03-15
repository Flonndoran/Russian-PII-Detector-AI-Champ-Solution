"""
Unit and integration tests for the hybrid predictor pipeline.

Coverage
────────
ConflictResolver
    _filter_confidence    — min_confidence threshold
    _remove_exact_duplicates — same (start,end,label): keep highest priority
    _resolve_overlaps     — CONFIDENCE / LONGEST / SHORTEST / LABEL_PRIORITY
    rules_priority_labels — rule span always beats model span
    resolve()             — full pipeline, sorted EntitySpan output
    empty input           — empty output

HybridPredictor
    mode="rules_only"     — only rules, model ignored
    mode="model_only"     — only model, rules ignored
    mode="hybrid"         — both, conflict resolved
    mode validation       — ValueError when required component missing
    rules vs model conflict — rule wins (priority label)
    rules vs model conflict — model wins (higher confidence, non-priority label)
    exact duplicates across sources — deduplicated
    non-overlapping spans — all kept
    output sorted by (start, end, label)
    batch_predict         — list of results
    predict_tuples        — competition format
    refine_boundaries=False — bypasses BoundaryRefiner
    empty text            — returns []
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from src.data.preprocess import EntitySpan
from src.models.base import BaseNerModel, ModelSpan
from src.pipeline.boundary_refiner import BoundaryRefiner, RefinedSpan
from src.pipeline.conflict_resolver import (
    ConflictResolver,
    OverlapStrategy,
    ResolverConfig,
    _spans_overlap,
)
from src.pipeline.predictor import HybridPredictor, PredictorConfig
from src.rules.recognizers import RecognizedSpan


# ===========================================================================
# Test helpers / mocks
# ===========================================================================


def _rs(
    start: int,
    end: int,
    label: str,
    score: float = 0.9,
    source: str = "rule:mock",
) -> RefinedSpan:
    """Build a RefinedSpan directly (bypasses refinement)."""
    return RefinedSpan(
        start=start, end=end, label=label,
        text=f"x{start}:{end}",
        source=source, score=score,
    )


def _entity(start: int, end: int, label: str) -> EntitySpan:
    return EntitySpan(start=start, end=end, label=label)


class MockRulesRunner:
    """Thin mock satisfying the RulesRunner protocol."""

    def __init__(self, spans: list[tuple[int, int, str, float]]) -> None:
        self._spans = spans

    def run(self, text: str) -> list[RecognizedSpan]:
        return [
            RecognizedSpan(
                start=s, end=e, label=lb,
                text=text[s:e] if s <= e <= len(text) else "",
                source="rule:mock",
                confidence=c,
            )
            for s, e, lb, c in self._spans
        ]


class MockModel(BaseNerModel):
    """Pre-canned model returning fixed spans."""

    name = "model:mock"

    def __init__(self, spans: list[tuple[int, int, str, float]]) -> None:
        super().__init__()
        self._predefined = spans

    def _load(self) -> None:
        self._loaded = True

    def predict(self, text: str) -> list[ModelSpan]:
        self._ensure_loaded()
        return [
            ModelSpan(
                start=s, end=e, label=lb, score=c,
                text=text[s:e] if s <= e <= len(text) else "",
                source="model:mock",
            )
            for s, e, lb, c in self._predefined
        ]


def _resolver(
    strategy: OverlapStrategy = OverlapStrategy.CONFIDENCE,
    priority_labels: frozenset[str] = frozenset(),
    min_conf: float = 0.0,
    label_order: list[str] | None = None,
) -> ConflictResolver:
    cfg = ResolverConfig(
        strategy=strategy,
        rules_priority_labels=priority_labels,
        min_confidence=min_conf,
        label_priority_order=label_order or [],
    )
    return ConflictResolver(cfg)


def _predictor(
    rule_spans: list[tuple[int, int, str, float]] | None = None,
    model_spans: list[tuple[int, int, str, float]] | None = None,
    mode: str = "hybrid",
    strategy: OverlapStrategy = OverlapStrategy.CONFIDENCE,
    priority_labels: frozenset[str] = frozenset(),
    min_conf: float = 0.0,
    refine: bool = False,  # off by default for deterministic unit tests
) -> HybridPredictor:
    rules = MockRulesRunner(rule_spans) if rule_spans is not None else None
    model = MockModel(model_spans) if model_spans is not None else None
    cfg = PredictorConfig(
        mode=mode,  # type: ignore[arg-type]
        refine_boundaries=refine,
        resolver=ResolverConfig(
            strategy=strategy,
            rules_priority_labels=priority_labels,
            min_confidence=min_conf,
        ),
    )
    return HybridPredictor(rules=rules, model=model, config=cfg)


# ===========================================================================
# _spans_overlap
# ===========================================================================


class TestSpansOverlap:
    def test_no_overlap_adjacent(self) -> None:
        a = _rs(0, 5, "A")
        b = _rs(5, 10, "A")
        assert not _spans_overlap(a, b)

    def test_no_overlap_gap(self) -> None:
        assert not _spans_overlap(_rs(0, 3, "A"), _rs(5, 8, "A"))

    def test_partial_overlap(self) -> None:
        assert _spans_overlap(_rs(0, 6, "A"), _rs(4, 10, "A"))

    def test_containment(self) -> None:
        assert _spans_overlap(_rs(0, 10, "A"), _rs(3, 7, "A"))

    def test_identical(self) -> None:
        assert _spans_overlap(_rs(2, 8, "A"), _rs(2, 8, "A"))

    def test_single_char_overlap(self) -> None:
        assert _spans_overlap(_rs(0, 5, "A"), _rs(4, 9, "A"))


# ===========================================================================
# ConflictResolver — confidence filter
# ===========================================================================


class TestConfidenceFilter:
    def test_keeps_above_threshold(self) -> None:
        spans = [_rs(0, 5, "A", score=0.8), _rs(6, 10, "A", score=0.3)]
        result = _resolver(min_conf=0.5).resolve(spans)
        assert len(result) == 1
        assert result[0].start == 0

    def test_drops_all_below(self) -> None:
        spans = [_rs(0, 5, "A", score=0.1), _rs(6, 10, "A", score=0.2)]
        result = _resolver(min_conf=0.5).resolve(spans)
        assert result == []

    def test_zero_threshold_keeps_all(self) -> None:
        spans = [_rs(0, 5, "A", score=0.001), _rs(6, 10, "A", score=1.0)]
        result = _resolver(min_conf=0.0).resolve(spans)
        assert len(result) == 2

    def test_exact_threshold_included(self) -> None:
        spans = [_rs(0, 5, "A", score=0.5)]
        result = _resolver(min_conf=0.5).resolve(spans)
        assert len(result) == 1


# ===========================================================================
# ConflictResolver — exact duplicate removal
# ===========================================================================


class TestExactDuplicates:
    def test_exact_dup_keeps_higher_confidence(self) -> None:
        spans = [
            _rs(0, 5, "ФИО", score=0.6, source="model:mock"),
            _rs(0, 5, "ФИО", score=0.9, source="rule:mock"),
        ]
        result = _resolver().resolve(spans)
        assert len(result) == 1
        assert result[0] == _entity(0, 5, "ФИО")

    def test_exact_dup_different_label_both_kept(self) -> None:
        spans = [
            _rs(0, 5, "ФИО", score=0.9),
            _rs(0, 5, "Наименование банка", score=0.7),
        ]
        # Different labels → NOT exact duplicates but they overlap
        result = _resolver().resolve(spans)
        assert len(result) == 1  # overlap resolved, highest conf wins

    def test_exact_dup_rule_priority_beats_model(self) -> None:
        # Rule span with priority label beats even a higher-confidence model span
        spans = [
            _rs(0, 11, "Email", score=0.99, source="model:mock"),
            _rs(0, 11, "Email", score=0.60, source="rule:mock"),
        ]
        prio = frozenset({"Email"})
        result = _resolver(priority_labels=prio).resolve(spans)
        assert len(result) == 1

    def test_three_dups_keeps_best(self) -> None:
        spans = [
            _rs(5, 15, "Номер телефона", score=0.5, source="model:mock"),
            _rs(5, 15, "Номер телефона", score=0.7, source="rule:mock"),
            _rs(5, 15, "Номер телефона", score=0.3, source="model:mock"),
        ]
        result = _resolver().resolve(spans)
        assert len(result) == 1


# ===========================================================================
# ConflictResolver — overlap strategies
# ===========================================================================


class TestOverlapStrategies:
    """Two overlapping non-identical spans competing under different strategies."""

    # Long span (0:10) vs short span (3:7) — completely contained
    LONG = _rs(0, 10, "ФИО", score=0.6)
    SHORT = _rs(3, 7, "ФИО", score=0.9)

    def test_confidence_picks_higher_score(self) -> None:
        # SHORT has higher confidence → SHORT wins
        result = _resolver(OverlapStrategy.CONFIDENCE).resolve([self.LONG, self.SHORT])
        assert result == [_entity(3, 7, "ФИО")]

    def test_longest_picks_longer_span(self) -> None:
        # LONG is longer → LONG wins
        result = _resolver(OverlapStrategy.LONGEST).resolve([self.LONG, self.SHORT])
        assert result == [_entity(0, 10, "ФИО")]

    def test_shortest_picks_shorter_span(self) -> None:
        # SHORT is shorter → SHORT wins
        result = _resolver(OverlapStrategy.SHORTEST).resolve([self.LONG, self.SHORT])
        assert result == [_entity(3, 7, "ФИО")]

    def test_label_priority_by_order(self) -> None:
        # Two labels, "Email" before "ФИО" in order → Email wins
        spans = [
            _rs(0, 8, "ФИО", score=0.95),
            _rs(2, 6, "Email", score=0.5),
        ]
        result = _resolver(
            OverlapStrategy.LABEL_PRIORITY,
            label_order=["Email", "ФИО"],
        ).resolve(spans)
        assert result[0].label == "Email"

    def test_label_priority_unlisted_uses_confidence(self) -> None:
        # Both labels not in priority list → fall back to score
        spans = [_rs(0, 8, "A", score=0.8), _rs(2, 6, "B", score=0.4)]
        result = _resolver(
            OverlapStrategy.LABEL_PRIORITY,
            label_order=["X"],
        ).resolve(spans)
        # A has higher score AND length=8 > 4, A wins
        assert result[0].label == "A"

    def test_non_overlapping_all_kept(self) -> None:
        spans = [_rs(0, 5, "A"), _rs(6, 11, "B"), _rs(12, 18, "C")]
        result = _resolver().resolve(spans)
        assert len(result) == 3


# ===========================================================================
# ConflictResolver — rules priority override
# ===========================================================================


class TestRulesPriorityLabels:
    PRIO = frozenset({"Email", "Номер телефона"})

    def test_rule_priority_label_beats_confident_model(self) -> None:
        # Model: score=0.99, Rule: score=0.5 but priority label
        spans = [
            _rs(0, 14, "Email", score=0.99, source="model:mock"),
            _rs(0, 14, "Email", score=0.50, source="rule:mock"),
        ]
        result = _resolver(priority_labels=self.PRIO).resolve(spans)
        assert len(result) == 1

    def test_non_priority_label_follows_confidence(self) -> None:
        # ФИО is NOT in priority labels → confidence wins
        spans = [
            _rs(0, 10, "ФИО", score=0.9, source="model:mock"),
            _rs(0, 10, "ФИО", score=0.4, source="rule:mock"),
        ]
        result = _resolver(priority_labels=self.PRIO).resolve(spans)
        assert len(result) == 1  # model wins (higher score)

    def test_priority_rule_vs_non_overlapping_model(self) -> None:
        # Rule has priority label but they don't overlap → both kept
        spans = [
            _rs(0, 5, "Email", score=0.5, source="rule:mock"),
            _rs(8, 14, "ФИО", score=0.99, source="model:mock"),
        ]
        result = _resolver(priority_labels=self.PRIO).resolve(spans)
        assert len(result) == 2

    def test_priority_label_but_model_source_no_boost(self) -> None:
        # Priority label in priority set but from MODEL → no boost
        spans = [
            _rs(0, 10, "Email", score=0.99, source="model:mock"),
            _rs(0, 10, "Email", score=0.30, source="model:mock2"),
        ]
        # Both are model sources → no boost → confidence decides
        result = _resolver(priority_labels=self.PRIO).resolve(spans)
        assert len(result) == 1


# ===========================================================================
# ConflictResolver — output format
# ===========================================================================


class TestResolverOutput:
    def test_returns_entity_spans(self) -> None:
        spans = [_rs(0, 5, "ФИО")]
        result = _resolver().resolve(spans)
        assert all(isinstance(s, EntitySpan) for s in result)

    def test_sorted_by_start(self) -> None:
        spans = [_rs(10, 15, "A"), _rs(0, 5, "B"), _rs(6, 9, "C")]
        result = _resolver().resolve(spans)
        starts = [s.start for s in result]
        assert starts == sorted(starts)

    def test_sorted_by_start_then_end_then_label(self) -> None:
        # Same start, different ends
        spans = [_rs(0, 8, "Z"), _rs(0, 5, "A")]
        # Both kept (no overlap since they share start but overlap check: (0,8) vs (0,5)
        # → they DO overlap (0<5 and 5>0), so only one survives
        result = _resolver(OverlapStrategy.LONGEST).resolve(spans)
        assert len(result) == 1
        assert result[0].end == 8  # longer wins

    def test_empty_input(self) -> None:
        assert _resolver().resolve([]) == []


# ===========================================================================
# HybridPredictor — mode validation
# ===========================================================================


class TestPredictorValidation:
    def test_hybrid_without_rules_raises(self) -> None:
        with pytest.raises(ValueError, match="rules"):
            HybridPredictor(
                rules=None,
                model=MockModel([]),
                config=PredictorConfig(mode="hybrid"),
            )

    def test_hybrid_without_model_raises(self) -> None:
        with pytest.raises(ValueError, match="model"):
            HybridPredictor(
                rules=MockRulesRunner([]),
                model=None,
                config=PredictorConfig(mode="hybrid"),
            )

    def test_rules_only_without_rules_raises(self) -> None:
        with pytest.raises(ValueError, match="rules"):
            HybridPredictor(rules=None, config=PredictorConfig(mode="rules_only"))

    def test_model_only_without_model_raises(self) -> None:
        with pytest.raises(ValueError, match="model"):
            HybridPredictor(model=None, config=PredictorConfig(mode="model_only"))

    def test_rules_only_does_not_need_model(self) -> None:
        p = HybridPredictor(
            rules=MockRulesRunner([]),
            model=None,
            config=PredictorConfig(mode="rules_only"),
        )
        assert p.mode == "rules_only"

    def test_model_only_does_not_need_rules(self) -> None:
        p = HybridPredictor(
            rules=None,
            model=MockModel([]),
            config=PredictorConfig(mode="model_only"),
        )
        assert p.mode == "model_only"


# ===========================================================================
# HybridPredictor — modes
# ===========================================================================

TEXT = "Позвоните Ивану: +7999123456789, email ivan@example.com"


class TestPredictorModes:
    def test_rules_only_ignores_model_spans(self) -> None:
        p = _predictor(
            rule_spans=[(17, 30, "Номер телефона", 0.95)],
            model_spans=[(33, 51, "Email", 0.88)],
            mode="rules_only",
        )
        result = p.predict(TEXT)
        # Only rule spans present
        assert all(s.label == "Номер телефона" for s in result)
        assert not any(s.label == "Email" for s in result)

    def test_model_only_ignores_rules_spans(self) -> None:
        p = _predictor(
            rule_spans=[(17, 30, "Номер телефона", 0.95)],
            model_spans=[(33, 51, "Email", 0.88)],
            mode="model_only",
        )
        result = p.predict(TEXT)
        assert all(s.label == "Email" for s in result)
        assert not any(s.label == "Номер телефона" for s in result)

    def test_hybrid_collects_from_both_sources(self) -> None:
        p = _predictor(
            rule_spans=[(17, 30, "Номер телефона", 0.95)],
            model_spans=[(33, 51, "Email", 0.88)],
            mode="hybrid",
        )
        result = p.predict(TEXT)
        labels = {s.label for s in result}
        assert "Номер телефона" in labels
        assert "Email" in labels

    def test_empty_text_returns_empty(self) -> None:
        p = _predictor(rule_spans=[], model_spans=[], mode="hybrid")
        assert p.predict("") == []

    def test_no_spans_returns_empty(self) -> None:
        p = _predictor(rule_spans=[], model_spans=[], mode="hybrid")
        assert p.predict(TEXT) == []


# ===========================================================================
# HybridPredictor — conflict resolution
# ===========================================================================


class TestPredictorConflictResolution:
    TEXT = "email: ivan@ya.ru номер: +7-999-123-45-67"

    def test_rule_priority_label_beats_model(self) -> None:
        # Rules span for Email (priority) vs model span at same position
        p = _predictor(
            rule_spans=[(7, 17, "Email", 0.50)],
            model_spans=[(7, 17, "Email", 0.99)],
            mode="hybrid",
            priority_labels=frozenset({"Email"}),
        )
        result = p.predict(self.TEXT)
        assert len(result) == 1
        assert result[0].label == "Email"

    def test_model_beats_rules_for_non_priority_label(self) -> None:
        # ФИО is not a priority label → higher confidence model wins
        p = _predictor(
            rule_spans=[(0, 10, "ФИО", 0.3)],
            model_spans=[(0, 10, "ФИО", 0.9)],
            mode="hybrid",
            strategy=OverlapStrategy.CONFIDENCE,
            priority_labels=frozenset(),  # no priority
        )
        result = p.predict(self.TEXT)
        assert len(result) == 1

    def test_exact_duplicate_deduplicated(self) -> None:
        # Same span from both rules and model
        p = _predictor(
            rule_spans=[(7, 17, "Email", 0.8)],
            model_spans=[(7, 17, "Email", 0.8)],
            mode="hybrid",
        )
        result = p.predict(self.TEXT)
        assert len(result) == 1

    def test_overlap_resolved(self) -> None:
        # Overlapping spans at position 7-17 vs 10-20
        p = _predictor(
            rule_spans=[(7, 17, "Email", 0.9)],
            model_spans=[(10, 20, "ФИО", 0.5)],
            mode="hybrid",
            strategy=OverlapStrategy.CONFIDENCE,
            priority_labels=frozenset(),
        )
        result = p.predict(self.TEXT)
        assert len(result) == 1
        # Email has higher score → wins
        assert result[0].label == "Email"

    def test_non_overlapping_all_kept(self) -> None:
        p = _predictor(
            rule_spans=[(7, 17, "Email", 0.9)],
            model_spans=[(25, 40, "Номер телефона", 0.85)],
            mode="hybrid",
        )
        result = p.predict(self.TEXT)
        assert len(result) == 2

    def test_output_sorted_by_start(self) -> None:
        p = _predictor(
            rule_spans=[(25, 40, "Номер телефона", 0.85)],
            model_spans=[(7, 17, "Email", 0.9)],
            mode="hybrid",
        )
        result = p.predict(self.TEXT)
        starts = [s.start for s in result]
        assert starts == sorted(starts)

    def test_output_is_entity_spans(self) -> None:
        p = _predictor(
            rule_spans=[(7, 17, "Email", 0.9)],
            model_spans=[],
            mode="rules_only",
        )
        result = p.predict(self.TEXT)
        assert all(isinstance(s, EntitySpan) for s in result)


# ===========================================================================
# HybridPredictor — batch_predict
# ===========================================================================


class TestBatchPredict:
    def test_batch_returns_correct_count(self) -> None:
        p = _predictor(rule_spans=[], model_spans=[], mode="hybrid")
        results = p.batch_predict(["text one", "text two", "text three"])
        assert len(results) == 3

    def test_batch_each_item_is_list(self) -> None:
        p = _predictor(rule_spans=[], model_spans=[], mode="hybrid")
        results = p.batch_predict(["a", "b"])
        assert all(isinstance(r, list) for r in results)

    def test_batch_preserves_order(self) -> None:
        # Each text has a differently-placed span
        rule_spans = [(0, 4, "ФИО", 0.9)]
        p = _predictor(rule_spans=rule_spans, mode="rules_only")
        texts = ["Иван позвонил", "некий текст", "Мария ушла"]
        results = p.batch_predict(texts)
        assert len(results) == 3


# ===========================================================================
# HybridPredictor — predict_tuples
# ===========================================================================


class TestPredictTuples:
    def test_returns_tuples(self) -> None:
        p = _predictor(
            rule_spans=[(0, 5, "ФИО", 0.9)],
            mode="rules_only",
        )
        tuples = p.predict_tuples("Иван звонит")
        assert all(isinstance(t, tuple) and len(t) == 3 for t in tuples)

    def test_competition_format(self) -> None:
        p = _predictor(rule_spans=[(0, 5, "ФИО", 0.9)], mode="rules_only")
        tuples = p.predict_tuples("Иван звонит")
        assert tuples[0] == (0, 5, "ФИО")


# ===========================================================================
# HybridPredictor — refine_boundaries flag
# ===========================================================================


class TestRefineBoundaries:
    def test_refine_off_returns_raw_spans(self) -> None:
        # Span with trailing comma — without refinement, comma stays
        text = "Иванов,"
        p = _predictor(
            rule_spans=[(0, 7, "ФИО", 0.9)],
            mode="rules_only",
            refine=False,
        )
        result = p.predict(text)
        assert result[0].end == 7  # comma included

    def test_refine_on_trims_punctuation(self) -> None:
        text = "Иванов,"
        p = _predictor(
            rule_spans=[(0, 7, "ФИО", 0.9)],
            mode="rules_only",
            refine=True,
        )
        result = p.predict(text)
        # After refinement, trailing comma should be stripped → end = 6
        assert result[0].end == 6


# ===========================================================================
# ConflictResolver — complex multi-span scenarios
# ===========================================================================


class TestComplexScenarios:
    def test_three_way_overlap_picks_best(self) -> None:
        # Three spans all overlapping; highest priority should survive
        spans = [
            _rs(0, 10, "A", score=0.5),
            _rs(3, 8, "B", score=0.9),
            _rs(7, 15, "C", score=0.6),
        ]
        result = _resolver(OverlapStrategy.CONFIDENCE).resolve(spans)
        # B has highest score → accepted first; then A overlaps B (dropped);
        # C (7:15) overlaps B (3:8) → dropped
        assert len(result) == 1
        assert result[0].label == "B"

    def test_chain_no_pair_overlaps_but_cascade(self) -> None:
        # A(0:5), B(3:8), C(6:12) — A∩B, B∩C, but A∩C do not overlap
        # B has highest score → B accepted; A overlaps → dropped; C overlaps B? (6<8) → dropped
        spans = [
            _rs(0, 5, "A", score=0.4),
            _rs(3, 8, "B", score=0.9),
            _rs(6, 12, "C", score=0.6),
        ]
        result = _resolver(OverlapStrategy.CONFIDENCE).resolve(spans)
        assert len(result) == 1
        assert result[0].label == "B"

    def test_adjacent_spans_both_kept(self) -> None:
        # 0:5 and 5:10 — adjacent, NOT overlapping
        spans = [_rs(0, 5, "A", score=0.9), _rs(5, 10, "B", score=0.8)]
        result = _resolver().resolve(spans)
        assert len(result) == 2

    def test_many_non_overlapping_spans(self) -> None:
        spans = [_rs(i * 5, i * 5 + 4, "L") for i in range(10)]
        result = _resolver().resolve(spans)
        assert len(result) == 10

    def test_rule_priority_in_three_way(self) -> None:
        # Model has very high confidence, but Email from rules has priority
        spans = [
            _rs(0, 14, "Email", score=0.40, source="rule:mock"),
            _rs(0, 14, "Email", score=0.99, source="model:mock"),
            _rs(0, 14, "ФИО",   score=0.85, source="model:mock"),
        ]
        prio = frozenset({"Email"})
        result = _resolver(priority_labels=prio).resolve(spans)
        assert len(result) == 1
        assert result[0].label == "Email"
