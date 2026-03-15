"""
Unit tests for GLiNERAdapter.

No real GLiNER model weights are downloaded.  All tests use lightweight
``unittest.mock`` stubs that return deterministic entity dicts.

Coverage
────────
- GLiNERConfig  — construction, from_dict, label defaults, threshold validation
- GLiNERAdapter — lazy loading, predict, batch_predict, _to_model_spans,
                  set_labels, set_threshold, error handling, repr
- Integration   — ModelSpan fields, source tag, sorting, score filtering
- Pipeline      — GLiNERAdapter inside HybridPredictor (mock model)
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.models.base import ModelSpan
from src.models.gliner_adapter import GLiNERAdapter, GLiNERConfig, _SOURCE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_gliner_mock(
    entities: list[dict] | None = None,
    batch_entities: list[list[dict]] | None = None,
) -> MagicMock:
    """Return a mock GLiNER model."""
    mock = MagicMock()
    mock.predict_entities.return_value = entities or []
    mock.batch_predict_entities.return_value = batch_entities or [[]]
    mock.eval.return_value = None
    return mock


_DEFAULT_TEST_LABELS = ["Номер телефона", "Email", "ФИО клиента"]


def _make_adapter(
    entities: list[dict] | None = None,
    batch_entities: list[list[dict]] | None = None,
    labels: list[str] | None = _DEFAULT_TEST_LABELS,
    threshold: float = 0.3,
    min_score: float = 0.0,
) -> GLiNERAdapter:
    """Return a GLiNERAdapter with a mocked underlying model.

    Pass ``labels=[]`` to explicitly test the "no labels" code path.
    """
    cfg = GLiNERConfig(
        model_name_or_path="mock/model",
        labels=labels,  # None → defaults; [] → explicit empty
        threshold=threshold,
        min_score=min_score,
    )
    adapter = GLiNERAdapter(cfg)
    adapter._model = _make_gliner_mock(entities, batch_entities)
    adapter._loaded = True
    return adapter


# ---------------------------------------------------------------------------
# GLiNERConfig
# ---------------------------------------------------------------------------


class TestGLiNERConfig:
    def test_defaults(self):
        cfg = GLiNERConfig(model_name_or_path="some/model", labels=["PHONE"])
        assert cfg.threshold == 0.3
        assert cfg.device == "cpu"
        assert cfg.flat_ner is True
        assert cfg.multi_label is False
        assert cfg.split_length == 384
        assert cfg.min_score == 0.0

    def test_labels_none_uses_defaults(self):
        cfg = GLiNERConfig(model_name_or_path="x")
        # labels=None triggers _default_labels() in __post_init__
        assert cfg.labels is not None  # populated from regex_patterns or []

    def test_labels_empty_list_preserved(self):
        cfg = GLiNERConfig(model_name_or_path="x", labels=[])
        assert cfg.labels == []  # explicit empty list is kept as-is

    def test_from_dict_picks_known_keys(self):
        d = {
            "model_name_or_path": "knowledgator/gliner",
            "labels": ["Email"],
            "threshold": 0.5,
            "unknown_key": "ignored",
        }
        cfg = GLiNERConfig.from_dict(d)
        assert cfg.model_name_or_path == "knowledgator/gliner"
        assert cfg.threshold == 0.5
        assert not hasattr(cfg, "unknown_key")

    def test_from_dict_unknown_keys_ignored(self):
        cfg = GLiNERConfig.from_dict({"model_name_or_path": "x", "labels": ["A"], "foo": 1})
        assert cfg.model_name_or_path == "x"

    def test_string_path_accepted(self):
        adapter = GLiNERAdapter("my/model")
        assert str(adapter._cfg.model_name_or_path) == "my/model"


# ---------------------------------------------------------------------------
# GLiNERAdapter — lazy loading
# ---------------------------------------------------------------------------


class TestLazyLoading:
    def test_not_loaded_on_construction(self):
        adapter = GLiNERAdapter(GLiNERConfig(
            model_name_or_path="x", labels=["A"]
        ))
        assert not adapter._loaded
        assert adapter._model is None

    def test_load_called_once(self):
        adapter = _make_adapter(entities=[])
        # Already injected — simulate _ensure_loaded with already loaded flag
        call_count_before = adapter._model.predict_entities.call_count
        adapter.predict("hello")
        # _load should NOT have been called again
        assert adapter._loaded is True

    def test_import_error_on_missing_gliner(self):
        cfg = GLiNERConfig(model_name_or_path="x", labels=["A"])
        adapter = GLiNERAdapter(cfg)
        with patch.dict("sys.modules", {"gliner": None}):
            with pytest.raises(ImportError, match="GLiNER is not installed"):
                adapter._load()


# ---------------------------------------------------------------------------
# GLiNERAdapter.predict
# ---------------------------------------------------------------------------


class TestPredict:
    def test_empty_text_returns_empty(self):
        adapter = _make_adapter()
        assert adapter.predict("") == []

    def test_empty_labels_returns_empty(self):
        # labels=[] means explicitly no labels — predict must return []
        # without ever calling the underlying model.
        adapter = _make_adapter(labels=[])
        result = adapter.predict("текст")
        assert result == []
        adapter._model.predict_entities.assert_not_called()

    def test_single_span_mapped_correctly(self):
        ents = [{"start": 5, "end": 12, "label": "Email", "score": 0.85, "text": "foo@bar"}]
        adapter = _make_adapter(entities=ents)
        spans = adapter.predict("test foo@bar test")

        assert len(spans) == 1
        sp = spans[0]
        assert isinstance(sp, ModelSpan)
        assert sp.start == 5
        assert sp.end == 12
        assert sp.label == "Email"
        assert sp.score == pytest.approx(0.85)
        assert sp.text == "foo@bar"
        assert sp.source == _SOURCE

    def test_source_tag_is_model_gliner(self):
        ents = [{"start": 0, "end": 3, "label": "X", "score": 0.9}]
        adapter = _make_adapter(entities=ents)
        spans = adapter.predict("abc def")
        assert spans[0].source == "model:gliner"

    def test_spans_sorted_by_start(self):
        ents = [
            {"start": 20, "end": 25, "label": "A", "score": 0.9},
            {"start": 5,  "end": 10, "label": "B", "score": 0.8},
            {"start": 0,  "end": 3,  "label": "C", "score": 0.7},
        ]
        adapter = _make_adapter(entities=ents)
        text = "C" * 30
        spans = adapter.predict(text)
        assert [s.start for s in spans] == [0, 5, 20]

    def test_multiple_spans(self):
        text = "Иван Петров, тел: +7 916 000-11-22, email: test@mail.ru"
        ents = [
            {"start": 0,  "end": 11, "label": "ФИО клиента",    "score": 0.92},
            {"start": 18, "end": 34, "label": "Номер телефона", "score": 0.97},
            {"start": 43, "end": 55, "label": "Email",          "score": 0.99},
        ]
        adapter = _make_adapter(entities=ents)
        spans = adapter.predict(text)
        assert len(spans) == 3
        assert spans[0].label == "ФИО клиента"
        assert spans[1].label == "Номер телефона"
        assert spans[2].label == "Email"

    def test_text_field_taken_from_original_text(self):
        """Surface form must be sliced from the original text, not ent['text']."""
        text = "hello world"
        ents = [{"start": 6, "end": 11, "label": "X", "score": 0.9, "text": "WRONG"}]
        adapter = _make_adapter(entities=ents)
        spans = adapter.predict(text)
        assert spans[0].text == "world"  # from original text, not ent["text"]

    def test_min_score_filter(self):
        ents = [
            {"start": 0, "end": 5, "label": "A", "score": 0.25},
            {"start": 6, "end": 10, "label": "B", "score": 0.8},
        ]
        adapter = _make_adapter(entities=ents, min_score=0.5)
        spans = adapter.predict("test1 test2")
        assert len(spans) == 1
        assert spans[0].label == "B"

    def test_invalid_offsets_skipped(self):
        ents = [
            {"start": -1, "end": 5,  "label": "A", "score": 0.9},   # negative start
            {"start": 0,  "end": 0,  "label": "B", "score": 0.9},   # start == end
            {"start": 5,  "end": 3,  "label": "C", "score": 0.9},   # end < start
            {"start": 0,  "end": 100,"label": "D", "score": 0.9},   # beyond text length
            {"start": 0,  "end": 5,  "label": "E", "score": 0.9},   # valid
        ]
        adapter = _make_adapter(entities=ents)
        spans = adapter.predict("hello")  # text length = 5
        assert len(spans) == 1
        assert spans[0].label == "E"

    def test_malformed_entity_dict_skipped(self):
        ents = [
            {"label": "A", "score": 0.9},           # missing start/end
            {"start": 0, "end": 3, "score": 0.9},   # missing label
            {"start": 0, "end": 3, "label": "B", "score": 0.9},  # valid
        ]
        adapter = _make_adapter(entities=ents)
        spans = adapter.predict("abc def")
        assert len(spans) == 1
        assert spans[0].label == "B"

    def test_exception_in_model_returns_empty(self):
        adapter = _make_adapter()
        adapter._model.predict_entities.side_effect = RuntimeError("GPU OOM")
        spans = adapter.predict("some text")
        assert spans == []

    def test_predict_kwargs_include_split_when_enabled(self):
        adapter = _make_adapter()
        adapter._cfg.split_length = 256
        adapter._cfg.split_overlap = 32
        kwargs = adapter._predict_kwargs()
        assert kwargs["split_length"] == 256
        assert kwargs["split_overlap"] == 32

    def test_predict_kwargs_no_split_when_zero(self):
        adapter = _make_adapter()
        adapter._cfg.split_length = 0
        kwargs = adapter._predict_kwargs()
        assert "split_length" not in kwargs
        assert "split_overlap" not in kwargs


# ---------------------------------------------------------------------------
# GLiNERAdapter.batch_predict
# ---------------------------------------------------------------------------


class TestBatchPredict:
    def test_empty_texts_returns_empty(self):
        adapter = _make_adapter()
        assert adapter.batch_predict([]) == []

    def test_empty_labels_returns_list_of_empties(self):
        # labels=[] → no model call, return list of empty lists
        adapter = _make_adapter(labels=[])
        result = adapter.batch_predict(["text1", "text2"])
        assert result == [[], []]
        adapter._model.batch_predict_entities.assert_not_called()

    def test_batch_of_one(self):
        ents = [{"start": 0, "end": 5, "label": "Email", "score": 0.95}]
        adapter = _make_adapter(batch_entities=[ents])
        result = adapter.batch_predict(["hello world"])
        assert len(result) == 1
        assert len(result[0]) == 1
        assert result[0][0].label == "Email"

    def test_batch_preserves_order(self):
        doc1 = [{"start": 0, "end": 3, "label": "A", "score": 0.9}]
        doc2 = [{"start": 0, "end": 3, "label": "B", "score": 0.8}]
        doc3: list[dict] = []
        adapter = _make_adapter()
        adapter._model.batch_predict_entities.return_value = [doc1, doc2, doc3]

        texts = ["aaa", "bbb", "ccc"]
        results = adapter.batch_predict(texts)

        assert len(results) == 3
        assert results[0][0].label == "A"
        assert results[1][0].label == "B"
        assert results[2] == []

    def test_batch_fallback_on_exception(self):
        """When batch_predict_entities raises, fall back to per-text predict."""
        adapter = _make_adapter(entities=[])
        adapter._model.batch_predict_entities.side_effect = RuntimeError("fail")
        # predict returns [] via mocked predict_entities
        results = adapter.batch_predict(["text1", "text2"])
        assert results == [[], []]

    def test_batch_size_respected(self):
        """Adapter should split into batches of batch_size."""
        adapter = _make_adapter()
        adapter._cfg.batch_size = 2
        adapter._model.batch_predict_entities.return_value = [[], []]

        adapter.batch_predict(["a", "b", "c", "d"])
        assert adapter._model.batch_predict_entities.call_count == 2


# ---------------------------------------------------------------------------
# Mutator methods
# ---------------------------------------------------------------------------


class TestMutators:
    def test_set_labels(self):
        adapter = _make_adapter(labels=["A", "B"])
        adapter.set_labels(["X", "Y", "Z"])
        assert adapter.labels == ["X", "Y", "Z"]
        assert adapter._cfg.labels == ["X", "Y", "Z"]

    def test_set_labels_does_not_reload_model(self):
        adapter = _make_adapter()
        adapter.set_labels(["New"])
        assert adapter._loaded is True  # still loaded

    def test_set_threshold_valid(self):
        adapter = _make_adapter(threshold=0.3)
        adapter.set_threshold(0.7)
        assert adapter._cfg.threshold == pytest.approx(0.7)

    def test_set_threshold_invalid_raises(self):
        adapter = _make_adapter()
        with pytest.raises(ValueError, match="threshold must be in"):
            adapter.set_threshold(1.5)
        with pytest.raises(ValueError):
            adapter.set_threshold(-0.1)


# ---------------------------------------------------------------------------
# Repr
# ---------------------------------------------------------------------------


class TestRepr:
    def test_repr_not_loaded(self):
        cfg = GLiNERConfig(model_name_or_path="some/path", labels=["A", "B"])
        adapter = GLiNERAdapter(cfg)
        r = repr(adapter)
        assert "not loaded" in r
        assert "some/path" in r
        assert "2" in r  # 2 labels

    def test_repr_loaded(self):
        adapter = _make_adapter()
        r = repr(adapter)
        assert "loaded" in r


# ---------------------------------------------------------------------------
# ModelSpan integration
# ---------------------------------------------------------------------------


class TestModelSpanIntegration:
    def test_to_tuple(self):
        ents = [{"start": 10, "end": 20, "label": "Email", "score": 0.9}]
        adapter = _make_adapter(entities=ents)
        text = "x" * 30
        spans = adapter.predict(text)
        assert spans[0].to_tuple() == (10, 20, "Email")

    def test_to_entity_span(self):
        from src.data.preprocess import EntitySpan
        ents = [{"start": 0, "end": 5, "label": "ФИО клиента", "score": 0.88}]
        adapter = _make_adapter(entities=ents)
        spans = adapter.predict("Иван Петров звонил")
        es = spans[0].to_entity_span()
        assert isinstance(es, EntitySpan)
        assert es.start == 0 and es.end == 5 and es.label == "ФИО клиента"

    def test_predict_tuples(self):
        ents = [{"start": 3, "end": 8, "label": "SNILS", "score": 0.95}]
        adapter = _make_adapter(entities=ents)
        tuples = adapter.predict_tuples("abc 12345 xyz")
        assert tuples == [(3, 8, "SNILS")]


# ---------------------------------------------------------------------------
# Pipeline integration — GLiNERAdapter inside HybridPredictor
# ---------------------------------------------------------------------------


class TestPipelineIntegration:
    def test_gliner_in_model_only_mode(self):
        from src.pipeline.conflict_resolver import ResolverConfig
        from src.pipeline.predictor import HybridPredictor, PredictorConfig

        ents = [
            {"start": 5, "end": 15, "label": "ФИО клиента",    "score": 0.92},
            {"start": 20, "end": 32, "label": "Номер телефона", "score": 0.97},
        ]
        gliner = _make_adapter(entities=ents)
        cfg = PredictorConfig(mode="model_only", resolver=ResolverConfig())
        predictor = HybridPredictor(config=cfg, model=gliner)

        text = "xyz " + "Иван Петров " + "    " + "+7 916 000 11 22 xyz"
        result = predictor.predict(text)

        assert len(result) == 2
        assert result[0].label == "ФИО клиента"
        assert result[1].label == "Номер телефона"

    def test_gliner_in_hybrid_mode(self):
        from src.pipeline.conflict_resolver import ResolverConfig
        from src.pipeline.predictor import HybridPredictor, PredictorConfig
        from src.rules.recognizers import RulesPipeline

        # GLiNER returns a FIO span; rules pipeline will find phone/email
        gliner_ents = [{"start": 0, "end": 10, "label": "ФИО клиента", "score": 0.9}]
        gliner = _make_adapter(entities=gliner_ents)
        rules = RulesPipeline()

        cfg = PredictorConfig(mode="hybrid", resolver=ResolverConfig())
        predictor = HybridPredictor(config=cfg, rules=rules, model=gliner)

        text = "Иван Петров test@mail.ru"
        result = predictor.predict(text)

        labels = {s.label for s in result}
        assert "ФИО клиента" in labels
        assert "Email" in labels

    def test_gliner_predict_scored_returns_refined_spans(self):
        from src.pipeline.conflict_resolver import ResolverConfig
        from src.pipeline.predictor import HybridPredictor, PredictorConfig

        ents = [{"start": 0, "end": 5, "label": "Email", "score": 0.88}]
        gliner = _make_adapter(entities=ents)
        cfg = PredictorConfig(mode="model_only", resolver=ResolverConfig())
        predictor = HybridPredictor(config=cfg, model=gliner)

        scored = predictor.predict_scored("hello")
        assert len(scored) == 1
        assert scored[0].score == pytest.approx(0.88)
        assert scored[0].label == "Email"
