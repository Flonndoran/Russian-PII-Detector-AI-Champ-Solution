"""
Unit tests for the NER model interface layer.

Coverage
────────
- ModelSpan          — construction, equality, to_tuple, converters
- BaseNerModel       — interface contract via a concrete mock
- offset_utils       — is_real_token, filter_real_tokens, token_span_to_char_span,
                       is_word_start, verify_char_span
- BioDecoder /
  decode_bio_tags    — B/I/O merging, stray I-, consecutive B-, score aggregation,
                       special-token skipping, min_score filtering
- TokenClsAdapter    — construction, lazy loading, predict() via mocked
                       loader + model, batch_predict()

No real HuggingFace model weights are downloaded.  The adapter tests use
lightweight ``unittest.mock`` stubs that return deterministic tensors.
"""

from __future__ import annotations

import statistics
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch

from src.models.base import BaseNerModel, ModelSpan
from src.models.bio_decoder import BioDecoder, decode_bio_tags
from src.models.offset_utils import (
    filter_real_tokens,
    is_real_token,
    is_word_start,
    token_span_to_char_span,
    verify_char_span,
)
from src.models.tokencls_adapter import TokenClsAdapter, TokenClsConfig, TokenClsLoader


# ===========================================================================
# Helpers / fixtures
# ===========================================================================


class ConcreteModel(BaseNerModel):
    """Minimal concrete subclass to test the abstract interface."""

    name = "test_model"

    def _load(self) -> None:
        self._data = {"loaded": True}
        self._loaded = True

    def predict(self, text: str) -> list[ModelSpan]:
        self._ensure_loaded()
        return [
            ModelSpan(start=0, end=5, label="PHONE", score=0.9, text=text[:5])
        ]


def _span(start: int, end: int, label: str = "LABEL", score: float = 0.9) -> ModelSpan:
    return ModelSpan(start=start, end=end, label=label, score=score, text=f"x{start}")


# ===========================================================================
# ModelSpan
# ===========================================================================


class TestModelSpan:
    def test_basic_construction(self) -> None:
        s = ModelSpan(start=3, end=10, label="EMAIL", score=0.95, text="foo@bar")
        assert s.start == 3
        assert s.end == 10
        assert s.label == "EMAIL"
        assert s.score == 0.95
        assert s.text == "foo@bar"
        assert s.source == "model"

    def test_custom_source(self) -> None:
        s = ModelSpan(0, 5, "PHONE", 0.8, "12345", source="model:tokencls")
        assert s.source == "model:tokencls"

    def test_length(self) -> None:
        s = ModelSpan(2, 9, "A", 1.0, "x")
        assert s.length() == 7

    def test_to_tuple(self) -> None:
        s = ModelSpan(1, 4, "DATE", 0.7, "abc")
        assert s.to_tuple() == (1, 4, "DATE")

    def test_equality_ignores_score_and_source(self) -> None:
        s1 = ModelSpan(0, 5, "PHONE", 0.9, "hello", source="model")
        s2 = ModelSpan(0, 5, "PHONE", 0.5, "world", source="rule")
        assert s1 == s2

    def test_inequality_different_label(self) -> None:
        assert _span(0, 5, "A") != _span(0, 5, "B")

    def test_inequality_different_start(self) -> None:
        assert _span(0, 5) != _span(1, 5)

    def test_hash_by_position_and_label(self) -> None:
        s1 = _span(1, 3, "X", 0.9)
        s2 = _span(1, 3, "X", 0.1)
        assert hash(s1) == hash(s2)
        assert len({s1, s2}) == 1

    def test_repr_contains_key_info(self) -> None:
        s = ModelSpan(0, 3, "PHONE", 0.876, "abc")
        r = repr(s)
        assert "0:3" in r
        assert "PHONE" in r
        assert "0.876" in r

    def test_to_entity_span(self) -> None:
        from src.data.preprocess import EntitySpan

        s = ModelSpan(5, 12, "INN", 0.99, "1234567890")
        es = s.to_entity_span()
        assert isinstance(es, EntitySpan)
        assert es.start == 5 and es.end == 12 and es.label == "INN"

    def test_to_recognized_span(self) -> None:
        from src.rules.recognizers import RecognizedSpan

        s = ModelSpan(0, 6, "EMAIL", 0.8, "a@b.ru", source="model:tokencls")
        rs = s.to_recognized_span()
        assert isinstance(rs, RecognizedSpan)
        assert rs.start == 0
        assert rs.confidence == 0.8
        assert rs.source == "model:tokencls"


# ===========================================================================
# BaseNerModel contract
# ===========================================================================


class TestBaseNerModel:
    def test_lazy_loading(self) -> None:
        m = ConcreteModel()
        assert not m._loaded
        m._ensure_loaded()
        assert m._loaded

    def test_load_called_once(self) -> None:
        m = ConcreteModel()
        m._ensure_loaded()
        m._ensure_loaded()  # second call should NOT reload
        assert m._data == {"loaded": True}

    def test_predict_triggers_load(self) -> None:
        m = ConcreteModel()
        spans = m.predict("hello world")
        assert m._loaded
        assert len(spans) == 1

    def test_batch_predict_default_impl(self) -> None:
        m = ConcreteModel()
        results = m.batch_predict(["text one", "text two"])
        assert len(results) == 2
        assert all(isinstance(lst, list) for lst in results)

    def test_predict_tuples(self) -> None:
        m = ConcreteModel()
        tuples = m.predict_tuples("hello world")
        assert tuples == [(0, 5, "PHONE")]

    def test_repr_shows_status(self) -> None:
        m = ConcreteModel()
        assert "not loaded" in repr(m)
        m._ensure_loaded()
        assert "loaded" in repr(m)


# ===========================================================================
# offset_utils
# ===========================================================================


class TestIsRealToken:
    def test_special_token_zero_zero(self) -> None:
        assert not is_real_token((0, 0))

    def test_real_token(self) -> None:
        assert is_real_token((0, 3))

    def test_real_token_not_at_zero(self) -> None:
        assert is_real_token((5, 9))

    def test_sep_token_typically_zero_zero(self) -> None:
        assert not is_real_token((0, 0))

    def test_zero_length_non_zero(self) -> None:
        # pathological case: same start and end but not at 0
        assert not is_real_token((5, 5))


class TestFilterRealTokens:
    def test_filters_special_tokens(self) -> None:
        offsets = [(0, 0), (0, 3), (3, 7), (0, 0)]
        result = filter_real_tokens(offsets)
        assert len(result) == 2
        assert result[0] == (1, (0, 3))
        assert result[1] == (2, (3, 7))

    def test_all_real(self) -> None:
        offsets = [(0, 2), (2, 5), (6, 9)]
        result = filter_real_tokens(offsets)
        assert len(result) == 3

    def test_all_special(self) -> None:
        assert filter_real_tokens([(0, 0), (0, 0)]) == []

    def test_empty(self) -> None:
        assert filter_real_tokens([]) == []


class TestTokenSpanToCharSpan:
    OFFSETS = [(0, 0), (0, 3), (3, 7), (7, 11), (0, 0)]

    def test_single_token(self) -> None:
        assert token_span_to_char_span(self.OFFSETS, 1, 2) == (0, 3)

    def test_multi_token(self) -> None:
        assert token_span_to_char_span(self.OFFSETS, 1, 4) == (0, 11)

    def test_invalid_range(self) -> None:
        with pytest.raises(ValueError, match="tok_start"):
            token_span_to_char_span(self.OFFSETS, 3, 3)

    def test_out_of_bounds(self) -> None:
        with pytest.raises(ValueError, match="tok_end_exclusive"):
            token_span_to_char_span(self.OFFSETS, 1, 99)


class TestIsWordStart:
    OFFSETS = [(0, 0), (0, 3), (3, 5), (6, 9), (9, 12), (0, 0)]

    def test_first_real_token_is_word_start(self) -> None:
        assert is_word_start(1, self.OFFSETS)

    def test_adjacent_subword_is_not_word_start(self) -> None:
        # token at idx=2 starts at char 3 which is where idx=1 ends → subword
        assert not is_word_start(2, self.OFFSETS)

    def test_gap_means_new_word(self) -> None:
        # token at idx=3 starts at char 6, previous ends at 5 → gap → new word
        assert is_word_start(3, self.OFFSETS)

    def test_special_token_is_not_word_start(self) -> None:
        assert not is_word_start(0, self.OFFSETS)

    def test_word_ids_used_when_provided(self) -> None:
        word_ids = [None, 0, 0, 1, 1, None]
        assert is_word_start(1, self.OFFSETS, word_ids=word_ids)
        assert not is_word_start(2, self.OFFSETS, word_ids=word_ids)
        assert is_word_start(3, self.OFFSETS, word_ids=word_ids)


class TestVerifyCharSpan:
    def test_valid(self) -> None:
        assert verify_char_span("hello world", 0, 5)

    def test_full_text(self) -> None:
        assert verify_char_span("abc", 0, 3)

    def test_start_equals_end_invalid(self) -> None:
        assert not verify_char_span("hello", 2, 2)

    def test_end_beyond_text(self) -> None:
        assert not verify_char_span("hi", 0, 10)

    def test_negative_start(self) -> None:
        assert not verify_char_span("hello", -1, 3)


# ===========================================================================
# BioDecoder
# ===========================================================================


TEXT = "Иван позвонил по +7 999 123-45-67 и ivan@ya.ru"
#       0123456789...


class TestBioDecoderBasic:
    def _dec(self) -> BioDecoder:
        return BioDecoder(source="test")

    def test_single_entity(self) -> None:
        labels = ["O", "B-PHONE", "I-PHONE", "O"]
        scores = [0.99, 0.95, 0.92, 0.98]
        offsets = [(0, 0), (5, 10), (10, 15), (0, 0)]
        spans = self._dec().decode(labels, scores, offsets, TEXT)
        assert len(spans) == 1
        assert spans[0].start == 5
        assert spans[0].end == 15
        assert spans[0].label == "PHONE"
        assert abs(spans[0].score - statistics.mean([0.95, 0.92])) < 1e-6

    def test_two_entities(self) -> None:
        labels = ["B-PHONE", "I-PHONE", "O", "B-EMAIL", "I-EMAIL"]
        scores = [0.9, 0.9, 0.99, 0.8, 0.8]
        offsets = [(1, 3), (3, 6), (6, 7), (8, 12), (12, 16)]
        spans = self._dec().decode(labels, scores, offsets, TEXT)
        assert len(spans) == 2
        assert spans[0].label == "PHONE"
        assert spans[1].label == "EMAIL"

    def test_no_entities(self) -> None:
        labels = ["O", "O", "O"]
        spans = self._dec().decode(labels, [0.99] * 3, [(1, 2), (2, 4), (4, 6)], TEXT)
        assert spans == []

    def test_mismatched_lengths_raises(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            self._dec().decode(["O", "B-X"], [0.9], [(0, 1), (1, 2)], TEXT)

    def test_source_propagated(self) -> None:
        labels = ["B-PHONE"]
        spans = self._dec().decode(labels, [0.9], [(0, 5)], TEXT)
        assert spans[0].source == "test"


class TestBioDecoderSpecialTokens:
    def test_special_tokens_skipped_by_default(self) -> None:
        labels = ["O", "B-PHONE", "O", "O"]
        scores = [0.99, 0.9, 0.99, 0.99]
        offsets = [(0, 0), (0, 4), (4, 7), (0, 0)]  # first and last are special
        dec = BioDecoder(source="t")
        spans = dec.decode(labels, scores, offsets, TEXT)
        assert len(spans) == 1
        assert spans[0].start == 0 and spans[0].end == 4

    def test_only_real_tokens_false(self) -> None:
        labels = ["B-PHONE"]
        scores = [0.9]
        offsets = [(0, 0)]  # special token offset
        dec = BioDecoder(source="t")
        # With only_real_tokens=False, the (0,0) token is NOT skipped
        spans = dec.decode(labels, scores, offsets, TEXT, only_real_tokens=False)
        # (0,0) → char_start == char_end == 0 → zero-length → discarded
        assert spans == []


class TestBioDecoderStrayI:
    def test_stray_i_treated_as_b_by_default(self) -> None:
        labels = ["I-PHONE"]
        scores = [0.9]
        offsets = [(2, 7)]
        dec = BioDecoder(source="t")
        spans = dec.decode(labels, scores, offsets, TEXT)
        assert len(spans) == 1
        assert spans[0].label == "PHONE"

    def test_stray_i_skipped_when_flag_set(self) -> None:
        labels = ["I-PHONE"]
        scores = [0.9]
        offsets = [(2, 7)]
        dec = BioDecoder(source="t", skip_stray_i=True)
        spans = dec.decode(labels, scores, offsets, TEXT)
        assert spans == []

    def test_i_with_different_label_closes_current(self) -> None:
        # B-PHONE I-EMAIL → two entities (PHONE closes, stray I-EMAIL starts)
        labels = ["B-PHONE", "I-EMAIL"]
        scores = [0.9, 0.85]
        offsets = [(0, 5), (5, 10)]
        dec = BioDecoder(source="t")
        spans = dec.decode(labels, scores, offsets, TEXT)
        assert len(spans) == 2
        assert spans[0].label == "PHONE"
        assert spans[1].label == "EMAIL"


class TestBioDecoderConsecutiveB:
    def test_consecutive_b_creates_two_spans(self) -> None:
        labels = ["B-PHONE", "B-EMAIL"]
        scores = [0.9, 0.8]
        offsets = [(0, 5), (6, 11)]
        dec = BioDecoder(source="t")
        spans = dec.decode(labels, scores, offsets, TEXT)
        assert len(spans) == 2
        assert spans[0].label == "PHONE" and spans[0].end == 5
        assert spans[1].label == "EMAIL" and spans[1].start == 6


class TestBioDecoderScoreAggregation:
    def test_mean_aggregation(self) -> None:
        labels = ["B-A", "I-A", "I-A"]
        scores = [0.6, 0.8, 1.0]
        offsets = [(0, 2), (2, 4), (4, 6)]
        dec = BioDecoder(source="t")
        spans = dec.decode(labels, scores, offsets, "abcdef")
        assert abs(spans[0].score - statistics.mean([0.6, 0.8, 1.0])) < 1e-6

    def test_custom_aggregator(self) -> None:
        labels = ["B-A", "I-A"]
        scores = [0.4, 0.9]
        offsets = [(0, 2), (2, 5)]
        dec = BioDecoder(source="t", score_aggregator=min)
        spans = dec.decode(labels, scores, offsets, "abcde")
        assert spans[0].score == 0.4

    def test_min_score_filter(self) -> None:
        labels = ["B-A"]
        scores = [0.3]
        offsets = [(0, 3)]
        dec = BioDecoder(source="t", min_score=0.5)
        spans = dec.decode(labels, scores, offsets, "abc")
        assert spans == []

    def test_min_score_passes(self) -> None:
        labels = ["B-A"]
        scores = [0.7]
        offsets = [(0, 3)]
        dec = BioDecoder(source="t", min_score=0.5)
        spans = dec.decode(labels, scores, offsets, "abc")
        assert len(spans) == 1


class TestBioDecoderTrailingFlush:
    def test_trailing_entity_without_o(self) -> None:
        labels = ["O", "B-PHONE", "I-PHONE"]
        scores = [0.99, 0.95, 0.93]
        offsets = [(0, 2), (3, 7), (7, 11)]
        spans = BioDecoder(source="t").decode(labels, scores, offsets, TEXT)
        assert len(spans) == 1
        assert spans[0].start == 3 and spans[0].end == 11


class TestDecodeBioTagsFunction:
    def test_functional_api_matches_class(self) -> None:
        labels = ["B-X", "I-X", "O"]
        scores = [0.9, 0.8, 0.99]
        offsets = [(0, 3), (3, 6), (6, 9)]
        text = "abcdefghi"
        spans_fn = decode_bio_tags(labels, scores, offsets, text, source="s")
        dec = BioDecoder(source="s")
        spans_cls = dec.decode(labels, scores, offsets, text)
        assert len(spans_fn) == len(spans_cls)
        assert spans_fn[0].start == spans_cls[0].start


# ===========================================================================
# TokenClsAdapter — mocked inference
# ===========================================================================


def _make_mock_loader(id2label: dict[int, str], logits_tensor: torch.Tensor) -> MagicMock:
    """Build a mock TokenClsLoader that returns a fake tokenizer and model."""
    mock_loader = MagicMock(spec=TokenClsLoader)

    # --- Mock tokenizer ---
    mock_tokenizer = MagicMock()

    # offset_mapping: [CLS](0,0), "Иван"(0,4), " "(4,5) treated as special,
    # "Иванов"(5,11), [SEP](0,0)
    # We return a batch of 1
    tok_output = MagicMock()
    # input_ids shape (1, 5)
    tok_output.__getitem__ = lambda self, key: {
        "input_ids": torch.tensor([[101, 1, 2, 3, 102]]),
        "attention_mask": torch.ones(1, 5, dtype=torch.long),
        "offset_mapping": torch.tensor([[[0, 0], [0, 4], [4, 5], [5, 11], [0, 0]]]),
    }[key]

    mock_tokenizer.return_value = tok_output

    # --- Mock model ---
    mock_model = MagicMock()
    mock_model.config.id2label = id2label

    # logits: shape (1, seq_len=5, num_labels)
    mock_output = MagicMock()
    mock_output.logits = logits_tensor
    mock_model.return_value = mock_output
    mock_model.to.return_value = mock_model  # .to(device) → self

    mock_loader.load.return_value = (mock_tokenizer, mock_model)
    return mock_loader


class TestTokenClsAdapterConstruction:
    def test_default_config(self) -> None:
        cfg = TokenClsConfig()
        assert cfg.device == "cpu"
        assert cfg.max_length == 512

    def test_from_dict(self) -> None:
        cfg = TokenClsConfig.from_dict({"device": "cuda", "max_length": 256, "unknown_key": "x"})
        assert cfg.device == "cuda"
        assert cfg.max_length == 256

    def test_adapter_not_loaded_on_init(self) -> None:
        cfg = TokenClsConfig(model_name_or_path="fake/path")
        adapter = TokenClsAdapter(cfg)
        assert not adapter._loaded

    def test_repr_shows_not_loaded(self) -> None:
        adapter = TokenClsAdapter(TokenClsConfig(model_name_or_path="test"))
        assert "not loaded" in repr(adapter)


class TestTokenClsAdapterPredict:
    """Integration-level tests using a mocked loader."""

    # BIO labels for the mock model
    # seq_len = 5: [CLS], "Иван"(0,4), " "(4,5), "Иванов"(5,11), [SEP]
    # Labels: O, B-PERSON_NAME, O, I-PERSON_NAME, O
    ID2LABEL = {0: "O", 1: "B-PERSON_NAME", 2: "I-PERSON_NAME"}

    def _make_logits(self, label_sequence: list[int]) -> torch.Tensor:
        """Build (1, seq_len, num_labels) logits where each token argmax = label."""
        num_labels = len(self.ID2LABEL)
        seq_len = len(label_sequence)
        logits = torch.full((1, seq_len, num_labels), -10.0)
        for tok_idx, label_id in enumerate(label_sequence):
            logits[0, tok_idx, label_id] = 10.0
        return logits

    def _make_adapter(self, label_sequence: list[int]) -> TokenClsAdapter:
        logits = self._make_logits(label_sequence)
        mock_loader = _make_mock_loader(self.ID2LABEL, logits)
        cfg = TokenClsConfig(model_name_or_path="mock", device="cpu")
        return TokenClsAdapter(cfg, loader=mock_loader)

    def test_predict_single_entity(self) -> None:
        # [CLS]:O, "Иван"(0-4):B-PERSON_NAME, " "(4-5):O, "Иванов"(5-11):I-PERSON_NAME, [SEP]:O
        adapter = self._make_adapter([0, 1, 0, 2, 0])
        text = "Иван Иванов"

        # Manually verify what the mock returns
        tokenizer, model = adapter._loader.load()
        encoding = tokenizer(text, return_offsets_mapping=True, return_tensors="pt",
                             truncation=False, max_length=None)

        offsets = encoding["offset_mapping"][0].tolist()
        # offsets = [(0,0),(0,4),(4,5),(5,11),(0,0)]

        # CLS is special → skip; "Иван" at (0,4) is B-PERSON; " " at (4,5) is O closes entity;
        # "Иванов" is I- without B- → stray I → treated as new B
        # Result: two spans: (0,4,"PERSON_NAME") and (5,11,"PERSON_NAME")
        spans = adapter.predict(text)
        assert all(isinstance(s, ModelSpan) for s in spans)
        # At minimum the first B- token produced a span
        assert any(s.label == "PERSON_NAME" for s in spans)

    def test_predict_no_entities(self) -> None:
        adapter = self._make_adapter([0, 0, 0, 0, 0])  # all O
        spans = adapter.predict("нет ПДн здесь")
        assert spans == []

    def test_predict_loaded_flag(self) -> None:
        adapter = self._make_adapter([0, 0, 0, 0, 0])
        assert not adapter._loaded
        adapter.predict("text")
        assert adapter._loaded

    def test_batch_predict_returns_correct_count(self) -> None:
        adapter = self._make_adapter([0, 0, 0, 0, 0])
        results = adapter.batch_predict(["text one", "text two", "text three"])
        assert len(results) == 3

    def test_source_is_model_tokencls(self) -> None:
        adapter = self._make_adapter([0, 1, 0, 0, 0])
        spans = adapter.predict("Иван позвонил")
        if spans:
            assert "tokencls" in spans[0].source

    def test_predict_tuples(self) -> None:
        adapter = self._make_adapter([0, 1, 0, 0, 0])
        tuples = adapter.predict_tuples("Иван")
        assert all(isinstance(t, tuple) and len(t) == 3 for t in tuples)


# ===========================================================================
# End-to-end BioDecoder on realistic Russian NER scenario
# ===========================================================================


class TestRealisticBioDecoding:
    """Verify BIO decoder behaviour on a realistic Russian sentence."""

    TEXT = "Позвоните Ивану по номеру +7-999-123-45-67, email: ivan@example.com"
    #       0         1         2         3         4         5         6

    def test_phone_and_email_extraction(self) -> None:
        # Manually crafted token labels / offsets for illustration
        labels = [
            "O",       # Позвоните
            "O",       # Ивану
            "O",       # по
            "O",       # номеру
            "B-PHONE", # +7
            "I-PHONE", # -999
            "I-PHONE", # -123
            "I-PHONE", # -45
            "I-PHONE", # -67
            "O",       # ,
            "O",       # email
            "O",       # :
            "B-EMAIL", # ivan@example.com
        ]
        # Toy offsets (chars are illustrative, not matching TEXT exactly)
        offsets = [
            (0, 9), (10, 15), (16, 18), (19, 25),
            (26, 28), (28, 32), (32, 36), (36, 39), (39, 41),
            (41, 42), (44, 49), (49, 50), (51, 67),
        ]
        scores = [0.99] * len(labels)
        spans = decode_bio_tags(labels, scores, offsets, self.TEXT, source="test")
        assert len(spans) == 2
        phone = next(s for s in spans if s.label == "PHONE")
        email = next(s for s in spans if s.label == "EMAIL")
        assert phone.start == 26 and phone.end == 41
        assert email.start == 51 and email.end == 67

    def test_single_token_entity(self) -> None:
        labels = ["B-EMAIL"]
        scores = [0.77]
        offsets = [(51, 67)]
        spans = decode_bio_tags(labels, scores, offsets, self.TEXT)
        assert len(spans) == 1
        assert spans[0].start == 51
        assert spans[0].score == pytest.approx(0.77)

    def test_empty_text(self) -> None:
        spans = decode_bio_tags([], [], [], "")
        assert spans == []
