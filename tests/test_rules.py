"""
Unit tests for the rule-based PII recognition layer.

Covers:
- src/rules/regex_patterns.py — PatternSpec, validators, REGISTRY
- src/rules/recognizers.py   — RecognizedSpan, named recognizers, RulesPipeline
- src/rules/postprocess.py   — trim_whitespace, trim_punctuation,
                               deduplicate, resolve_overlaps, merge_adjacent

Test naming convention: test_<module>_<scenario>
"""

from __future__ import annotations

import pytest

from src.rules.postprocess import (
    deduplicate,
    merge_adjacent,
    postprocess,
    resolve_overlaps,
    trim_punctuation,
    trim_whitespace,
)
from src.rules.recognizers import (
    ApiKeyRecognizer,
    CardRecognizer,
    DateRecognizer,
    DocumentRecognizer,
    EmailRecognizer,
    OtpRecognizer,
    PassportRecognizer,
    PatternRecognizer,
    PhoneRecognizer,
    RecognizedSpan,
    RulesPipeline,
)
from src.rules.regex_patterns import (
    LABEL_API,
    LABEL_BANK_ACCOUNT,
    LABEL_CARD,
    LABEL_CVV,
    LABEL_DATE_BIRTH,
    LABEL_DATE_CARD,
    LABEL_DRIVER_LICENSE,
    LABEL_EMAIL,
    LABEL_INN,
    LABEL_OTP,
    LABEL_PASSPORT,
    LABEL_PHONE,
    LABEL_PIN,
    LABEL_SNILS,
    REGISTRY,
    PatternSpec,
    _inn_validator,
    _luhn_check,
    _snils_checksum,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _span(
    start: int,
    end: int,
    label: str,
    text: str,
    *,
    source: str = "rule",
    confidence: float = 1.0,
) -> RecognizedSpan:
    return RecognizedSpan(
        start=start,
        end=end,
        label=label,
        text=text,
        source=source,
        confidence=confidence,
    )


def _assert_span(span: RecognizedSpan, text: str, start: int, end: int, label: str) -> None:
    """Assert span fields AND that text[start:end] matches span.text."""
    assert span.start == start, f"start: {span.start} != {start}"
    assert span.end == end, f"end: {span.end} != {end}"
    assert span.label == label, f"label: {span.label!r} != {label!r}"
    assert span.text == text[start:end], (
        f"text mismatch: {span.text!r} != {text[start:end]!r}"
    )


# ============================================================================
# regex_patterns — validators
# ============================================================================


class TestValidators:
    def test_luhn_valid_visa(self) -> None:
        assert _luhn_check("4111 1111 1111 1111") is True

    def test_luhn_valid_mastercard(self) -> None:
        assert _luhn_check("5500 0000 0000 0004") is True

    def test_luhn_invalid(self) -> None:
        assert _luhn_check("1234 5678 9012 3456") is False

    def test_luhn_empty(self) -> None:
        assert _luhn_check("") is False

    def test_snils_valid(self) -> None:
        # Canonical СНИЛС with correct checksum
        assert _snils_checksum("112-233-445 95") is True

    def test_snils_wrong_checksum(self) -> None:
        assert _snils_checksum("112-233-445 00") is False

    def test_snils_wrong_length(self) -> None:
        assert _snils_checksum("112-233-44") is False

    def test_inn10_valid(self) -> None:
        # Sberbank INN
        assert _inn_validator("7707083893") is True

    def test_inn10_invalid(self) -> None:
        assert _inn_validator("7707083890") is False

    def test_inn12_valid(self) -> None:
        assert _inn_validator("500100732259") is True

    def test_inn_wrong_length(self) -> None:
        assert _inn_validator("12345") is False


# ============================================================================
# PatternSpec
# ============================================================================


class TestPatternSpec:
    def test_registry_is_non_empty(self) -> None:
        assert len(REGISTRY) > 0

    def test_all_specs_have_label(self) -> None:
        for spec in REGISTRY:
            assert spec.label, "PatternSpec.label must not be empty"

    def test_all_specs_have_compiled_pattern(self) -> None:
        import re
        for spec in REGISTRY:
            assert isinstance(spec.pattern, re.Pattern)

    def test_confidence_in_range(self) -> None:
        for spec in REGISTRY:
            assert 0.0 <= spec.confidence <= 1.0, (
                f"{spec.label}: confidence {spec.confidence} out of range"
            )

    def test_registry_covers_required_labels(self) -> None:
        labels = {s.label for s in REGISTRY}
        required = {LABEL_EMAIL, LABEL_PHONE, LABEL_DATE_BIRTH, LABEL_PASSPORT, LABEL_CARD, LABEL_SNILS}
        assert required <= labels, f"Missing labels: {required - labels}"


# ============================================================================
# RecognizedSpan
# ============================================================================


class TestRecognizedSpan:
    def test_length(self) -> None:
        s = _span(3, 10, "X", "hello world")
        assert s.length() == 7

    def test_to_tuple(self) -> None:
        s = _span(0, 5, LABEL_EMAIL, "hello@example.com")
        assert s.to_tuple() == (0, 5, LABEL_EMAIL)

    def test_equality_by_offsets_and_label(self) -> None:
        a = _span(0, 5, LABEL_PHONE, "+79001234567", confidence=0.9)
        b = _span(0, 5, LABEL_PHONE, "+79001234567", confidence=0.5)
        assert a == b  # confidence is NOT part of equality

    def test_not_equal_different_label(self) -> None:
        a = _span(0, 5, LABEL_PHONE, "hello")
        b = _span(0, 5, LABEL_EMAIL, "hello")
        assert a != b

    def test_hashable(self) -> None:
        s = _span(0, 5, LABEL_PHONE, "hello")
        assert hash(s) == hash(_span(0, 5, LABEL_PHONE, "world"))

    def test_repr(self) -> None:
        s = _span(0, 5, LABEL_EMAIL, "a@b.c")
        assert LABEL_EMAIL in repr(s)
        assert "0:5" in repr(s)

    def test_to_entity_span(self) -> None:
        from src.data.preprocess import EntitySpan
        s = _span(2, 7, LABEL_PHONE, "hello")
        es = s.to_entity_span()
        assert isinstance(es, EntitySpan)
        assert es.start == 2
        assert es.end == 7
        assert es.label == LABEL_PHONE


# ============================================================================
# Named recognizers — offset correctness
# ============================================================================


class TestEmailRecognizer:
    def setup_method(self) -> None:
        self.rec = EmailRecognizer()

    def test_detects_simple_email(self) -> None:
        text = "Пишите нам: user@example.com — ждём."
        spans = self.rec.recognize(text)
        assert len(spans) == 1
        _assert_span(spans[0], text, text.index("user"), text.index("user") + len("user@example.com"), LABEL_EMAIL)

    def test_offsets_are_correct(self) -> None:
        text = "contact: hello.world+tag@sub.domain.org today"
        spans = self.rec.recognize(text)
        assert len(spans) == 1
        s = spans[0]
        assert text[s.start:s.end] == s.text

    def test_no_false_positive_plain_text(self) -> None:
        assert self.rec.recognize("Привет, как дела?") == []

    def test_source_is_rule(self) -> None:
        spans = self.rec.recognize("a@b.co")
        assert spans[0].source == "rule:email"

    def test_confidence_positive(self) -> None:
        spans = self.rec.recognize("x@y.com")
        assert spans[0].confidence > 0.0

    def test_multiple_emails(self) -> None:
        text = "Отправь на a@b.com и c@d.org"
        spans = self.rec.recognize(text)
        assert len(spans) == 2
        labels = {s.label for s in spans}
        assert labels == {LABEL_EMAIL}


class TestPhoneRecognizer:
    def setup_method(self) -> None:
        self.rec = PhoneRecognizer()

    def test_detects_russian_phone(self) -> None:
        text = "Звоните: +7 (999) 123-45-67"
        spans = self.rec.recognize(text)
        assert len(spans) >= 1
        assert any(s.label == LABEL_PHONE for s in spans)

    def test_offset_correctness(self) -> None:
        text = "Тел.: +7 999 000-11-22 доб. 3"
        spans = self.rec.recognize(text)
        for s in spans:
            assert text[s.start:s.end] == s.text

    def test_8_prefix(self) -> None:
        text = "8 800 555-35-35"
        spans = self.rec.recognize(text)
        assert len(spans) == 1

    def test_no_phone_in_plain_text(self) -> None:
        assert self.rec.recognize("Это обычный текст") == []


class TestDateRecognizer:
    def setup_method(self) -> None:
        self.rec = DateRecognizer()

    def test_detects_dd_mm_yyyy(self) -> None:
        text = "Дата рождения: 15.03.1990"
        spans = self.rec.recognize(text)
        assert len(spans) == 1
        _assert_span(spans[0], text, text.index("15"), text.index("15") + len("15.03.1990"), LABEL_DATE_BIRTH)

    def test_detects_iso_date(self) -> None:
        text = "Создан: 2024-07-21 в системе"
        spans = self.rec.recognize(text)
        assert len(spans) >= 1
        assert any(s.label == LABEL_DATE_BIRTH for s in spans)

    def test_detects_verbal_russian_date(self) -> None:
        text = "15 января 1990 года"
        spans = self.rec.recognize(text)
        assert len(spans) == 1
        assert spans[0].label == LABEL_DATE_BIRTH
        assert text[spans[0].start:spans[0].end].startswith("15")

    def test_offset_correctness(self) -> None:
        text = "Выдан 01.06.2005, действителен"
        spans = self.rec.recognize(text)
        for s in spans:
            assert text[s.start:s.end] == s.text


class TestPassportRecognizer:
    def setup_method(self) -> None:
        self.rec = PassportRecognizer()

    def test_detects_series_number(self) -> None:
        text = "Паспорт: 4510 123456"
        spans = self.rec.recognize(text)
        assert len(spans) >= 1
        assert any(s.label == LABEL_PASSPORT for s in spans)

    def test_offset_correctness(self) -> None:
        text = "серия 45 10 номер 123456"
        spans = self.rec.recognize(text)
        for s in spans:
            assert text[s.start:s.end] == s.text

    def test_source(self) -> None:
        spans = self.rec.recognize("паспорт 4510 123456")
        assert all(s.source == "rule:passport" for s in spans)


class TestDocumentRecognizer:
    def setup_method(self) -> None:
        self.rec = DocumentRecognizer()

    def test_detects_snils(self) -> None:
        text = "СНИЛС: 112-233-445 95"
        spans = self.rec.recognize(text)
        assert any(s.label == LABEL_SNILS for s in spans)

    def test_detects_inn(self) -> None:
        text = "ИНН 7707083893 организации"
        spans = self.rec.recognize(text)
        assert any(s.label == LABEL_INN for s in spans)

    def test_offset_correctness(self) -> None:
        text = "ИНН: 7707083893 и СНИЛС: 112-233-445 95"
        spans = self.rec.recognize(text)
        for s in spans:
            assert text[s.start:s.end] == s.text


class TestCardRecognizer:
    def setup_method(self) -> None:
        self.rec = CardRecognizer()

    def test_detects_valid_card(self) -> None:
        text = "Карта: 4111 1111 1111 1111 действительна до 12/25"
        spans = self.rec.recognize(text)
        assert any(s.label == LABEL_CARD for s in spans)

    def test_rejects_invalid_luhn(self) -> None:
        text = "1234 5678 9012 3456"
        spans = self.rec.recognize(text)
        credit_cards = [s for s in spans if s.label == LABEL_CARD]
        assert credit_cards == []

    def test_offset_correctness(self) -> None:
        text = "Оплата: 4111 1111 1111 1111 прошла"
        spans = self.rec.recognize(text)
        for s in spans:
            assert text[s.start:s.end] == s.text


class TestApiKeyRecognizer:
    def setup_method(self) -> None:
        self.rec = ApiKeyRecognizer()

    def test_detects_telegram_bot_token(self) -> None:
        text = "Токен бота: 1234567890:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef123 — не делитесь!"
        spans = self.rec.recognize(text)
        assert len(spans) >= 1
        assert any(s.label == LABEL_API for s in spans)

    def test_detects_bearer_token(self) -> None:
        text = "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload.signature"
        spans = self.rec.recognize(text)
        assert any(s.label == LABEL_API for s in spans)

    def test_offset_correctness(self) -> None:
        text = "api_key=ABCDEF1234567890ABCDEF1234567890 используется в запросе"
        spans = self.rec.recognize(text)
        for s in spans:
            assert text[s.start:s.end] == s.text

    def test_source_is_rule_api(self) -> None:
        text = "token=abcdef1234567890abcdef1234567890 secret"
        spans = self.rec.recognize(text)
        if spans:
            assert all(s.source == "rule:api" for s in spans)


class TestOtpRecognizer:
    def setup_method(self) -> None:
        self.rec = OtpRecognizer()

    def test_detects_otp_code(self) -> None:
        text = "Код подтверждения: 482910 — не сообщайте его никому."
        spans = self.rec.recognize(text)
        assert len(spans) >= 1
        assert any(s.label == LABEL_OTP for s in spans)

    def test_detects_sms_code(self) -> None:
        text = "Ваш смс-код: 1234 для входа в систему."
        spans = self.rec.recognize(text)
        assert any(s.label == LABEL_OTP for s in spans)

    def test_offset_correctness(self) -> None:
        text = "Код верификации: 7788 действителен 5 минут"
        spans = self.rec.recognize(text)
        for s in spans:
            assert text[s.start:s.end] == s.text


# ============================================================================
# postprocess — trim_whitespace
# ============================================================================


class TestTrimWhitespace:
    def test_trims_leading_space(self) -> None:
        text = "hello  world  "
        span = _span(5, 12, "X", text[5:12])    # "  world"
        result = trim_whitespace(span, text)
        assert result is not None
        assert result.start == 7
        assert result.text == "world"

    def test_trims_trailing_space(self) -> None:
        text = "hello world   "
        span = _span(6, 14, "X", text[6:14])    # "world   "
        result = trim_whitespace(span, text)
        assert result is not None
        assert result.end == 11
        assert result.text == "world"

    def test_trims_both_sides(self) -> None:
        text = "---  hello  ---"
        span = _span(3, 12, "X", text[3:12])    # "  hello  "
        result = trim_whitespace(span, text)
        assert result is not None
        assert result.text == "hello"
        assert text[result.start:result.end] == "hello"

    def test_no_trim_needed(self) -> None:
        text = "hello"
        span = _span(0, 5, "X", "hello")
        result = trim_whitespace(span, text)
        assert result is span  # same object returned

    def test_all_whitespace_returns_none(self) -> None:
        text = "   "
        span = _span(0, 3, "X", "   ")
        assert trim_whitespace(span, text) is None

    def test_tab_trimmed(self) -> None:
        text = "\thello\t"
        span = _span(0, 7, "X", text)
        result = trim_whitespace(span, text)
        assert result is not None
        assert result.text == "hello"

    def test_updated_text_matches_slice(self) -> None:
        text = "prefix  value  suffix"
        span = _span(6, 15, "X", text[6:15])
        result = trim_whitespace(span, text)
        assert result is not None
        assert result.text == text[result.start:result.end]


# ============================================================================
# postprocess — trim_punctuation
# ============================================================================


class TestTrimPunctuation:
    def test_trims_trailing_comma(self) -> None:
        text = "Позвоните: +79001234567,"
        span = _span(11, 24, LABEL_PHONE, text[11:24])   # "+79001234567,"
        result = trim_punctuation(span, text)
        assert result is not None
        assert result.text == "+79001234567"
        assert text[result.start:result.end] == "+79001234567"

    def test_trims_leading_quote(self) -> None:
        text = '«hello@mail.ru»'
        span = _span(0, 15, LABEL_EMAIL, text)
        result = trim_punctuation(span, text)
        assert result is not None
        assert result.text == "hello@mail.ru"

    def test_trims_both_edges(self) -> None:
        text = ".user@example.com."
        span = _span(0, 18, LABEL_EMAIL, text)
        result = trim_punctuation(span, text)
        assert result is not None
        assert result.text == "user@example.com"

    def test_no_trim_needed(self) -> None:
        text = "user@example.com"
        span = _span(0, 16, LABEL_EMAIL, text)
        result = trim_punctuation(span, text)
        assert result is span

    def test_all_punct_returns_none(self) -> None:
        text = ".,!?"
        span = _span(0, 4, "X", text)
        assert trim_punctuation(span, text) is None

    def test_updated_text_matches_slice(self) -> None:
        text = "(+79001234567)"
        span = _span(0, 14, LABEL_PHONE, text)
        result = trim_punctuation(span, text)
        assert result is not None
        assert result.text == text[result.start:result.end]


# ============================================================================
# postprocess — deduplicate
# ============================================================================


class TestDeduplicate:
    def test_removes_exact_duplicate(self) -> None:
        spans = [
            _span(0, 5, LABEL_PHONE, "hello"),
            _span(0, 5, LABEL_PHONE, "hello"),
        ]
        result = deduplicate(spans)
        assert len(result) == 1

    def test_keeps_highest_confidence(self) -> None:
        spans = [
            _span(0, 5, LABEL_PHONE, "hello", confidence=0.7),
            _span(0, 5, LABEL_PHONE, "hello", confidence=0.9),
        ]
        result = deduplicate(spans)
        assert len(result) == 1
        assert result[0].confidence == pytest.approx(0.9)

    def test_different_label_not_deduplicated(self) -> None:
        spans = [
            _span(0, 5, LABEL_PHONE, "hello"),
            _span(0, 5, LABEL_EMAIL, "hello"),
        ]
        result = deduplicate(spans)
        assert len(result) == 2

    def test_different_offsets_not_deduplicated(self) -> None:
        spans = [
            _span(0, 5, LABEL_PHONE, "hello"),
            _span(1, 5, LABEL_PHONE, "ello"),
        ]
        result = deduplicate(spans)
        assert len(result) == 2

    def test_empty_input(self) -> None:
        assert deduplicate([]) == []

    def test_result_sorted_by_start(self) -> None:
        spans = [
            _span(10, 15, "X", "world"),
            _span(0, 5, "Y", "hello"),
        ]
        result = deduplicate(spans)
        assert result[0].start == 0
        assert result[1].start == 10

    def test_three_duplicates_one_kept(self) -> None:
        spans = [
            _span(0, 3, "X", "abc", confidence=0.5),
            _span(0, 3, "X", "abc", confidence=0.8),
            _span(0, 3, "X", "abc", confidence=0.6),
        ]
        result = deduplicate(spans)
        assert len(result) == 1
        assert result[0].confidence == pytest.approx(0.8)


# ============================================================================
# postprocess — resolve_overlaps
# ============================================================================


class TestResolveOverlaps:
    def test_non_overlapping_both_kept(self) -> None:
        spans = [
            _span(0, 5, "A", "hello"),
            _span(6, 11, "B", "world"),
        ]
        result = resolve_overlaps(spans)
        assert len(result) == 2

    def test_overlapping_higher_confidence_wins(self) -> None:
        spans = [
            _span(0, 10, "A", "hello     ", confidence=0.9),
            _span(5, 15, "B", "     world", confidence=0.5),
        ]
        result = resolve_overlaps(spans)
        assert len(result) == 1
        assert result[0].label == "A"

    def test_overlapping_longer_wins_equal_confidence(self) -> None:
        spans = [
            _span(0, 5, "A", "hello", confidence=1.0),
            _span(0, 10, "B", "hello worl", confidence=1.0),
        ]
        result = resolve_overlaps(spans)
        assert len(result) == 1
        assert result[0].label == "B"

    def test_empty_input(self) -> None:
        assert resolve_overlaps([]) == []

    def test_result_sorted(self) -> None:
        spans = [
            _span(10, 20, "X", "0123456789"),
            _span(0, 5, "Y", "hello"),
        ]
        result = resolve_overlaps(spans)
        assert result[0].start < result[1].start


# ============================================================================
# postprocess — merge_adjacent
# ============================================================================


class TestMergeAdjacent:
    def test_merges_immediately_adjacent(self) -> None:
        text = "helloworld"
        spans = [
            _span(0, 5, "X", "hello"),
            _span(5, 10, "X", "world"),
        ]
        result = merge_adjacent(spans, text, max_gap=0)
        assert len(result) == 1
        assert result[0].text == "helloworld"
        assert result[0].start == 0
        assert result[0].end == 10

    def test_merges_with_gap(self) -> None:
        text = "hello world"
        spans = [
            _span(0, 5, "X", "hello"),
            _span(6, 11, "X", "world"),
        ]
        result = merge_adjacent(spans, text, max_gap=1)
        assert len(result) == 1
        assert result[0].text == "hello world"

    def test_no_merge_gap_too_large(self) -> None:
        text = "hello   world"
        spans = [
            _span(0, 5, "X", "hello"),
            _span(8, 13, "X", "world"),
        ]
        result = merge_adjacent(spans, text, max_gap=1)
        assert len(result) == 2

    def test_no_merge_different_labels(self) -> None:
        text = "helloworld"
        spans = [
            _span(0, 5, "A", "hello"),
            _span(5, 10, "B", "world"),
        ]
        result = merge_adjacent(spans, text, max_gap=0, same_label_only=True)
        assert len(result) == 2

    def test_merge_different_labels_when_flag_off(self) -> None:
        text = "helloworld"
        spans = [
            _span(0, 5, "A", "hello"),
            _span(5, 10, "B", "world"),
        ]
        result = merge_adjacent(spans, text, max_gap=0, same_label_only=False)
        assert len(result) == 1

    def test_confidence_is_min_of_pair(self) -> None:
        text = "helloworld"
        spans = [
            _span(0, 5, "X", "hello", confidence=0.9),
            _span(5, 10, "X", "world", confidence=0.7),
        ]
        result = merge_adjacent(spans, text, max_gap=0)
        assert result[0].confidence == pytest.approx(0.7)

    def test_merged_text_matches_slice(self) -> None:
        text = "foo bar baz"
        spans = [
            _span(0, 3, "X", "foo"),
            _span(4, 7, "X", "bar"),
        ]
        result = merge_adjacent(spans, text, max_gap=1)
        assert len(result) == 1
        assert result[0].text == text[result[0].start:result[0].end]

    def test_empty_input(self) -> None:
        assert merge_adjacent([], "hello", max_gap=0) == []

    def test_non_whitespace_gap_not_merged(self) -> None:
        text = "hello,world"
        spans = [
            _span(0, 5, "X", "hello"),
            _span(6, 11, "X", "world"),
        ]
        result = merge_adjacent(spans, text, max_gap=1)
        # ',' is not in default gap_chars (whitespace only)
        assert len(result) == 2


# ============================================================================
# postprocess (end-to-end)
# ============================================================================


class TestPostprocess:
    def test_full_chain_email_with_trailing_comma(self) -> None:
        text = "Пишите: user@example.com, для связи"
        raw = [_span(8, 25, LABEL_EMAIL, text[8:25])]  # "user@example.com,"
        result = postprocess(raw, text, trim_whitespace=True, trim_punctuation=True)
        assert len(result) == 1
        assert result[0].text == "user@example.com"
        assert text[result[0].start:result[0].end] == "user@example.com"

    def test_dedup_after_trim(self) -> None:
        text = "a@b.com"
        spans = [
            _span(0, 7, LABEL_EMAIL, "a@b.com"),
            _span(0, 7, LABEL_EMAIL, "a@b.com"),
        ]
        result = postprocess(spans, text)
        assert len(result) == 1

    def test_overlap_resolution(self) -> None:
        text = "user@example.com"
        spans = [
            _span(0, 16, LABEL_EMAIL, text, confidence=0.9),
            _span(0, 10, LABEL_EMAIL, text[:10], confidence=0.5),
        ]
        result = postprocess(spans, text)
        assert len(result) == 1
        assert result[0].end == 16

    def test_merge_adjacent_opt_in(self) -> None:
        text = "helloworld"
        spans = [
            _span(0, 5, "X", "hello"),
            _span(5, 10, "X", "world"),
        ]
        result = postprocess(
            spans, text,
            trim_whitespace=False,
            trim_punctuation=False,
            merge_adjacent_cfg={"max_gap": 0},
        )
        assert len(result) == 1

    def test_empty_spans_returns_empty(self) -> None:
        assert postprocess([], "hello") == []


# ============================================================================
# RulesPipeline (integration)
# ============================================================================


class TestRulesPipeline:
    def setup_method(self) -> None:
        self.pipeline = RulesPipeline()

    def test_detects_email_and_phone(self) -> None:
        text = "Звоните +7 999 123-45-67 или пишите ivan@example.com"
        spans = self.pipeline.run(text)
        labels = {s.label for s in spans}
        assert LABEL_EMAIL in labels
        assert LABEL_PHONE in labels

    def test_all_spans_have_source_rule(self) -> None:
        spans = self.pipeline.run("user@mail.ru, +79001234567")
        for s in spans:
            assert s.source.startswith("rule")

    def test_no_overlapping_spans(self) -> None:
        text = "test@example.com это почта и 15.03.1990 это дата"
        spans = self.pipeline.run(text)
        for i, a in enumerate(spans):
            for b in spans[i + 1:]:
                overlap = a.start < b.end and b.start < a.end
                assert not overlap, f"Overlapping spans: {a} and {b}"

    def test_offsets_reference_original_text(self) -> None:
        text = "IP: 10.0.0.1 и email: ops@company.ru"
        spans = self.pipeline.run(text)
        for s in spans:
            assert text[s.start:s.end] == s.text

    def test_empty_text(self) -> None:
        assert self.pipeline.run("") == []

    def test_no_pii_text(self) -> None:
        spans = self.pipeline.run("В лесу родилась ёлочка, в лесу она росла.")
        assert spans == []

    def test_add_recognizer(self) -> None:
        pipeline = RulesPipeline(recognizers=[])
        pipeline.add_recognizer(EmailRecognizer())
        spans = pipeline.run("contact@company.com")
        assert len(spans) == 1
        assert spans[0].label == LABEL_EMAIL

    def test_run_all_batch(self) -> None:
        texts = ["a@b.com", "c@d.com"]
        results = self.pipeline.run_all(texts)
        assert len(results) == 2
        for res in results:
            assert len(res) >= 1

    def test_repr(self) -> None:
        assert "RulesPipeline" in repr(self.pipeline)

    def test_credit_card_detected(self) -> None:
        text = "Карта 4111 1111 1111 1111 выдана банком"
        spans = self.pipeline.run(text)
        cards = [s for s in spans if s.label == LABEL_CARD]
        assert len(cards) == 1
        assert text[cards[0].start:cards[0].end] == "4111 1111 1111 1111"

    def test_snils_detected(self) -> None:
        text = "СНИЛС застрахованного: 112-233-445 95"
        spans = self.pipeline.run(text)
        snils = [s for s in spans if s.label == LABEL_SNILS]
        assert len(snils) == 1
        assert text[snils[0].start:snils[0].end] == snils[0].text

    def test_api_key_detected(self) -> None:
        text = "Токен: 1234567890:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef123 — секретно!"
        spans = self.pipeline.run(text)
        api_spans = [s for s in spans if s.label == LABEL_API]
        assert len(api_spans) >= 1
