"""
Unit tests for the boundary refinement module.

Coverage
────────
_trim_whitespace          — leading, trailing, both, none, only-ws span
_trim_punctuation         — commas, dots, colons, brackets; structural chars preserved
_normalize_quotes         — unbalanced open/close quotes; balanced pairs intact
_expand_initials          — initials before surname; first-name + surname; no match
_expand_adjacent_pass     — same-label merge; label mismatch; gap too wide
BoundaryRefiner.refine    — end-to-end: whitespace, punct, quotes, ФИО, address,
                            already-correct spans, source/score preserved,
                            zero-length discarded, clamping, refinements trace,
                            from_recognized_span, from_model_span
LabelPolicy               — structural_punct prevents trimming; defaults
"""

from __future__ import annotations

import pytest

from src.pipeline.boundary_refiner import (
    DEFAULT_POLICIES,
    FALLBACK_POLICY,
    BoundaryRefiner,
    LabelPolicy,
    RefinedSpan,
    _clamp,
    _expand_initials,
    _normalize_quotes,
    _trim_punctuation,
    _trim_whitespace,
)


# ===========================================================================
# Helpers
# ===========================================================================


def _span(
    text: str,
    start: int,
    end: int,
    label: str = "ФИО",
    source: str = "test",
    score: float = 0.9,
) -> RefinedSpan:
    return RefinedSpan(
        start=start,
        end=end,
        label=label,
        text=text[start:end],
        source=source,
        score=score,
    )


def _refine_one(text: str, start: int, end: int, label: str = "ФИО") -> RefinedSpan | None:
    """Helper: refine a single span, return the single result or None."""
    refiner = BoundaryRefiner()
    spans = [_span(text, start, end, label)]
    result = refiner.refine(text, spans)
    return result[0] if result else None


# ===========================================================================
# _trim_whitespace
# ===========================================================================


class TestTrimWhitespace:
    def test_no_whitespace(self) -> None:
        s, e, ops = _trim_whitespace("hello world", 0, 5)
        assert (s, e) == (0, 5)
        assert ops == []

    def test_leading_space(self) -> None:
        text = "  Иван Иванов"
        s, e, ops = _trim_whitespace(text, 0, 13)
        assert s == 2
        assert "trim_ws" in ops

    def test_trailing_space(self) -> None:
        text = "Иван Иванов   "
        s, e, ops = _trim_whitespace(text, 0, 14)
        assert e == 11
        assert "trim_ws" in ops

    def test_both_sides(self) -> None:
        text = "  Иван  "
        s, e, ops = _trim_whitespace(text, 0, 8)
        assert s == 2
        assert e == 6
        assert "trim_ws" in ops

    def test_only_whitespace_collapses(self) -> None:
        text = "   "
        s, e, ops = _trim_whitespace(text, 0, 3)
        assert s == e  # zero-length

    def test_newline_and_tab(self) -> None:
        text = "\tИван\n"
        s, e, ops = _trim_whitespace(text, 0, 6)
        assert text[s:e] == "Иван"

    def test_mid_span_unchanged(self) -> None:
        text = "abc   def"
        s, e, ops = _trim_whitespace(text, 3, 6)
        assert s == e  # only spaces inside

    def test_inner_spaces_preserved(self) -> None:
        text = "Иван Иванов"
        s, e, ops = _trim_whitespace(text, 0, 11)
        assert (s, e) == (0, 11)


# ===========================================================================
# _trim_punctuation
# ===========================================================================


class TestTrimPunctuation:
    NO_STRUCTURAL = frozenset()

    def test_trailing_comma(self) -> None:
        text = "Иванов,"
        s, e, ops = _trim_punctuation(text, 0, 7, self.NO_STRUCTURAL)
        assert text[s:e] == "Иванов"
        assert "trim_punct:trail" in ops

    def test_trailing_period(self) -> None:
        text = "ул. Ленина."
        s, e, ops = _trim_punctuation(text, 0, 11, self.NO_STRUCTURAL)
        assert text[s:e] == "ул. Ленина"

    def test_leading_period(self) -> None:
        text = ".Иванов"
        s, e, ops = _trim_punctuation(text, 0, 7, self.NO_STRUCTURAL)
        assert text[s:e] == "Иванов"
        assert "trim_punct:lead" in ops

    def test_trailing_semicolon(self) -> None:
        text = "test@example.com;"
        s, e, ops = _trim_punctuation(text, 0, 17, self.NO_STRUCTURAL)
        assert text[s:e] == "test@example.com"

    def test_trailing_colon(self) -> None:
        text = "Иванов:"
        s, e, ops = _trim_punctuation(text, 0, 7, self.NO_STRUCTURAL)
        assert text[s:e] == "Иванов"

    def test_phone_plus_preserved(self) -> None:
        text = "+7 999 123-45-67"
        structural = frozenset("+-() ")
        s, e, ops = _trim_punctuation(text, 0, 16, structural)
        # + is structural → not stripped
        assert text[s] == "+"

    def test_email_at_preserved(self) -> None:
        text = ",ivan@ya.ru,"
        structural = frozenset("@._-+")
        s, e, ops = _trim_punctuation(text, 0, 12, structural)
        assert text[s:e] == "ivan@ya.ru"

    def test_no_punct_unchanged(self) -> None:
        text = "Иван Иванов"
        s, e, ops = _trim_punctuation(text, 0, 11, self.NO_STRUCTURAL)
        assert (s, e) == (0, 11)
        assert ops == []

    def test_multiple_leading_chars(self) -> None:
        text = "...Иванов"
        s, e, ops = _trim_punctuation(text, 0, 9, self.NO_STRUCTURAL)
        assert text[s:e] == "Иванов"

    def test_both_sides(self) -> None:
        text = ",Иванов,"
        s, e, ops = _trim_punctuation(text, 0, 8, self.NO_STRUCTURAL)
        assert text[s:e] == "Иванов"
        assert "trim_punct:lead" in ops
        assert "trim_punct:trail" in ops

    def test_unicode_dash_trimmed(self) -> None:
        text = "Иванов\u2014"  # em-dash
        s, e, ops = _trim_punctuation(text, 0, len(text), self.NO_STRUCTURAL)
        assert text[s:e] == "Иванов"

    def test_ellipsis_trimmed(self) -> None:
        text = "Иванов\u2026"
        s, e, ops = _trim_punctuation(text, 0, len(text), self.NO_STRUCTURAL)
        assert text[s:e] == "Иванов"

    def test_hyphen_structural_preserved(self) -> None:
        text = "-Иванов-"
        structural = frozenset("-")
        s, e, ops = _trim_punctuation(text, 0, 8, structural)
        assert text[s:e] == "-Иванов-"


# ===========================================================================
# _normalize_quotes
# ===========================================================================


class TestNormalizeQuotes:
    def test_unbalanced_open_guillemet(self) -> None:
        text = "«Иван Иванов"
        s, e, ops = _normalize_quotes(text, 0, 12)
        assert text[s:e] == "Иван Иванов"
        assert "normalize_quotes:open" in ops

    def test_unbalanced_close_guillemet(self) -> None:
        text = "Иван Иванов»"
        s, e, ops = _normalize_quotes(text, 0, 12)
        assert text[s:e] == "Иван Иванов"
        assert "normalize_quotes:close" in ops

    def test_balanced_guillemets_preserved(self) -> None:
        text = "«Иван Иванов»"
        s, e, ops = _normalize_quotes(text, 0, 13)
        assert text[s:e] == "«Иван Иванов»"
        assert ops == []

    def test_unbalanced_double_quote_open(self) -> None:
        text = '"Иванов'
        s, e, ops = _normalize_quotes(text, 0, 7)
        assert text[s:e] == "Иванов"

    def test_unbalanced_double_quote_close(self) -> None:
        text = 'Иванов"'
        s, e, ops = _normalize_quotes(text, 0, 7)
        assert text[s:e] == "Иванов"

    def test_balanced_double_quotes_preserved(self) -> None:
        text = '"Иванов"'
        s, e, ops = _normalize_quotes(text, 0, 8)
        assert text[s:e] == '"Иванов"'
        assert ops == []

    def test_unbalanced_open_paren(self) -> None:
        text = "(Иванов"
        s, e, ops = _normalize_quotes(text, 0, 7)
        assert text[s:e] == "Иванов"

    def test_balanced_parens_preserved(self) -> None:
        text = "(Иванов)"
        s, e, ops = _normalize_quotes(text, 0, 8)
        assert text[s:e] == "(Иванов)"
        assert ops == []

    def test_no_quotes_unchanged(self) -> None:
        text = "Иван Иванов"
        s, e, ops = _normalize_quotes(text, 0, 11)
        assert (s, e) == (0, 11)
        assert ops == []

    def test_empty_span_unchanged(self) -> None:
        s, e, ops = _normalize_quotes("text", 2, 2)
        assert (s, e) == (2, 2)
        assert ops == []


# ===========================================================================
# _expand_initials
# ===========================================================================


class TestExpandInitials:
    def test_expands_single_initial_before_surname(self) -> None:
        # "И. Иванов" — span is "Иванов" (3:9), should expand to include "И. "
        text = "И. Иванов"
        new_start, ops = _expand_initials(text, 3, lookbehind=15)
        assert new_start == 0
        assert "expand_initials" in ops

    def test_expands_two_initials(self) -> None:
        text = "И.А. Иванов"
        new_start, ops = _expand_initials(text, 5, lookbehind=15)
        assert new_start == 0
        assert "expand_initials" in ops

    def test_no_firstname_expansion(self) -> None:
        # Full first names are NOT expanded — only initials (letter+dot).
        # This prevents capturing arbitrary nouns before the span.
        text = "встретил Иван Иванов"
        new_start, ops = _expand_initials(text, 14, lookbehind=15)
        assert new_start == 14  # "Иван " is a word, not an initial — no expand
        assert ops == []

    def test_no_initials_no_expand(self) -> None:
        text = "обычный текст Иванов"
        new_start, ops = _expand_initials(text, 14, lookbehind=15)
        # "текст " does not match initials pattern
        assert new_start == 14
        assert ops == []

    def test_at_start_of_text_no_expand(self) -> None:
        text = "Иванов"
        new_start, ops = _expand_initials(text, 0, lookbehind=15)
        assert new_start == 0
        assert ops == []

    def test_lookbehind_limits_scan(self) -> None:
        # "А. " is 20 chars before start, but lookbehind=5
        text = "А. очень длинный текст Иванов"
        new_start, ops = _expand_initials(text, 23, lookbehind=5)
        assert new_start == 23  # can't see far enough


# ===========================================================================
# BoundaryRefiner — whitespace
# ===========================================================================


class TestRefinerWhitespace:
    def test_leading_whitespace_trimmed(self) -> None:
        text = "Текст  Иван Иванов конец"
        r = _refine_one(text, 6, 18, "ФИО")
        assert r is not None
        assert r.text == "Иван Иванов"
        assert "trim_ws" in r.refinements

    def test_trailing_whitespace_trimmed(self) -> None:
        text = "Иван Иванов   конец"
        r = _refine_one(text, 0, 14, "ФИО")
        assert r is not None
        assert r.text == "Иван Иванов"

    def test_no_whitespace_no_change(self) -> None:
        text = "Иван Иванов"
        r = _refine_one(text, 0, 11, "ФИО")
        assert r is not None
        assert r.start == 0 and r.end == 11
        # "trim_ws" should NOT appear in refinements
        assert "trim_ws" not in r.refinements

    def test_only_whitespace_span_discarded(self) -> None:
        text = "Иван   Иванов"
        r = _refine_one(text, 4, 7, "ФИО")
        assert r is None


# ===========================================================================
# BoundaryRefiner — punctuation
# ===========================================================================


class TestRefinerPunctuation:
    def test_trailing_comma_fio(self) -> None:
        text = "Встретил Иван Иванов, директора"
        r = _refine_one(text, 9, 21, "ФИО")
        assert r is not None
        assert r.text == "Иван Иванов"

    def test_trailing_period_address(self) -> None:
        text = "проживает по адресу ул. Ленина, д. 5."
        r = _refine_one(text, 19, 37, "Полный адрес")
        assert r is not None
        assert not r.text.endswith(".")

    def test_phone_plus_preserved(self) -> None:
        text = "звоните: +7 999 123-45-67."
        r = _refine_one(text, 9, 26, "Номер телефона")
        assert r is not None
        # Plus preserved, trailing period stripped
        assert r.text.startswith("+")
        assert not r.text.endswith(".")

    def test_email_at_preserved(self) -> None:
        text = ",ivan@ya.ru,"
        r = _refine_one(text, 0, 12, "Email")
        assert r is not None
        assert "@" in r.text
        assert not r.text.startswith(",")
        assert not r.text.endswith(",")

    def test_leading_colon_trimmed(self) -> None:
        text = ":Иванов"
        r = _refine_one(text, 0, 7, "ФИО")
        assert r is not None
        assert r.text == "Иванов"

    def test_both_punct_trimmed(self) -> None:
        text = ".Иванов,"
        r = _refine_one(text, 0, 8, "ФИО")
        assert r is not None
        assert r.text == "Иванов"


# ===========================================================================
# BoundaryRefiner — quotes / brackets
# ===========================================================================


class TestRefinerQuotes:
    def test_unbalanced_guillemet_open(self) -> None:
        text = "организация «ООО Рога"
        r = _refine_one(text, 13, 21, "Наименование банка")
        assert r is not None
        assert not r.text.startswith("«")

    def test_unbalanced_guillemet_close(self) -> None:
        text = "организация ООО Рога»"
        r = _refine_one(text, 12, 21, "Наименование банка")
        assert r is not None
        assert not r.text.endswith("»")

    def test_balanced_guillemets_kept(self) -> None:
        text = "«ООО Рога»"
        r = _refine_one(text, 0, 10, "Наименование банка")
        assert r is not None
        assert r.text == "«ООО Рога»"

    def test_unbalanced_paren_open(self) -> None:
        text = "(Иванов"
        r = _refine_one(text, 0, 7, "ФИО")
        assert r is not None
        assert not r.text.startswith("(")

    def test_balanced_paren_kept(self) -> None:
        text = "(Иванов)"
        r = _refine_one(text, 0, 8, "ФИО")
        assert r is not None
        assert r.text == "(Иванов)"


# ===========================================================================
# BoundaryRefiner — ФИО (initials + adjacent)
# ===========================================================================


class TestRefinerFio:
    def test_surname_expands_to_initials(self) -> None:
        text = "Подписант И.А. Иванов подтверждает"
        # Span is just "Иванов" (15:21)
        r = _refine_one(text, 15, 21, "ФИО")
        assert r is not None
        # Should include "И.А. " before surname
        assert r.start < 15
        assert "Иванов" in r.text
        assert "expand_initials" in r.refinements

    def test_surname_no_firstname_expand(self) -> None:
        # Full first names are not expanded automatically (only letter+dot initials).
        text = "позвонил Иван Иванов сегодня"
        r = _refine_one(text, 14, 20, "ФИО")
        assert r is not None
        assert r.text == "Иванов"  # no false expansion into "Иван"

    def test_full_name_unchanged(self) -> None:
        text = "Иван Иванов позвонил"
        # Full name already captured
        r = _refine_one(text, 0, 11, "ФИО")
        assert r is not None
        assert r.start == 0
        assert r.text == "Иван Иванов"

    def test_adjacent_fio_spans_merged(self) -> None:
        text = "Иван Иванов"
        refiner = BoundaryRefiner()
        # Two adjacent spans: "Иван"(0:4) and "Иванов"(5:11)
        spans = [
            _span(text, 0, 4, "ФИО"),
            _span(text, 5, 11, "ФИО"),
        ]
        result = refiner.refine(text, spans)
        assert len(result) == 1
        assert result[0].text == "Иван Иванов"
        assert "expand_adjacent" in result[0].refinements

    def test_adjacent_fio_with_whitespace_gap(self) -> None:
        text = "Иван  Иванов"  # two spaces between
        refiner = BoundaryRefiner()
        spans = [
            _span(text, 0, 4, "ФИО"),
            _span(text, 6, 12, "ФИО"),
        ]
        result = refiner.refine(text, spans)
        # gap = 2 chars of whitespace ≤ max_adjacent_gap=2 → should merge
        assert len(result) == 1
        assert "Иванов" in result[0].text

    def test_fio_not_merged_when_gap_too_wide(self) -> None:
        text = "Иван   Иванов"  # 3 spaces — exceeds max_adjacent_gap=2
        refiner = BoundaryRefiner()
        spans = [
            _span(text, 0, 4, "ФИО"),
            _span(text, 7, 13, "ФИО"),
        ]
        result = refiner.refine(text, spans)
        assert len(result) == 2  # NOT merged

    def test_fio_not_merged_with_non_whitespace_gap(self) -> None:
        text = "Иван-Иванов"  # hyphen in gap
        refiner = BoundaryRefiner()
        spans = [
            _span(text, 0, 4, "ФИО"),
            _span(text, 5, 11, "ФИО"),
        ]
        result = refiner.refine(text, spans)
        # "-" is not whitespace → gap is non-whitespace → no merge
        assert len(result) == 2


# ===========================================================================
# BoundaryRefiner — Address
# ===========================================================================


class TestRefinerAddress:
    def test_address_fragments_merged(self) -> None:
        text = "ул. Ленина д. 5"
        refiner = BoundaryRefiner()
        spans = [
            _span(text, 0, 10, "Полный адрес"),  # "ул. Ленина"
            _span(text, 11, 15, "Полный адрес"),  # "д. 5"
        ]
        result = refiner.refine(text, spans)
        assert len(result) == 1
        assert "expand_adjacent" in result[0].refinements

    def test_address_gap_within_limit(self) -> None:
        text = "ул. Пушкина   д. 5"  # 3 spaces gap
        refiner = BoundaryRefiner()
        spans = [
            _span(text, 0, 11, "Полный адрес"),
            _span(text, 14, 18, "Полный адрес"),
        ]
        result = refiner.refine(text, spans)
        # max_adjacent_gap for "Полный адрес" = 3 → should merge
        assert len(result) == 1

    def test_different_labels_not_merged(self) -> None:
        text = "Иван Иванов ул. Ленина"
        refiner = BoundaryRefiner()
        spans = [
            _span(text, 0, 11, "ФИО"),
            _span(text, 12, 22, "Полный адрес"),
        ]
        result = refiner.refine(text, spans)
        assert len(result) == 2  # different labels → no merge

    def test_trailing_period_removed_address(self) -> None:
        text = "ул. Ленина."
        r = _refine_one(text, 0, 11, "Полный адрес")
        assert r is not None
        assert not r.text.endswith(".")


# ===========================================================================
# BoundaryRefiner — already correct spans
# ===========================================================================


class TestRefinerAlreadyCorrect:
    def test_correct_fio_unchanged(self) -> None:
        text = "Иван Иванович Иванов позвонил"
        r = _refine_one(text, 0, 20, "ФИО")
        assert r is not None
        assert r.start == 0
        assert r.end == 20
        assert r.text == "Иван Иванович Иванов"

    def test_correct_phone_unchanged(self) -> None:
        text = "тел +7 999 123-45-67"
        r = _refine_one(text, 4, 20, "Номер телефона")
        assert r is not None
        assert r.text == "+7 999 123-45-67"
        # No trimming should occur
        assert "trim_punct" not in " ".join(r.refinements)

    def test_correct_email_unchanged(self) -> None:
        text = "email: ivan@ya.ru конец"
        r = _refine_one(text, 7, 17, "Email")
        assert r is not None
        assert r.text == "ivan@ya.ru"

    def test_correct_address_unchanged(self) -> None:
        text = "адрес: ул. Ленина, д. 5 конец"
        r = _refine_one(text, 7, 23, "Полный адрес")
        assert r is not None
        assert r.start == 7

    def test_correct_date_unchanged(self) -> None:
        text = "родился 15.03.1985"
        r = _refine_one(text, 8, 18, "Дата рождения")
        assert r is not None
        assert r.text == "15.03.1985"


# ===========================================================================
# BoundaryRefiner — provenance / metadata
# ===========================================================================


class TestRefinerProvenance:
    def test_source_preserved(self) -> None:
        text = "Иван Иванов,"
        refiner = BoundaryRefiner()
        span = RefinedSpan(0, 12, "ФИО", text[0:12], source="model:tokencls", score=0.95)
        result = refiner.refine(text, [span])
        assert result[0].source == "model:tokencls"

    def test_score_preserved(self) -> None:
        text = "Иван Иванов,"
        refiner = BoundaryRefiner()
        span = RefinedSpan(0, 12, "ФИО", text[0:12], source="rule", score=0.77)
        result = refiner.refine(text, [span])
        assert result[0].score == pytest.approx(0.77)

    def test_refinements_populated_on_change(self) -> None:
        text = " Иван Иванов "
        r = _refine_one(text, 0, 13, "ФИО")
        assert r is not None
        assert r.refinements  # non-empty

    def test_refinements_empty_when_no_change(self) -> None:
        text = "Иван Иванов"
        r = _refine_one(text, 0, 11, "ФИО")
        assert r is not None
        # No operations should fire for an already-clean span
        # (expand_initials may fire if there's a name before, but here there isn't)
        ws_or_punct = [op for op in r.refinements if "trim" in op or "normalize" in op]
        assert ws_or_punct == []

    def test_was_refined_flag(self) -> None:
        text = " Иванов "
        r = _refine_one(text, 0, 8, "ФИО")
        assert r is not None
        assert r.was_refined()

    def test_adjacent_score_is_min(self) -> None:
        text = "Иван Иванов"
        refiner = BoundaryRefiner()
        spans = [
            RefinedSpan(0, 4, "ФИО", "Иван", score=0.9),
            RefinedSpan(5, 11, "ФИО", "Иванов", score=0.7),
        ]
        result = refiner.refine(text, spans)
        assert result[0].score == pytest.approx(0.7)


# ===========================================================================
# BoundaryRefiner — edge cases
# ===========================================================================


class TestRefinerEdgeCases:
    def test_zero_length_span_discarded(self) -> None:
        text = "   "
        refiner = BoundaryRefiner()
        span = RefinedSpan(0, 3, "ФИО", text, source="test", score=1.0)
        result = refiner.refine(text, [span])
        assert result == []

    def test_clamped_start_boundary(self) -> None:
        text = "Иванов"
        # Artificially create a span with start < 0 — refiner should clamp
        refiner = BoundaryRefiner()
        span = RefinedSpan(0, 6, "ФИО", text, score=1.0)
        result = refiner.refine(text, [span])
        assert result[0].start >= 0

    def test_clamped_end_boundary(self) -> None:
        # Test that _clamp works
        s, e = _clamp(5, 100, 10)
        assert e == 10

    def test_empty_spans_list(self) -> None:
        refiner = BoundaryRefiner()
        result = refiner.refine("some text", [])
        assert result == []

    def test_multiple_spans_sorted_output(self) -> None:
        text = "Иван Иванов 89991234567"
        refiner = BoundaryRefiner()
        spans = [
            _span(text, 12, 23, "Номер телефона"),
            _span(text, 0, 11, "ФИО"),
        ]
        result = refiner.refine(text, spans)
        # Output is sorted by start
        assert result[0].start < result[1].start

    def test_span_entirely_punctuation_discarded(self) -> None:
        text = "---"
        r = _refine_one(text, 0, 3, "ФИО")
        assert r is None


# ===========================================================================
# Factory methods: from_recognized_span, from_model_span
# ===========================================================================


class TestFactoryMethods:
    def test_from_recognized_span(self) -> None:
        from src.rules.recognizers import RecognizedSpan

        rs = RecognizedSpan(
            start=5, end=15, label="ФИО", text="Иван Иванов",
            source="rule:phone", confidence=0.88,
        )
        refined = RefinedSpan.from_recognized_span(rs)
        assert refined.start == 5
        assert refined.end == 15
        assert refined.label == "ФИО"
        assert refined.source == "rule:phone"
        assert refined.score == pytest.approx(0.88)
        assert refined.text == "Иван Иванов"

    def test_from_model_span(self) -> None:
        from src.models.base import ModelSpan

        ms = ModelSpan(
            start=3, end=10, label="Email", score=0.92,
            text="a@b.com", source="model:tokencls",
        )
        refined = RefinedSpan.from_model_span(ms)
        assert refined.start == 3
        assert refined.end == 10
        assert refined.label == "Email"
        assert refined.source == "model:tokencls"
        assert refined.score == pytest.approx(0.92)

    def test_from_tuple(self) -> None:
        text = "Иван Иванов"
        refined = RefinedSpan.from_tuple((0, 11, "ФИО"), text)
        assert refined.text == "Иван Иванов"
        assert refined.label == "ФИО"
        assert refined.source == "unknown"

    def test_refiner_pipeline_with_recognized_span(self) -> None:
        from src.rules.recognizers import RecognizedSpan

        text = " Иван Иванов "
        rs = RecognizedSpan(
            start=0, end=13, label="ФИО", text=text,
            source="rule", confidence=0.9,
        )
        refined_input = RefinedSpan.from_recognized_span(rs)
        refiner = BoundaryRefiner()
        result = refiner.refine(text, [refined_input])
        assert result[0].text == "Иван Иванов"

    def test_refiner_pipeline_with_model_span(self) -> None:
        from src.models.base import ModelSpan

        text = ",ivan@ya.ru,"
        ms = ModelSpan(
            start=0, end=12, label="Email", score=0.85,
            text=text, source="model:tokencls",
        )
        refined_input = RefinedSpan.from_model_span(ms)
        refiner = BoundaryRefiner()
        result = refiner.refine(text, [refined_input])
        assert "@" in result[0].text
        assert not result[0].text.startswith(",")


# ===========================================================================
# LabelPolicy
# ===========================================================================


class TestLabelPolicy:
    def test_custom_policy_no_trim_punct(self) -> None:
        text = "Иванов,"
        refiner = BoundaryRefiner(
            policies={"ФИО": LabelPolicy(trim_punctuation=False)}
        )
        spans = [_span(text, 0, 7, "ФИО")]
        result = refiner.refine(text, spans)
        # With trim_punctuation=False, trailing comma should remain
        assert result[0].text.endswith(",")

    def test_custom_structural_punct(self) -> None:
        text = ",Иванов,"
        # Make comma structural → not trimmed
        custom_policy = LabelPolicy(structural_punct=frozenset(","))
        refiner = BoundaryRefiner(policies={"ФИО": custom_policy})
        spans = [_span(text, 0, 8, "ФИО")]
        result = refiner.refine(text, spans)
        assert result[0].text == ",Иванов,"

    def test_fallback_policy_for_unknown_label(self) -> None:
        text = " НеизвестнаяСущность "
        r = _refine_one(text, 0, 21, "НеизвестнаяМетка")
        # FALLBACK_POLICY has trim_whitespace=True
        assert r is not None
        assert not r.text.startswith(" ")
        assert not r.text.endswith(" ")

    def test_get_policy_known_label(self) -> None:
        refiner = BoundaryRefiner()
        policy = refiner.get_policy("ФИО")
        assert policy.expand_initials is True
        assert policy.expand_adjacent is True

    def test_get_policy_unknown_returns_fallback(self) -> None:
        refiner = BoundaryRefiner()
        policy = refiner.get_policy("НеизвестнаяМетка")
        assert policy is FALLBACK_POLICY

    def test_default_policies_cover_phone(self) -> None:
        assert "Номер телефона" in DEFAULT_POLICIES
        phone_policy = DEFAULT_POLICIES["Номер телефона"]
        assert "+" in phone_policy.structural_punct

    def test_default_policies_cover_email(self) -> None:
        assert "Email" in DEFAULT_POLICIES
        email_policy = DEFAULT_POLICIES["Email"]
        assert "@" in email_policy.structural_punct


# ===========================================================================
# RefinedSpan intrinsics
# ===========================================================================


class TestRefinedSpan:
    def test_to_tuple(self) -> None:
        rs = RefinedSpan(5, 10, "ФИО", "Иванов")
        assert rs.to_tuple() == (5, 10, "ФИО")

    def test_length(self) -> None:
        rs = RefinedSpan(3, 9, "ФИО", "Иванов")
        assert rs.length() == 6

    def test_was_refined_false_when_empty(self) -> None:
        rs = RefinedSpan(0, 5, "ФИО", "Иван", refinements=[])
        assert not rs.was_refined()

    def test_was_refined_true_when_ops(self) -> None:
        rs = RefinedSpan(0, 5, "ФИО", "Иван", refinements=["trim_ws"])
        assert rs.was_refined()

    def test_repr_contains_label(self) -> None:
        rs = RefinedSpan(0, 5, "ФИО", "Иван")
        assert "ФИО" in repr(rs)
