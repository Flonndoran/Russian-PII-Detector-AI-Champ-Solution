"""Unit tests for Masker."""

import pytest
from src.pipeline.masker import Masker
from src.schema.categories import PiiCategory
from src.schema.entities import Entity


def _entity(start: int, end: int, category: PiiCategory, text: str) -> Entity:
    return Entity(start=start, end=end, category=category, text=text)


class TestMasker:
    def test_basic_masking(self) -> None:
        masker = Masker()
        text = "Звоните Ивану на +79991234567"
        entities = [
            _entity(19, 32, PiiCategory.PHONE, "+79991234567"),
        ]
        result = masker.mask(text, entities)
        assert "[PHONE_0]" in result.masked_text
        assert "+79991234567" not in result.masked_text

    def test_demask_roundtrip(self) -> None:
        masker = Masker()
        text = "Email: user@example.com"
        entities = [_entity(7, 23, PiiCategory.EMAIL, "user@example.com")]
        result = masker.mask(text, entities)
        restored = result.demask(result.masked_text)
        assert restored == text

    def test_multiple_entities(self) -> None:
        masker = Masker()
        text = "Иван Иванов, +79001234567, ivan@ya.ru"
        entities = [
            _entity(0, 11, PiiCategory.PERSON_NAME, "Иван Иванов"),
            _entity(13, 25, PiiCategory.PHONE, "+79001234567"),
            _entity(27, 36, PiiCategory.EMAIL, "ivan@ya.ru"),
        ]
        result = masker.mask(text, entities)
        assert result.masked_text.count("[") == 3

    def test_deterministic_same_surface(self) -> None:
        masker = Masker(deterministic=True)
        text = "Иван пришёл. Иван ушёл."
        entities = [
            _entity(0, 4, PiiCategory.PERSON_NAME, "Иван"),
            _entity(13, 17, PiiCategory.PERSON_NAME, "Иван"),
        ]
        result = masker.mask(text, entities)
        # Both occurrences should use the same placeholder
        assert result.masked_text.count("[PERSON_NAME_0]") == 2

    def test_no_entities_returns_original(self) -> None:
        masker = Masker()
        text = "Обычный текст без ПДн"
        result = masker.mask(text, [])
        assert result.masked_text == text
        assert result.registry == []
