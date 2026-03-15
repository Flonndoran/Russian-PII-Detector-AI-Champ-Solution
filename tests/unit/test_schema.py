"""Unit tests for schema models."""

import pytest
from pydantic import ValidationError

from src.schema.entities import Entity, MaskingResult, PlaceholderEntry, RawSpan
from src.schema.categories import PiiCategory


class TestEntity:
    def test_valid_entity(self) -> None:
        e = Entity(
            start=0,
            end=10,
            category=PiiCategory.PHONE,
            text="+79991234567",
        )
        assert e.category == PiiCategory.PHONE
        assert e.length() == 10

    def test_invalid_end_raises(self) -> None:
        with pytest.raises(ValidationError):
            Entity(start=10, end=5, category=PiiCategory.EMAIL, text="x")

    def test_unknown_category_raises(self) -> None:
        with pytest.raises(ValidationError):
            Entity(start=0, end=1, category="UNICORN", text="x")  # type: ignore[arg-type]

    def test_to_tuple(self) -> None:
        e = Entity(start=3, end=7, category=PiiCategory.INN, text="1234")
        assert e.to_tuple() == (3, 7, "INN")

    def test_overlaps(self) -> None:
        a = Entity(start=0, end=10, category=PiiCategory.PHONE, text="x" * 10)
        b = Entity(start=5, end=15, category=PiiCategory.EMAIL, text="x" * 10)
        assert a.overlaps(b)

    def test_no_overlap(self) -> None:
        a = Entity(start=0, end=5, category=PiiCategory.PHONE, text="x" * 5)
        b = Entity(start=5, end=10, category=PiiCategory.EMAIL, text="x" * 5)
        assert not a.overlaps(b)


class TestMaskingResult:
    def test_demask(self) -> None:
        result = MaskingResult(
            original_text="Иван Иванов",
            masked_text="[PERSON_NAME_0]",
            registry=[
                PlaceholderEntry(
                    placeholder="[PERSON_NAME_0]",
                    original="Иван Иванов",
                    category=PiiCategory.PERSON_NAME,
                    start=0,
                    end=11,
                )
            ],
        )
        assert result.demask("[PERSON_NAME_0] написал письмо") == "Иван Иванов написал письмо"

    def test_placeholder_map(self) -> None:
        result = MaskingResult(
            original_text="",
            masked_text="",
            registry=[
                PlaceholderEntry(
                    placeholder="[PHONE_0]",
                    original="+79991234567",
                    category=PiiCategory.PHONE,
                    start=0,
                    end=12,
                )
            ],
        )
        assert result.placeholder_map == {"[PHONE_0]": "+79991234567"}
