"""
Core data models for PII spans, predictions, and masking results.

Design notes
────────────
• Entity uses Pydantic v2 for rich validation and serialisation.
• RawSpan is a lightweight NamedTuple for the competition format:
      [(start, end, category), ...]
• MaskingResult bundles the masked text with a registry for de-masking.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from pydantic import BaseModel, Field, field_validator, model_validator

from src.schema.categories import ALL_CATEGORIES, PiiCategory


# ---------------------------------------------------------------------------
# Competition-compatible raw span
# ---------------------------------------------------------------------------


class RawSpan(NamedTuple):
    """Minimal span tuple matching the competition output format."""

    start: int
    end: int
    category: str

    def to_tuple(self) -> tuple[int, int, str]:
        return (self.start, self.end, self.category)


# Type alias for a list of raw span tuples (competition format)
SpanList = list[tuple[int, int, str]]


def spans_to_raw(spans: list[RawSpan]) -> SpanList:
    """Convert typed RawSpan list to bare tuple list."""
    return [s.to_tuple() for s in spans]


# ---------------------------------------------------------------------------
# Rich Entity model
# ---------------------------------------------------------------------------


class Entity(BaseModel):
    """A detected PII entity with character-level offsets and metadata."""

    start: int = Field(..., ge=0, description="Inclusive start character offset")
    end: int = Field(..., description="Exclusive end character offset")
    category: PiiCategory = Field(..., description="PII category label")
    text: str = Field(..., min_length=1, description="Surface form of the entity")
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Detection confidence in [0, 1]",
    )
    source: str = Field(
        default="unknown",
        description="Detector that produced this entity (e.g. 'rules', 'ner_model')",
    )

    @field_validator("category", mode="before")
    @classmethod
    def validate_category(cls, value: Any) -> PiiCategory:
        if isinstance(value, PiiCategory):
            return value
        try:
            return PiiCategory(str(value))
        except ValueError:
            valid = ", ".join(sorted(c.value for c in ALL_CATEGORIES))
            raise ValueError(
                f"Unknown category '{value}'. Valid categories: {valid}"
            ) from None

    @model_validator(mode="after")
    def validate_span(self) -> "Entity":
        if self.end <= self.start:
            raise ValueError(
                f"end ({self.end}) must be strictly greater than start ({self.start})"
            )
        return self

    def to_raw_span(self) -> RawSpan:
        return RawSpan(start=self.start, end=self.end, category=self.category.value)

    def to_tuple(self) -> tuple[int, int, str]:
        return (self.start, self.end, self.category.value)

    def overlaps(self, other: "Entity") -> bool:
        return self.start < other.end and other.start < self.end

    def contains(self, other: "Entity") -> bool:
        return self.start <= other.start and other.end <= self.end

    def length(self) -> int:
        return self.end - self.start

    model_config = {"frozen": False, "use_enum_values": False}


# ---------------------------------------------------------------------------
# Prediction bundle (one document)
# ---------------------------------------------------------------------------


class DocumentPrediction(BaseModel):
    """NER output for a single document."""

    doc_id: str = Field(default="", description="Document identifier")
    text: str = Field(..., description="Original input text")
    entities: list[Entity] = Field(default_factory=list)

    @property
    def spans(self) -> SpanList:
        return [e.to_tuple() for e in self.entities]

    def sorted_entities(self) -> list[Entity]:
        return sorted(self.entities, key=lambda e: (e.start, e.end))

    def to_competition_format(self) -> SpanList:
        """Return spans in [(start, end, category), ...] competition format."""
        return self.spans or []


# ---------------------------------------------------------------------------
# Masking / de-masking models
# ---------------------------------------------------------------------------


class PlaceholderEntry(BaseModel):
    """Maps a placeholder token back to the original surface form."""

    placeholder: str = Field(..., description="Token inserted in masked text, e.g. [PHONE_0]")
    original: str = Field(..., description="Original surface text")
    category: PiiCategory
    start: int = Field(..., description="Original character start offset")
    end: int = Field(..., description="Original character end offset")


class MaskingResult(BaseModel):
    """Output of the masking step: masked text + registry for de-masking."""

    original_text: str
    masked_text: str
    registry: list[PlaceholderEntry] = Field(default_factory=list)

    @property
    def placeholder_map(self) -> dict[str, str]:
        """Quick lookup: placeholder → original text."""
        return {entry.placeholder: entry.original for entry in self.registry}

    def demask(self, text: str) -> str:
        """Replace all placeholders in *text* with original surface forms."""
        result = text
        for placeholder, original in self.placeholder_map.items():
            result = result.replace(placeholder, original)
        return result
