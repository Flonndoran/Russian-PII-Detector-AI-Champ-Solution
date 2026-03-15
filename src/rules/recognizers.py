"""
Rule-based recognizers: regex patterns → ``RecognizedSpan`` with char offsets.

Architecture
────────────
``BaseRecognizer``
    Abstract base; implements ``recognize(text) -> list[RecognizedSpan]``.

``PatternRecognizer``
    Generic recognizer driven by one or more ``PatternSpec`` objects.
    Override ``_post_filter(span, text)`` for domain-specific logic.

Named recognizers (thin ``PatternRecognizer`` subclasses)
    ``EmailRecognizer``, ``PhoneRecognizer``, ``DateRecognizer``,
    ``PassportRecognizer``, ``DocumentRecognizer``, ``CardRecognizer``,
    ``UrlRecognizer``, ``IpRecognizer``

``RulesPipeline``
    Orchestrates all (or a selected subset of) recognizers and applies
    postprocessing.  Acts as the single entry-point for rule-based detection.

``RecognizedSpan``
    Internal rich span type with ``source``, ``confidence``, and ``text``.
    Provides ``to_entity()`` and ``to_entity_span()`` converters.

Usage
─────
    from src.rules.recognizers import RulesPipeline

    pipeline = RulesPipeline()
    spans = pipeline.run("Позвоните Ивану: +7 999 123-45-67, ivan@ya.ru")

    for s in spans:
        print(s.start, s.end, s.label, repr(s.text), s.confidence)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

from loguru import logger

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
    LABEL_ORG,
    LABEL_OTP,
    LABEL_PASSPORT,
    LABEL_PIN,
    LABEL_PHONE,
    LABEL_SNILS,
    REGISTRY,
    PatternSpec,
)
from src.utils.text import normalize_text

# ---------------------------------------------------------------------------
# RecognizedSpan
# ---------------------------------------------------------------------------


@dataclass
class RecognizedSpan:
    """A rule-detected PII span with full provenance.

    Attributes
    ----------
    start:
        Inclusive start character offset in the **original** (or normalised) text.
    end:
        Exclusive end character offset.
    label:
        Category label string (value of ``PiiCategory`` or free-text).
    text:
        Surface form: ``original_text[start:end]`` after any trimming.
    source:
        Name of the recognizer that produced this span (default ``"rule"``).
    confidence:
        Detection confidence in ``[0, 1]``.
    """

    start: int
    end: int
    label: str
    text: str
    source: str = "rule"
    confidence: float = 1.0

    def length(self) -> int:
        return self.end - self.start

    def to_tuple(self) -> tuple[int, int, str]:
        """Competition-compatible ``(start, end, label)`` tuple."""
        return (self.start, self.end, self.label)

    def to_entity_span(self) -> object:
        """Convert to ``EntitySpan`` (src.data.preprocess).

        Imported lazily to avoid circular dependencies.
        """
        from src.data.preprocess import EntitySpan  # noqa: PLC0415

        return EntitySpan(start=self.start, end=self.end, label=self.label)

    def to_entity(self) -> object:
        """Convert to rich ``Entity`` (src.schema.entities).

        Requires ``label`` to be a valid ``PiiCategory`` value.
        Imported lazily to avoid circular dependencies.
        """
        from src.schema.categories import PiiCategory  # noqa: PLC0415
        from src.schema.entities import Entity  # noqa: PLC0415

        return Entity(
            start=self.start,
            end=self.end,
            category=PiiCategory(self.label),
            text=self.text,
            source=self.source,
            confidence=self.confidence,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RecognizedSpan):
            return NotImplemented
        return (self.start, self.end, self.label) == (other.start, other.end, other.label)

    def __hash__(self) -> int:
        return hash((self.start, self.end, self.label))

    def __repr__(self) -> str:
        return (
            f"RecognizedSpan({self.start}:{self.end} {self.label!r}"
            f" text={self.text!r} conf={self.confidence:.2f})"
        )


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------


class BaseRecognizer(ABC):
    """Abstract base for all rule-based recognizers."""

    #: Unique name used in ``RecognizedSpan.source``.
    name: str = "rule"

    @abstractmethod
    def recognize(self, text: str) -> list[RecognizedSpan]:
        """Detect PII spans in *text* and return them sorted by ``start``."""
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"


# ---------------------------------------------------------------------------
# Generic pattern-driven recognizer
# ---------------------------------------------------------------------------


class PatternRecognizer(BaseRecognizer):
    """Recognizer driven by one or more ``PatternSpec`` instances.

    Parameters
    ----------
    specs:
        Patterns to apply.  If ``None``, uses all patterns in ``REGISTRY``.
    name:
        Source name attached to every produced span.
    enabled_labels:
        When given, only patterns whose ``label`` is in this set are active.
    """

    name = "rule"

    def __init__(
        self,
        specs: list[PatternSpec] | None = None,
        *,
        name: str = "rule",
        enabled_labels: set[str] | None = None,
    ) -> None:
        self.name = name
        self._specs = specs if specs is not None else REGISTRY
        self._enabled = enabled_labels

    def recognize(self, text: str) -> list[RecognizedSpan]:
        spans: list[RecognizedSpan] = []

        for spec in self._specs:
            if self._enabled is not None and spec.label not in self._enabled:
                continue

            for match in spec.pattern.finditer(text):
                surface = match.group()

                if spec.validator is not None:
                    try:
                        if not spec.validator(surface):
                            continue
                    except Exception as exc:
                        logger.debug(
                            "Validator {} raised for {!r}: {}", spec.label, surface, exc
                        )
                        continue

                if not self._post_filter(match.start(), match.end(), surface, spec):
                    continue

                spans.append(
                    RecognizedSpan(
                        start=match.start(),
                        end=match.end(),
                        label=spec.label,
                        text=surface,
                        source=self.name,
                        confidence=spec.confidence,
                    )
                )

        return sorted(spans, key=lambda s: (s.start, s.end))

    def _post_filter(
        self,
        start: int,
        end: int,
        surface: str,
        spec: PatternSpec,
    ) -> bool:
        """Override to add recognizer-specific rejection logic.

        Return ``False`` to drop the match.
        """
        return True


# ---------------------------------------------------------------------------
# Named single-category recognizers
# ---------------------------------------------------------------------------


class EmailRecognizer(PatternRecognizer):
    """Detects email addresses."""

    name = "rule:email"

    def __init__(self) -> None:
        super().__init__(
            specs=[s for s in REGISTRY if s.label == LABEL_EMAIL],
            name=self.name,
        )


class PhoneRecognizer(PatternRecognizer):
    """Detects Russian and international phone numbers."""

    name = "rule:phone"

    def __init__(self) -> None:
        super().__init__(
            specs=[s for s in REGISTRY if s.label == LABEL_PHONE],
            name=self.name,
        )


class DateRecognizer(PatternRecognizer):
    """Detects numeric and verbal Russian dates (birth, registration, etc.)."""

    name = "rule:date"

    _DATE_LABELS = {LABEL_DATE_BIRTH, LABEL_DATE_CARD}

    def __init__(self) -> None:
        super().__init__(
            specs=[s for s in REGISTRY if s.label in self._DATE_LABELS],
            name=self.name,
        )


class PassportRecognizer(PatternRecognizer):
    """Detects Russian passport series + number."""

    name = "rule:passport"

    def __init__(self) -> None:
        super().__init__(
            specs=[s for s in REGISTRY if s.label == LABEL_PASSPORT],
            name=self.name,
        )


class DocumentRecognizer(PatternRecognizer):
    """Detects structured document numbers: СНИЛС, ИНН, ОГРН, водительское удостоверение."""

    name = "rule:document"

    _DOC_LABELS = {LABEL_SNILS, LABEL_INN, LABEL_ORG, LABEL_DRIVER_LICENSE}

    def __init__(self) -> None:
        super().__init__(
            specs=[s for s in REGISTRY if s.label in self._DOC_LABELS],
            name=self.name,
        )


class CardRecognizer(PatternRecognizer):
    """Detects payment card numbers (Luhn-validated), bank accounts, IBAN, CVV, PIN."""

    name = "rule:card"

    _CARD_LABELS = {LABEL_CARD, LABEL_BANK_ACCOUNT, LABEL_CVV, LABEL_PIN}

    def __init__(self) -> None:
        super().__init__(
            specs=[s for s in REGISTRY if s.label in self._CARD_LABELS],
            name=self.name,
        )


class ApiKeyRecognizer(PatternRecognizer):
    """Detects API keys, tokens, bearer credentials, and crypto wallet addresses."""

    name = "rule:api"

    def __init__(self) -> None:
        super().__init__(
            specs=[s for s in REGISTRY if s.label == LABEL_API],
            name=self.name,
        )


class OtpRecognizer(PatternRecognizer):
    """Detects one-time / confirmation codes."""

    name = "rule:otp"

    def __init__(self) -> None:
        super().__init__(
            specs=[s for s in REGISTRY if s.label == LABEL_OTP],
            name=self.name,
        )


# ---------------------------------------------------------------------------
# Default recognizer set
# ---------------------------------------------------------------------------

DEFAULT_RECOGNIZERS: list[type[BaseRecognizer]] = [
    EmailRecognizer,
    PhoneRecognizer,
    DateRecognizer,
    PassportRecognizer,
    DocumentRecognizer,
    CardRecognizer,
    ApiKeyRecognizer,
    OtpRecognizer,
]


# ---------------------------------------------------------------------------
# RulesPipeline
# ---------------------------------------------------------------------------


class RulesPipeline:
    """Orchestrates multiple recognizers and applies postprocessing.

    Parameters
    ----------
    recognizers:
        Recognizer instances to run.  Defaults to one instance of each class
        in ``DEFAULT_RECOGNIZERS``.
    normalize:
        Apply unicode NFC normalisation before recognition.
    postprocess_cfg:
        Keyword arguments forwarded to ``src.rules.postprocess.postprocess``.
        Defaults: trim_whitespace=True, trim_punctuation=True,
                  deduplicate=True, merge_adjacent=False.

    Usage
    ─────
        pipeline = RulesPipeline()
        spans = pipeline.run("Звоните +7 999 123-45-67 или пишите ivan@ya.ru")
    """

    def __init__(
        self,
        recognizers: Sequence[BaseRecognizer] | None = None,
        *,
        normalize: bool = True,
        **postprocess_cfg: object,
    ) -> None:
        if recognizers is None:
            self._recognizers: list[BaseRecognizer] = [cls() for cls in DEFAULT_RECOGNIZERS]
        else:
            self._recognizers = list(recognizers)

        self._normalize = normalize
        self._pp_cfg = postprocess_cfg

    def run(self, text: str) -> list[RecognizedSpan]:
        """Detect all PII in *text* and return postprocessed spans.

        Parameters
        ----------
        text:
            Input text (Russian or mixed).

        Returns
        -------
        list[RecognizedSpan]
            Sorted by ``start`` offset, postprocessed, overlaps resolved.
        """
        # Import here to avoid circular import at module load time
        from src.rules.postprocess import postprocess  # noqa: PLC0415

        if self._normalize:
            text = normalize_text(text)

        raw: list[RecognizedSpan] = []
        for rec in self._recognizers:
            try:
                raw.extend(rec.recognize(text))
            except Exception:
                logger.exception("Recognizer {} failed", rec.name)

        return postprocess(raw, text, **self._pp_cfg)  # type: ignore[arg-type]

    def run_all(self, texts: list[str]) -> list[list[RecognizedSpan]]:
        """Batch processing: run on a list of texts."""
        return [self.run(t) for t in texts]

    def add_recognizer(self, recognizer: BaseRecognizer) -> None:
        """Append a recognizer to the pipeline at runtime."""
        self._recognizers.append(recognizer)

    def __repr__(self) -> str:
        names = [r.name for r in self._recognizers]
        return f"RulesPipeline(recognizers={names})"
