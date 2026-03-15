"""
Universal NER model interface.

All NER backends — HuggingFace token-classification, GLiNER, span-based,
LLM-based — must implement :class:`BaseNerModel`.

Design decisions
────────────────
- ``ModelSpan`` is the canonical output type for the model layer.
  It is richer than the competition's ``(start, end, label)`` tuple:
  it carries ``score``, ``text``, and ``source`` for logging / ensembling.
- Conversion helpers bridge ``ModelSpan`` ↔ ``RecognizedSpan`` and
  ``ModelSpan`` ↔ ``EntitySpan`` so all downstream consumers work
  without knowing the concrete model type.
- ``batch_predict`` has a default implementation (loop over texts) but
  subclasses should override it for true batched GPU inference.
- Lazy loading is encouraged: ``_load()`` is called on first use.

Planned adapters (not in this module):
    TokenClsAdapter  — HuggingFace AutoModelForTokenClassification
    GLiNERAdapter    — GLiNER span-prediction model
    SpanAdapter      — bi-encoder span scoring model
    LLMAdapter       — LLM-as-NER via structured output
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Sequence


# ---------------------------------------------------------------------------
# ModelSpan — universal output type
# ---------------------------------------------------------------------------


@dataclass
class ModelSpan:
    """A PII span produced by an NER model.

    Attributes
    ----------
    start:
        Inclusive start character offset in the original text.
    end:
        Exclusive end character offset.
    label:
        Category label string (e.g. ``"PHONE"``, ``"PERSON_NAME"``).
    score:
        Model confidence in ``[0.0, 1.0]``.  For ensemble spans this is
        typically the mean or min of contributing token scores.
    text:
        Surface form: ``original_text[start:end]``.
    source:
        Identifier of the adapter that produced this span.
        Conventionally ``"model:<adapter_name>"`` (e.g. ``"model:tokencls"``).
    """

    start: int
    end: int
    label: str
    score: float
    text: str
    source: str = "model"

    # ------------------------------------------------------------------
    # Derived properties
    # ------------------------------------------------------------------

    def length(self) -> int:
        return self.end - self.start

    def to_tuple(self) -> tuple[int, int, str]:
        """Return competition-compatible ``(start, end, label)``."""
        return (self.start, self.end, self.label)

    # ------------------------------------------------------------------
    # Converters
    # ------------------------------------------------------------------

    def to_entity_span(self) -> object:
        """Convert to ``EntitySpan`` (``src.data.preprocess``).

        The ``score`` field is dropped; only structural fields are kept.
        Imported lazily to avoid circular dependencies.
        """
        from src.data.preprocess import EntitySpan  # noqa: PLC0415

        return EntitySpan(start=self.start, end=self.end, label=self.label)

    def to_recognized_span(self) -> object:
        """Convert to ``RecognizedSpan`` (``src.rules.recognizers``).

        Imported lazily to avoid circular dependencies.
        """
        from src.rules.recognizers import RecognizedSpan  # noqa: PLC0415

        return RecognizedSpan(
            start=self.start,
            end=self.end,
            label=self.label,
            text=self.text,
            source=self.source,
            confidence=self.score,
        )

    # ------------------------------------------------------------------
    # Equality / hashing
    # ------------------------------------------------------------------

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ModelSpan):
            return NotImplemented
        return (self.start, self.end, self.label) == (other.start, other.end, other.label)

    def __hash__(self) -> int:
        return hash((self.start, self.end, self.label))

    def __repr__(self) -> str:
        return (
            f"ModelSpan({self.start}:{self.end} {self.label!r}"
            f" score={self.score:.3f} text={self.text!r})"
        )


# ---------------------------------------------------------------------------
# BaseNerModel
# ---------------------------------------------------------------------------


class BaseNerModel(ABC):
    """Abstract interface for all NER model adapters.

    Subclass contract
    -----------------
    1. Override :meth:`_load` to load weights / initialise the model.
    2. Override :meth:`predict` to run inference on a single text.
    3. Optionally override :meth:`batch_predict` for true batched inference.
    4. Set :attr:`name` to a unique string identifying the adapter.

    Lazy loading
    ------------
    Call :meth:`_ensure_loaded` at the start of ``predict`` / ``batch_predict``
    rather than loading in ``__init__``, so model weights are only pulled when
    actually needed (important for import-time speed and testing).

    Example skeleton
    ----------------
    .. code-block:: python

        class MyAdapter(BaseNerModel):
            name = "my_adapter"

            def _load(self) -> None:
                self._model = load_something(self._cfg.model_path)
                self._loaded = True

            def predict(self, text: str) -> list[ModelSpan]:
                self._ensure_loaded()
                raw = self._model.run(text)
                return self._decode(raw, text)
    """

    #: Human-readable adapter identifier; used in ``ModelSpan.source``.
    name: str = "model"

    def __init__(self) -> None:
        self._loaded: bool = False

    # ------------------------------------------------------------------
    # Lazy loading
    # ------------------------------------------------------------------

    @abstractmethod
    def _load(self) -> None:
        """Load model weights and any required resources.

        Must set ``self._loaded = True`` on success.
        """
        ...

    def _ensure_loaded(self) -> None:
        """Load the model on first call; no-op on subsequent calls."""
        if not self._loaded:
            self._load()

    # ------------------------------------------------------------------
    # Core inference API
    # ------------------------------------------------------------------

    @abstractmethod
    def predict(self, text: str) -> list[ModelSpan]:
        """Detect PII spans in a single text.

        Parameters
        ----------
        text:
            Raw input string (any length; long texts should be handled
            by chunking inside the implementation).

        Returns
        -------
        list[ModelSpan]
            Spans sorted by ``start`` offset, non-overlapping.
            Returns ``[]`` when no PII is found.
        """
        ...

    def batch_predict(self, texts: list[str]) -> list[list[ModelSpan]]:
        """Detect PII spans in a list of texts.

        Default implementation is a sequential loop.  Override for GPU batching.

        Parameters
        ----------
        texts:
            List of raw input strings.

        Returns
        -------
        list[list[ModelSpan]]
            One ``list[ModelSpan]`` per input text, in the same order.
        """
        return [self.predict(t) for t in texts]

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def predict_tuples(self, text: str) -> list[tuple[int, int, str]]:
        """Shortcut: predict and return competition-compatible tuple list."""
        return [s.to_tuple() for s in self.predict(text)]

    def __repr__(self) -> str:
        status = "loaded" if self._loaded else "not loaded"
        return f"{self.__class__.__name__}(name={self.name!r}, {status})"
