"""
SpaCy NER model adapter for Russian PII detection.

SpaCy processes text in milliseconds — much faster than transformer-based
models — making it ideal as a first-pass component in a cascade pipeline.

Architecture
────────────
``SpaCyConfig``
    Configuration dataclass: model name/path, label mapping, confidence.

``SpaCyAdapter(BaseNerModel)``
    Adapter that wraps a spaCy ``nlp`` pipeline and maps its ``doc.ents``
    to :class:`~src.models.base.ModelSpan` using a configurable label map.

Label mapping
─────────────
SpaCy models (including ``ru_core_news_lg``) use CoNLL/OntoNotes tags such
as ``PER``, ``LOC``, ``ORG``, ``DATE``, ``MONEY``, etc.  The adapter maps
these to the project's Russian PII taxonomy via ``SpaCyConfig.label_map``.
Entities whose spaCy label is not in the map are **skipped** by default
(set ``keep_unmapped=True`` to pass them through as-is).

Custom / fine-tuned models
──────────────────────────
If you have fine-tuned a spaCy model directly on the Russian PII corpus
(with the exact Russian label strings), set ``label_map={}`` and the
adapter will use the model's own labels unchanged.

Supported model names (examples)
──────────────────────────────────
* ``ru_core_news_lg``    — spaCy large Russian model (CoNLL NER)
* ``ru_core_news_md``    — spaCy medium Russian model
* ``ru_core_news_sm``    — spaCy small Russian model (fastest)
* ``path/to/custom``     — any local spaCy pipeline directory

Installation
────────────
    pip install spacy
    python -m spacy download ru_core_news_lg

Usage
─────
    from src.models.spacy_adapter import SpaCyAdapter, SpaCyConfig

    cfg = SpaCyConfig(model_name="ru_core_news_lg")
    model = SpaCyAdapter(cfg)
    spans = model.predict("Иван Петров живёт в Москве, тел. +7 999 123-45-67")
    # → [ModelSpan(0:11 'ФИО' ...), ModelSpan(20:26 'Полный адрес' ...)]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from src.models.base import BaseNerModel, ModelSpan

_SOURCE = "model:spacy"

# ---------------------------------------------------------------------------
# Default label mapping: spaCy CoNLL tags → Russian PII taxonomy
# ---------------------------------------------------------------------------

# ru_core_news_* uses these entity labels:
# PER  — person name
# LOC  — location / address
# ORG  — organisation
# DATE — date expressions
# MONEY, PERCENT, TIME, CARDINAL, ORDINAL — numeric / financial

DEFAULT_LABEL_MAP: dict[str, str] = {
    # Person
    "PER":      "ФИО",
    "PERSON":   "ФИО",
    # Location / Address
    "LOC":      "Полный адрес",
    "GPE":      "Полный адрес",
    "FACILITY": "Полный адрес",
    # Organisation
    "ORG":      "Место работы",
    # Date
    "DATE":     "Дата",
    "TIME":     "Дата",
    # Finance
    "MONEY":    "Финансовая информация",
    # Misc
    "MISC":     None,   # None means skip
}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class SpaCyConfig:
    """Configuration for the SpaCy NER adapter.

    Attributes
    ----------
    model_name:
        SpaCy model name (e.g. ``"ru_core_news_lg"``) or path to a local
        pipeline directory.
    label_map:
        Mapping from spaCy entity labels to project PII labels.
        Labels mapped to ``None`` are skipped.
        Set to ``{}`` to use the model's own labels unchanged (useful for
        custom fine-tuned models).
    keep_unmapped:
        When ``True``, entities with labels not present in ``label_map``
        are included with their original spaCy label.
        When ``False`` (default), they are silently dropped.
    default_score:
        Confidence score assigned to all spaCy spans (spaCy rule-based NER
        does not output probabilities).  Range ``[0.0, 1.0]``.
    min_length:
        Minimum span length in characters.  Very short matches (< 2 chars)
        are almost always noise.
    disabled_pipes:
        List of spaCy pipeline components to disable for speed.
        Typically ``["parser", "senter"]`` when only NER is needed.
    """

    model_name: str = "ru_core_news_lg"
    label_map: dict[str, str | None] = field(
        default_factory=lambda: dict(DEFAULT_LABEL_MAP)
    )
    keep_unmapped: bool = False
    default_score: float = 0.85
    min_length: int = 2
    disabled_pipes: list[str] = field(
        default_factory=lambda: ["parser", "senter"]
    )

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SpaCyConfig":
        """Create from a plain dictionary (e.g. loaded from YAML)."""
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class SpaCyAdapter(BaseNerModel):
    """SpaCy NER adapter conforming to :class:`~src.models.base.BaseNerModel`.

    Parameters
    ----------
    cfg:
        :class:`SpaCyConfig` or a plain dict / model-name string.
    """

    name = "spacy"

    def __init__(self, cfg: SpaCyConfig | dict[str, Any] | str | None = None) -> None:
        super().__init__()
        if cfg is None:
            self._cfg = SpaCyConfig()
        elif isinstance(cfg, str):
            self._cfg = SpaCyConfig(model_name=cfg)
        elif isinstance(cfg, dict):
            self._cfg = SpaCyConfig.from_dict(cfg)
        else:
            self._cfg = cfg

        self._nlp: Any = None  # spacy.Language, loaded lazily

    # ------------------------------------------------------------------
    # Lazy loading
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """Load the spaCy model (first call only)."""
        try:
            import spacy  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "spaCy is not installed. Run:\n"
                "  pip install spacy\n"
                "  python -m spacy download ru_core_news_lg"
            ) from exc

        model_name = self._cfg.model_name
        logger.info("Loading spaCy model: '{}'", model_name)

        try:
            disabled = [
                p for p in self._cfg.disabled_pipes
                if p in spacy.load(model_name).pipe_names
            ]
        except Exception:
            disabled = self._cfg.disabled_pipes

        try:
            self._nlp = spacy.load(model_name, disable=disabled)
            logger.info(
                "spaCy model loaded | pipes={} | disabled={}",
                self._nlp.pipe_names,
                disabled,
            )
        except OSError as exc:
            raise OSError(
                f"spaCy model '{model_name}' not found. Download it with:\n"
                f"  python -m spacy download {model_name}"
            ) from exc

        self._loaded = True

    # ------------------------------------------------------------------
    # Core inference
    # ------------------------------------------------------------------

    def predict(self, text: str) -> list[ModelSpan]:
        """Run spaCy NER on *text* and return mapped PII spans.

        Parameters
        ----------
        text:
            Raw input string.

        Returns
        -------
        list[ModelSpan]
            Spans sorted by start offset.  Returns ``[]`` for empty text
            or when no entities survive the label map filter.
        """
        self._ensure_loaded()

        if not text or not text.strip():
            return []

        try:
            doc = self._nlp(text)
        except Exception:
            logger.exception("spaCy inference failed on text[:80]={!r}", text[:80])
            return []

        spans: list[ModelSpan] = []
        for ent in doc.ents:
            mapped = self._map_label(ent.label_)
            if mapped is None:
                continue

            start, end = ent.start_char, ent.end_char
            span_text = text[start:end]

            if (end - start) < self._cfg.min_length:
                continue

            spans.append(
                ModelSpan(
                    start=start,
                    end=end,
                    label=mapped,
                    score=self._cfg.default_score,
                    text=span_text,
                    source=_SOURCE,
                )
            )

        spans.sort(key=lambda s: (s.start, s.end))
        return spans

    def batch_predict(self, texts: list[str]) -> list[list[ModelSpan]]:
        """Run spaCy NER on a batch using ``nlp.pipe`` for efficiency.

        Parameters
        ----------
        texts:
            List of raw input strings.

        Returns
        -------
        list[list[ModelSpan]]
            One list of spans per text, in the same order.
        """
        self._ensure_loaded()

        if not texts:
            return []

        results: list[list[ModelSpan]] = []
        try:
            for doc, text in zip(
                self._nlp.pipe(texts, batch_size=64),
                texts,
            ):
                spans: list[ModelSpan] = []
                for ent in doc.ents:
                    mapped = self._map_label(ent.label_)
                    if mapped is None:
                        continue
                    start, end = ent.start_char, ent.end_char
                    if (end - start) < self._cfg.min_length:
                        continue
                    spans.append(
                        ModelSpan(
                            start=start,
                            end=end,
                            label=mapped,
                            score=self._cfg.default_score,
                            text=text[start:end],
                            source=_SOURCE,
                        )
                    )
                spans.sort(key=lambda s: (s.start, s.end))
                results.append(spans)
        except Exception:
            logger.exception("spaCy batch_predict failed; falling back to sequential.")
            results = [self.predict(t) for t in texts]

        return results

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _map_label(self, spacy_label: str) -> str | None:
        """Map a spaCy entity label to a project PII label.

        Returns ``None`` if the label should be skipped.
        """
        label_map = self._cfg.label_map

        # Empty map → use labels as-is (custom fine-tuned model)
        if not label_map:
            return spacy_label

        if spacy_label in label_map:
            return label_map[spacy_label]  # may be None → skip

        # Label not in map
        if self._cfg.keep_unmapped:
            return spacy_label
        return None

    @property
    def label_map(self) -> dict[str, str | None]:
        """Current label mapping."""
        return dict(self._cfg.label_map)

    def set_label_map(self, mapping: dict[str, str | None]) -> None:
        """Replace the label mapping at runtime."""
        self._cfg.label_map = mapping

    def __repr__(self) -> str:
        status = "loaded" if self._loaded else "not loaded"
        return (
            f"SpaCyAdapter(model={self._cfg.model_name!r}, "
            f"labels={len(self._cfg.label_map)}, {status})"
        )
