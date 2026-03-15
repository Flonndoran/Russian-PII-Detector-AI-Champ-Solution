"""
GLiNER span-prediction model adapter.

GLiNER (Generalist and Lightweight Named Entity Recognition) is a span-based
NER model that accepts arbitrary target labels at inference time — no BIO
decoding, no tokenisation alignment.  The model directly outputs char-level
``(start, end, label, score)`` spans.

Architecture
────────────
``GLiNERConfig``
    Plain dataclass with all knobs: model path, target labels, threshold, etc.
    Can be created from a plain dict via ``from_dict``.

``GLiNERAdapter(BaseNerModel)``
    Full adapter:
        1. Lazy-load the GLiNER model from HuggingFace Hub or a local path.
        2. Call ``model.predict_entities(text, labels, ...)`` which handles
           tokenisation, chunking, and span extraction internally.
        3. Map GLiNER dicts → :class:`~src.models.base.ModelSpan`.

Long-text handling
──────────────────
GLiNER's library has native chunking via ``split_length`` and ``split_overlap``
parameters.  ``GLiNERConfig.split_length`` (default 384) controls the window
size in tokens; set to ``0`` to disable chunking (only safe for short texts).

Recommended models
──────────────────
* ``knowledgator/gliner-multi-pii-large-v1.0``  — multilingual PII, best accuracy
* ``knowledgator/gliner-multi-pii-small-v1.0``  — lighter version, faster
* ``urchade/gliner_multi-v2.1``                 — general multilingual NER

Usage
─────
    from src.models.gliner_adapter import GLiNERAdapter, GLiNERConfig
    from src.rules.regex_patterns import ALL_LABELS

    cfg = GLiNERConfig(
        model_name_or_path="knowledgator/gliner-multi-pii-large-v1.0",
        labels=list(ALL_LABELS),
        threshold=0.3,
    )
    model = GLiNERAdapter(cfg)
    spans = model.predict("Позвоните Ивану Петрову на +7 999 123-45-67")
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from src.models.base import BaseNerModel, ModelSpan

# Source tag written into every ModelSpan produced by this adapter.
_SOURCE = "model:gliner"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def _default_labels() -> list[str]:
    """Return the full Russian PII label set from the project taxonomy."""
    try:
        from src.rules.regex_patterns import ALL_LABELS  # type: ignore[attr-defined]
        return sorted(ALL_LABELS)
    except ImportError:
        return []


@dataclass
class GLiNERConfig:
    """Configuration for the GLiNER adapter.

    Attributes
    ----------
    model_name_or_path:
        HuggingFace Hub model name or local path to a saved GLiNER model.
        Example: ``"knowledgator/gliner-multi-pii-large-v1.0"``.
    labels:
        List of entity-type strings to search for.  GLiNER uses these as
        free-text prompts (unlike BIO models they are not fixed at training
        time).  Defaults to the full Russian PII taxonomy from the project.
    threshold:
        Minimum span confidence returned by the GLiNER model.  Lower values
        increase recall at the cost of precision.  Typical range: 0.2–0.5.
    device:
        PyTorch device string: ``"cpu"``, ``"cuda"``, ``"cuda:0"``, ``"mps"``.
    batch_size:
        Number of texts processed in a single :meth:`batch_predict` call.
    split_length:
        Chunking window (in tokens) for texts longer than the model's
        maximum sequence length.  ``0`` disables chunking.  Passed directly
        to ``model.predict_entities``.
    split_overlap:
        Overlap between consecutive chunks (in tokens).  Higher values reduce
        boundary errors but increase compute cost.
    flat_ner:
        When ``True`` (default), overlapping spans are resolved by the model
        keeping only the highest-scoring one per position.  Set to ``False``
        to allow nested entities.
    multi_label:
        When ``True``, a single span can carry multiple labels.
    min_score:
        Hard floor applied *after* the model threshold: any span with score
        below this is silently dropped.  Useful when combining with other
        adapters and you want a separate pipeline-level gate.
    """

    model_name_or_path: str | Path = "knowledgator/gliner-multi-pii-large-v1.0"
    labels: list[str] | None = None
    """Target entity types.  ``None`` (default) → auto-populate from the
    project's Russian PII taxonomy.  Pass an explicit list to override;
    pass ``[]`` to intentionally search for no labels (returns nothing)."""
    threshold: float = 0.3
    device: str = "cpu"
    batch_size: int = 8
    split_length: int = 384
    split_overlap: int = 64
    flat_ner: bool = True
    multi_label: bool = False
    min_score: float = 0.0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GLiNERConfig":
        """Create from a plain dict (e.g. parsed from YAML / Hydra config)."""
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})

    def __post_init__(self) -> None:
        # None means "use project defaults"; an explicit [] means "no labels".
        if self.labels is None:
            self.labels = _default_labels()
            if self.labels:
                logger.debug(
                    "GLiNERConfig: labels not supplied — using {} default PII labels.",
                    len(self.labels),
                )
            else:
                logger.warning(
                    "GLiNERConfig: labels is None and defaults could not be loaded. "
                    "The model will return no spans."
                )


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class GLiNERAdapter(BaseNerModel):
    """NER adapter for GLiNER span-prediction models.

    Parameters
    ----------
    cfg:
        Adapter configuration.  Can be a :class:`GLiNERConfig` instance,
        a plain dict (converted via ``GLiNERConfig.from_dict``), or a bare
        model-name string (uses all other defaults from :class:`GLiNERConfig`).

    Examples
    --------
    Minimal usage with default labels::

        adapter = GLiNERAdapter("knowledgator/gliner-multi-pii-large-v1.0")
        spans = adapter.predict("Иван Петров, тел: +7 916 000-11-22")

    Custom labels and threshold::

        cfg = GLiNERConfig(
            model_name_or_path="knowledgator/gliner-multi-pii-small-v1.0",
            labels=["ФИО клиента", "Номер телефона", "Email"],
            threshold=0.4,
            device="cuda",
        )
        adapter = GLiNERAdapter(cfg)
    """

    name: str = "gliner"

    def __init__(
        self,
        cfg: GLiNERConfig | dict | str | Path | None = None,
        *,
        model_path: str | Path | None = None,
    ) -> None:
        super().__init__()

        # Accept a bare model path string for convenience
        if isinstance(cfg, (str, Path)):
            cfg = GLiNERConfig(model_name_or_path=cfg)
        elif isinstance(cfg, dict):
            cfg = GLiNERConfig.from_dict(cfg)
        elif cfg is None:
            path = model_path or GLiNERConfig.model_name_or_path
            cfg = GLiNERConfig(model_name_or_path=path)

        self._cfg: GLiNERConfig = cfg
        self._model: Any | None = None

    # ------------------------------------------------------------------
    # Lazy loading
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """Load the GLiNER model from disk or HuggingFace Hub."""
        try:
            from gliner import GLiNER  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "GLiNER is not installed.  Run:\n"
                "  pip install gliner\n"
                "or add it to your project dependencies."
            ) from exc

        model_path = str(self._cfg.model_name_or_path)
        logger.info("Loading GLiNER model from '{}'", model_path)
        self._model = GLiNER.from_pretrained(model_path)

        if self._cfg.device not in ("cpu", ""):
            import torch  # type: ignore[import-untyped]
            self._model = self._model.to(torch.device(self._cfg.device))

        self._model.eval()
        logger.info(
            "GLiNER model ready | labels={} | threshold={} | device={}",
            len(self._cfg.labels),
            self._cfg.threshold,
            self._cfg.device,
        )
        self._loaded = True

    # ------------------------------------------------------------------
    # Core inference
    # ------------------------------------------------------------------

    def predict(self, text: str) -> list[ModelSpan]:
        """Detect PII spans in a single text.

        Internally calls ``GLiNER.predict_entities`` which handles chunking
        for long texts automatically via ``split_length`` / ``split_overlap``.

        Parameters
        ----------
        text:
            Raw input string.

        Returns
        -------
        list[ModelSpan]
            Detected spans sorted by ``start``.  ``[]`` when no PII found.
        """
        self._ensure_loaded()
        if not text or not self._cfg.labels:  # empty list → no labels configured
            return []

        try:
            kwargs = self._predict_kwargs()
            raw: list[dict] = self._model.predict_entities(
                text, self._cfg.labels, **kwargs
            )
        except Exception:
            logger.exception("GLiNER predict_entities failed for text of length {}.", len(text))
            return []

        return self._to_model_spans(raw, text)

    def batch_predict(self, texts: list[str]) -> list[list[ModelSpan]]:
        """Detect PII spans in a batch of texts.

        Uses ``GLiNER.batch_predict_entities`` for true batched GPU inference
        when the underlying model supports it.

        Parameters
        ----------
        texts:
            List of raw input strings.

        Returns
        -------
        list[list[ModelSpan]]
            One ``list[ModelSpan]`` per input text, same order as input.
        """
        self._ensure_loaded()
        if not texts:
            return []
        if not self._cfg.labels:  # explicit empty list → return empties without calling model
            return [[] for _ in texts]

        results: list[list[ModelSpan]] = []
        batch_size = self._cfg.batch_size

        for batch_start in range(0, len(texts), batch_size):
            batch = texts[batch_start: batch_start + batch_size]
            try:
                kwargs = self._predict_kwargs()
                batch_raw: list[list[dict]] = self._model.batch_predict_entities(
                    batch, self._cfg.labels, **kwargs
                )
                for raw_doc, text in zip(batch_raw, batch):
                    results.append(self._to_model_spans(raw_doc, text))
            except Exception:
                logger.exception(
                    "GLiNER batch_predict_entities failed for batch of {} texts. "
                    "Falling back to per-text predict.",
                    len(batch),
                )
                for text in batch:
                    results.append(self.predict(text))

        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _predict_kwargs(self) -> dict[str, Any]:
        """Build keyword arguments for ``predict_entities`` / ``batch_predict_entities``."""
        kwargs: dict[str, Any] = {
            "threshold": self._cfg.threshold,
            "flat_ner": self._cfg.flat_ner,
            "multi_label": self._cfg.multi_label,
        }
        # Only pass split args when chunking is enabled
        if self._cfg.split_length > 0:
            kwargs["split_length"] = self._cfg.split_length
            kwargs["split_overlap"] = self._cfg.split_overlap
        return kwargs

    def _to_model_spans(self, entities: list[dict], text: str) -> list[ModelSpan]:
        """Convert GLiNER entity dicts to :class:`~src.models.base.ModelSpan`.

        GLiNER entity dict keys:
            ``start``  — inclusive char offset (int)
            ``end``    — exclusive char offset (int)
            ``label``  — entity type string
            ``score``  — confidence in [0, 1]
            ``text``   — surface form (may differ from ``text[start:end]``
                         if the model applied any normalisation)

        Parameters
        ----------
        entities:
            Raw output from ``GLiNER.predict_entities``.
        text:
            Original input text (used to extract the exact surface form).

        Returns
        -------
        list[ModelSpan]
            Filtered, converted, and sorted spans.
        """
        spans: list[ModelSpan] = []
        n = len(text)

        for ent in entities:
            try:
                start = int(ent["start"])
                end = int(ent["end"])
                label = str(ent["label"])
                score = float(ent.get("score", 1.0))
            except (KeyError, TypeError, ValueError):
                logger.debug("GLiNER: skipping malformed entity dict: {}", ent)
                continue

            # Sanity-check offsets
            if not (0 <= start < end <= n):
                logger.debug(
                    "GLiNER: invalid offsets ({}, {}) for text of length {}; skipping.",
                    start, end, n,
                )
                continue

            if score < self._cfg.min_score:
                continue

            spans.append(
                ModelSpan(
                    start=start,
                    end=end,
                    label=label,
                    score=score,
                    text=text[start:end],
                    source=_SOURCE,
                )
            )

        return sorted(spans, key=lambda s: s.start)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def labels(self) -> list[str]:
        """Target PII labels this adapter searches for."""
        return list(self._cfg.labels)

    def set_labels(self, labels: list[str]) -> None:
        """Replace the target label list without reloading the model.

        Parameters
        ----------
        labels:
            New list of entity-type strings.
        """
        self._cfg.labels = list(labels)
        logger.info("GLiNERAdapter: labels updated to {} entries.", len(labels))

    def set_threshold(self, threshold: float) -> None:
        """Update the detection threshold without reloading the model.

        Parameters
        ----------
        threshold:
            New minimum confidence.  Must be in ``[0.0, 1.0]``.
        """
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {threshold}")
        self._cfg.threshold = threshold
        logger.info("GLiNERAdapter: threshold updated to {}.", threshold)

    def __repr__(self) -> str:
        status = "loaded" if self._loaded else "not loaded"
        return (
            f"GLiNERAdapter("
            f"model={self._cfg.model_name_or_path!r}, "
            f"labels={len(self._cfg.labels)}, "
            f"threshold={self._cfg.threshold}, "
            f"{status})"
        )
