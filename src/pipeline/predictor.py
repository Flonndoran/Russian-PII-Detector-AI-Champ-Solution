"""
Hybrid PII predictor pipeline.

Combines rule-based recognizers, one or more NER models, boundary
refinement, and conflict resolution into a single unified interface.

Architecture
────────────
``PredictorMode``
    Enum controlling which sources are active:
    ``"rules_only"`` | ``"model_only"`` | ``"hybrid"``

``PredictorConfig``
    Flat configuration dataclass for the predictor.

``HybridPredictor``
    Main class with ``predict(text)`` and ``batch_predict(texts)`` methods.
    Returns ``list[EntitySpan]`` — the competition-compatible output format.

Pipeline steps (inside ``predict``)
────────────────────────────────────
1. **Rules** — ``RulesRunner.run(text)`` → ``list[RecognizedSpan]``
2. **Models** — each ``BaseNerModel.predict(text)`` → ``list[ModelSpan]``
   (supports a single ``model=`` or a list ``models=[spacy, gliner]``)
3. Both are converted to ``RefinedSpan`` and merged.
4. **Boundary refinement** — ``BoundaryRefiner.refine(text, spans)``
5. **Conflict resolution** — ``ConflictResolver.resolve(spans)``
6. Output is a deduplicated, non-overlapping ``list[EntitySpan]``
   sorted by ``(start, end, label)``.

Multi-model usage
─────────────────
    from src.pipeline.predictor import HybridPredictor, PredictorConfig
    from src.rules.recognizers import RulesPipeline
    from src.models.spacy_adapter import SpaCyAdapter, SpaCyConfig
    from src.models.gliner_adapter import GLiNERAdapter, GLiNERConfig

    rules  = RulesPipeline()
    spacy  = SpaCyAdapter(SpaCyConfig(model_name="ru_core_news_lg"))
    gliner = GLiNERAdapter(GLiNERConfig(model_name_or_path="urchade/gliner_multi-v2.1"))

    predictor = HybridPredictor(rules=rules, models=[spacy, gliner])
    spans = predictor.predict("Иван Петров, тел. +7 999 123-45-67")

    # Single model still supported (backwards compatible):
    predictor2 = HybridPredictor(rules=rules, model=gliner)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from loguru import logger

from src.data.preprocess import EntitySpan
from src.models.base import BaseNerModel, ModelSpan
from src.pipeline.boundary_refiner import BoundaryRefiner, RefinedSpan
from src.pipeline.conflict_resolver import (
    ConflictResolver,
    OverlapStrategy,
    ResolverConfig,
)
from src.rules.recognizers import RecognizedSpan


# ---------------------------------------------------------------------------
# Protocols for dependency injection / duck typing
# ---------------------------------------------------------------------------


@runtime_checkable
class RulesRunner(Protocol):
    """Minimal interface satisfied by ``RulesPipeline`` (and mocks)."""

    def run(self, text: str) -> list[RecognizedSpan]:
        """Return recognised spans for *text*."""
        ...


# ---------------------------------------------------------------------------
# Mode
# ---------------------------------------------------------------------------

PredictorMode = Literal["rules_only", "model_only", "hybrid"]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class PredictorConfig:
    """Configuration for :class:`HybridPredictor`.

    Attributes
    ----------
    mode:
        ``"rules_only"`` — use only rule-based recognizers.
        ``"model_only"`` — use only the NER model.
        ``"hybrid"``     — use both and merge with conflict resolution.
    refine_boundaries:
        When ``True`` (default), apply :class:`BoundaryRefiner` before
        conflict resolution.
    resolver:
        Full :class:`ResolverConfig` for the conflict resolver.  Controls
        overlap strategy, rule-priority labels, and confidence threshold.
    """

    mode: PredictorMode = "hybrid"
    refine_boundaries: bool = True
    resolver: ResolverConfig = field(default_factory=ResolverConfig)


# ---------------------------------------------------------------------------
# HybridPredictor
# ---------------------------------------------------------------------------


class HybridPredictor:
    """Unified PII detection pipeline combining rules, models, and post-processing.

    Parameters
    ----------
    rules:
        Rule-based pipeline.  Required when ``config.mode`` is
        ``"rules_only"`` or ``"hybrid"``.  Must implement the
        :class:`RulesRunner` protocol (has a ``run(text)`` method).
    model:
        Single NER model adapter (backwards-compatible parameter).
        Mutually exclusive with ``models``.
    models:
        List of NER model adapters (e.g. ``[spacy_adapter, gliner_adapter]``).
        All models are run in order and their spans are merged before
        conflict resolution.  Takes precedence over ``model`` if both given.
    refiner:
        Boundary refiner instance.  When ``None``, a default
        :class:`BoundaryRefiner` is constructed.
    config:
        Predictor configuration.  When ``None``, defaults are used.

    Raises
    ------
    ValueError
        When required components are missing for the requested mode.
    """

    def __init__(
        self,
        rules: RulesRunner | None = None,
        model: BaseNerModel | None = None,
        *,
        models: list[BaseNerModel] | None = None,
        refiner: BoundaryRefiner | None = None,
        config: PredictorConfig | None = None,
    ) -> None:
        self._config = config or PredictorConfig()
        self._rules = rules
        # Support both `model=` (single) and `models=` (list)
        if models is not None:
            self._models: list[BaseNerModel] = models
        elif model is not None:
            self._models = [model]
        else:
            self._models = []
        # Keep legacy single-model property for backwards compat
        self._model: BaseNerModel | None = self._models[0] if self._models else None
        self._refiner = refiner or BoundaryRefiner()
        self._resolver = ConflictResolver(self._config.resolver)

        # Validate that required components are present
        mode = self._config.mode
        if mode in ("rules_only", "hybrid") and rules is None:
            raise ValueError(
                f"mode={mode!r} requires a 'rules' pipeline, but None was given."
            )
        if mode in ("model_only", "hybrid") and not self._models:
            raise ValueError(
                f"mode={mode!r} requires a 'model' or 'models', but none were given."
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self, text: str) -> list[EntitySpan]:
        """Run the full pipeline on a single text.

        Parameters
        ----------
        text:
            Raw input string.

        Returns
        -------
        list[EntitySpan]
            Non-overlapping PII spans sorted by ``(start, end, label)``.
            Returns ``[]`` when no PII is found.
        """
        raw: list[RefinedSpan] = []

        # ── Step 1: Rule-based recognition ───────────────────────────
        if self._config.mode != "model_only" and self._rules is not None:
            try:
                rule_spans: list[RecognizedSpan] = self._rules.run(text)
                raw.extend(RefinedSpan.from_recognized_span(s) for s in rule_spans)
                logger.debug("Rules produced {} spans", len(rule_spans))
            except Exception:
                logger.exception("Rules pipeline failed; skipping rule spans.")

        # ── Step 2: Model predictions (one or more models) ────────────
        if self._config.mode != "rules_only" and self._models:
            for mdl in self._models:
                try:
                    model_spans: list[ModelSpan] = mdl.predict(text)
                    raw.extend(RefinedSpan.from_model_span(s) for s in model_spans)
                    logger.debug(
                        "Model '{}' produced {} spans", mdl.name, len(model_spans)
                    )
                except Exception:
                    logger.exception(
                        "Model '{}' prediction failed; skipping.", mdl.name
                    )

        if not raw:
            return []

        # ── Step 3: Boundary refinement ───────────────────────────────
        if self._config.refine_boundaries:
            raw = self._refiner.refine(text, raw)
            logger.debug("After boundary refinement: {} spans", len(raw))

        # ── Step 4: Conflict resolution ───────────────────────────────
        result = self._resolver.resolve(raw)
        logger.debug("Final output: {} spans", len(result))
        return result

    def batch_predict(self, texts: list[str]) -> list[list[EntitySpan]]:
        """Run the pipeline on a list of texts.

        Parameters
        ----------
        texts:
            List of raw input strings.

        Returns
        -------
        list[list[EntitySpan]]
            One ``list[EntitySpan]`` per input text, preserving order.
        """
        return [self.predict(t) for t in texts]

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def predict_scored(self, text: str) -> list[RefinedSpan]:
        """Like :meth:`predict` but return spans **before** conflict resolution.

        Returns all spans that survive boundary refinement, preserving their
        ``score`` and ``source`` fields.  Useful for threshold tuning: caller
        can apply per-label confidence filters and then call
        :class:`~src.pipeline.conflict_resolver.ConflictResolver` manually.

        Parameters
        ----------
        text:
            Raw input string.

        Returns
        -------
        list[RefinedSpan]
            Boundary-refined spans with scores, potentially overlapping.
            Empty list when no PII is found by any source.
        """
        raw: list[RefinedSpan] = []

        if self._config.mode != "model_only" and self._rules is not None:
            try:
                rule_spans = self._rules.run(text)
                raw.extend(RefinedSpan.from_recognized_span(s) for s in rule_spans)
            except Exception:
                logger.exception("Rules pipeline failed in predict_scored.")

        if self._config.mode != "rules_only" and self._models:
            for mdl in self._models:
                try:
                    model_spans = mdl.predict(text)
                    raw.extend(RefinedSpan.from_model_span(s) for s in model_spans)
                except Exception:
                    logger.exception(
                        "Model '{}' failed in predict_scored.", mdl.name
                    )

        if self._config.refine_boundaries and raw:
            raw = self._refiner.refine(text, raw)

        return raw

    def predict_tuples(self, text: str) -> list[tuple[int, int, str]]:
        """Return competition-format ``[(start, end, label), ...]``."""
        return [s.to_tuple() for s in self.predict(text)]

    @property
    def mode(self) -> PredictorMode:
        return self._config.mode

    def __repr__(self) -> str:
        parts = [f"mode={self._config.mode!r}"]
        if self._rules is not None:
            parts.append(f"rules={self._rules!r}")
        if self._models:
            names = [m.name for m in self._models]
            parts.append(f"models={names}")
        return f"HybridPredictor({', '.join(parts)})"
