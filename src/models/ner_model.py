"""
HuggingFace-based token classification model wrapper.

Responsibilities:
- Load a pretrained / fine-tuned checkpoint
- Tokenise input, run forward pass, decode BIO labels → Entity list
- Expose the BaseDetector interface so it plugs into PiiPipeline
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from loguru import logger

from src.rules.base import BaseDetector
from src.schema.categories import ID2LABEL, PiiCategory
from src.schema.entities import Entity, DocumentPrediction


class HFNerDetector(BaseDetector):
    """Wraps a HuggingFace token classification model as a BaseDetector."""

    name = "ner_model"

    def __init__(
        self,
        model_name_or_path: str | Path,
        *,
        device: str = "cpu",
        max_length: int = 512,
        batch_size: int = 1,
        confidence_threshold: float = 0.0,
    ) -> None:
        self._model_path = str(model_name_or_path)
        self._device = device
        self._max_length = max_length
        self._batch_size = batch_size
        self._confidence_threshold = confidence_threshold
        self._pipeline: Any = None  # lazy-loaded

    def _load(self) -> None:
        from transformers import pipeline as hf_pipeline  # type: ignore[import-untyped]

        logger.info("Loading NER model from {}", self._model_path)
        self._pipeline = hf_pipeline(
            task="token-classification",
            model=self._model_path,
            aggregation_strategy="first",
            device=self._device,
        )
        logger.info("NER model loaded")

    def _ensure_loaded(self) -> None:
        if self._pipeline is None:
            self._load()

    def detect(self, text: str) -> list[Entity]:
        self._ensure_loaded()
        raw: list[dict[str, Any]] = self._pipeline(  # type: ignore[operator]
            text,
            max_length=self._max_length,
            truncation=True,
        )
        entities: list[Entity] = []
        for item in raw:
            score: float = float(item.get("score", 1.0))
            if score < self._confidence_threshold:
                continue
            label: str = item["entity_group"]
            try:
                category = PiiCategory(label)
            except ValueError:
                logger.debug("Skipping unknown label: {}", label)
                continue
            entities.append(
                Entity(
                    start=item["start"],
                    end=item["end"],
                    category=category,
                    text=item["word"],
                    confidence=score,
                    source=self.name,
                )
            )
        return entities
