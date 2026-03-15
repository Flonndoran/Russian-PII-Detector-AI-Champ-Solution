"""
Model serving layer: wraps a loaded NER model for synchronous and
batched inference with optional GPU support.

Intended to be instantiated once at startup (singleton pattern via lifespan).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.schema.entities import DocumentPrediction, SpanList


class BasePredictor(ABC):
    """Interface for all NER model backends."""

    @abstractmethod
    def predict(self, text: str) -> DocumentPrediction: ...

    @abstractmethod
    def predict_batch(self, texts: list[str]) -> list[DocumentPrediction]: ...

    def predict_spans(self, text: str) -> SpanList:
        return self.predict(text).to_competition_format()


class DummyPredictor(BasePredictor):
    """No-op predictor for smoke-testing and CI pipelines."""

    def predict(self, text: str) -> DocumentPrediction:
        return DocumentPrediction(text=text, entities=[])

    def predict_batch(self, texts: list[str]) -> list[DocumentPrediction]:
        return [self.predict(t) for t in texts]
