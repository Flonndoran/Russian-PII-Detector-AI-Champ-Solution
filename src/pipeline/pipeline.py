"""
End-to-end detection + masking pipeline.

Orchestrates:
1. Optional text normalisation
2. Rule-based detector(s)
3. Model-based detector(s)
4. Span merging / overlap resolution
5. Confidence filtering
6. Masking
"""

from __future__ import annotations

from loguru import logger

from src.pipeline.masker import Masker
from src.rules.base import BaseDetector
from src.schema.entities import DocumentPrediction, Entity, MaskingResult
from src.utils.text import normalize_text, resolve_overlaps


class PiiPipeline:
    """Main pipeline: detect → merge → mask."""

    def __init__(
        self,
        detectors: list[BaseDetector],
        *,
        confidence_threshold: float = 0.80,
        masker: Masker | None = None,
        normalize: bool = True,
    ) -> None:
        if not detectors:
            raise ValueError("At least one detector is required.")
        self.detectors = detectors
        self.confidence_threshold = confidence_threshold
        self.masker = masker or Masker()
        self.normalize = normalize

    def detect(self, text: str, doc_id: str = "") -> DocumentPrediction:
        """Run all detectors and return merged, deduplicated entities."""
        if self.normalize:
            text = normalize_text(text)

        all_entities: list[Entity] = []
        for detector in self.detectors:
            try:
                found = detector.detect(text)
                all_entities.extend(found)
            except Exception:
                logger.exception("Detector {} failed", detector.name)

        # Filter by confidence
        filtered = [e for e in all_entities if e.confidence >= self.confidence_threshold]

        # Resolve overlaps (greedy longest-first)
        raw_spans = [e.to_tuple() for e in filtered]
        resolved_tuples = resolve_overlaps(raw_spans, strategy="longest")
        resolved_set = set(resolved_tuples)

        merged: list[Entity] = [e for e in filtered if e.to_tuple() in resolved_set]
        merged.sort(key=lambda e: (e.start, e.end))

        return DocumentPrediction(doc_id=doc_id, text=text, entities=merged)

    def mask(self, text: str, doc_id: str = "") -> MaskingResult:
        """Detect and mask in one call."""
        prediction = self.detect(text, doc_id=doc_id)
        return self.masker.mask(prediction.text, prediction.entities)

    def detect_spans(self, text: str) -> list[tuple[int, int, str]]:
        """Shortcut: return competition-format span list only."""
        return self.detect(text).to_competition_format()
