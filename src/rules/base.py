"""Abstract base class for rule-based detectors."""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.schema.entities import Entity


class BaseDetector(ABC):
    """All rule-based and model-based detectors implement this interface."""

    name: str = "base"

    @abstractmethod
    def detect(self, text: str) -> list[Entity]:
        """Return detected PII entities for *text*.

        Implementations MUST:
        - set entity.source = self.name
        - not return overlapping spans (resolve internally if needed)
        - return [] when no entities are found
        """
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"
