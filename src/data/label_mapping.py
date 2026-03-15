"""
Label ↔ ID mapping for NER token classification.

Supports two modes:

1. **Closed vocabulary** — mapping is built from a fixed list of known labels
   (e.g. ``PiiCategory`` enum values).  Unknown labels raise ``KeyError``.

2. **Open vocabulary** — mapping is built dynamically from the corpus.
   New labels are assigned the next available id.  Useful for datasets that
   use free-text category names such as "Паспортные данные РФ".

Both modes produce consistent BIO-expanded label sets when requested
(``include_bio=True``): each category label ``L`` expands to ``B-L`` and ``I-L``,
and the special ``O`` tag is always at index 0.

Usage
─────
    # From a fixed list
    lm = LabelMapping.from_labels(["PHONE", "EMAIL"])
    lm.label2id("B-PHONE")   # → 1
    lm.id2label(2)            # → "I-PHONE"

    # Dynamically from corpus spans
    lm = LabelMapping.from_spans([
        [(0, 5, "Паспортные данные РФ"), (6, 10, "ИНН")],
        [(0, 3, "Телефон")],
    ])
    lm.save("data/processed/label_map.json")
    lm2 = LabelMapping.load("data/processed/label_map.json")
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from src.schema.entities import SpanList


class LabelMapping:
    """Bidirectional label ↔ integer id mapping with optional BIO expansion."""

    _OUTSIDE = "O"

    def __init__(
        self,
        label2id: dict[str, int],
        id2label: dict[int, str],
        *,
        bio_expanded: bool,
    ) -> None:
        self._label2id = label2id
        self._id2label = id2label
        self._bio_expanded = bio_expanded

    # ------------------------------------------------------------------
    # Factory constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_labels(
        cls,
        labels: Sequence[str],
        *,
        include_bio: bool = True,
    ) -> "LabelMapping":
        """Build mapping from an explicit ordered list of category labels.

        Parameters
        ----------
        labels:
            Category names **without** B-/I- prefixes (e.g. ``["PHONE", "EMAIL"]``).
            Duplicates are silently removed while preserving order.
        include_bio:
            When True, expand each label into ``B-<label>`` and ``I-<label>``.
            When False, labels are stored verbatim (useful for sequence-level tasks).
        """
        seen: dict[str, None] = {}
        for lbl in labels:
            seen[lbl] = None
        unique_labels = list(seen.keys())

        if include_bio:
            tag_list = [cls._OUTSIDE] + [
                f"{prefix}{lbl}"
                for lbl in unique_labels
                for prefix in ("B-", "I-")
            ]
        else:
            tag_list = [cls._OUTSIDE] + unique_labels

        label2id = {tag: idx for idx, tag in enumerate(tag_list)}
        id2label = {idx: tag for tag, idx in label2id.items()}
        return cls(label2id, id2label, bio_expanded=include_bio)

    @classmethod
    def from_spans(
        cls,
        span_lists: Sequence[SpanList],
        *,
        include_bio: bool = True,
    ) -> "LabelMapping":
        """Build mapping by scanning all spans in a corpus.

        Labels are sorted alphabetically for determinism.

        Parameters
        ----------
        span_lists:
            Each element is a list of ``(start, end, label)`` tuples for
            one document.
        include_bio:
            See :meth:`from_labels`.
        """
        labels_seen: set[str] = set()
        for doc_spans in span_lists:
            for _, _, label in doc_spans:
                labels_seen.add(str(label))
        return cls.from_labels(sorted(labels_seen), include_bio=include_bio)

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def label2id(self, label: str) -> int:
        """Return integer id for *label*.

        Raises
        ------
        KeyError
            When *label* is not in the mapping.
        """
        return self._label2id[label]

    def id2label(self, idx: int) -> str:
        """Return label string for *idx*.

        Raises
        ------
        KeyError
            When *idx* is not in the mapping.
        """
        return self._id2label[idx]

    def get_label2id(self, label: str, default: int = -1) -> int:
        return self._label2id.get(label, default)

    def __len__(self) -> int:
        return len(self._label2id)

    def __contains__(self, label: object) -> bool:
        return label in self._label2id

    @property
    def num_labels(self) -> int:
        return len(self._label2id)

    @property
    def bio_expanded(self) -> bool:
        return self._bio_expanded

    @property
    def all_labels(self) -> list[str]:
        """All labels ordered by id."""
        return [self._id2label[i] for i in sorted(self._id2label)]

    @property
    def category_labels(self) -> list[str]:
        """Category names without B-/I- prefix (excluding 'O')."""
        if self._bio_expanded:
            return [
                lbl[2:]
                for lbl in self.all_labels
                if lbl.startswith("B-")
            ]
        return [lbl for lbl in self.all_labels if lbl != self._OUTSIDE]

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "label2id": self._label2id,
            "bio_expanded": self._bio_expanded,
        }

    def save(self, path: str | Path) -> None:
        """Serialise to a JSON file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "LabelMapping":
        """Deserialise from a JSON file produced by :meth:`save`."""
        with open(path, encoding="utf-8") as fh:
            data: dict[str, Any] = json.load(fh)
        label2id: dict[str, int] = data["label2id"]
        id2label: dict[int, str] = {int(k): v for k, v in
                                     {v: k for k, v in label2id.items()}.items()}
        return cls(label2id, id2label, bio_expanded=bool(data.get("bio_expanded", True)))

    def __repr__(self) -> str:
        cats = self.category_labels
        return (
            f"LabelMapping(num_labels={self.num_labels}, "
            f"bio_expanded={self._bio_expanded}, "
            f"categories={cats[:5]}{'...' if len(cats) > 5 else ''})"
        )
