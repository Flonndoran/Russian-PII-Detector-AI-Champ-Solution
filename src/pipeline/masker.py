"""
Masking and de-masking logic.

Takes a list of Entity objects, sorts them by offset, and replaces each
span with a placeholder token like [PERSON_NAME_0].

Guarantees:
- Non-overlapping spans (caller must resolve overlaps before calling)
- Deterministic placeholder indices within one MaskingResult
- Same surface form in the same call gets the same placeholder (optional)
"""

from __future__ import annotations

from collections import defaultdict

from src.schema.entities import Entity, MaskingResult, PlaceholderEntry


class Masker:
    def __init__(
        self,
        template: str = "[{category}_{index}]",
        *,
        deterministic: bool = True,
    ) -> None:
        """
        template:      Python format string with {category} and {index} placeholders.
        deterministic: If True, identical surface forms → same placeholder within one call.
        """
        self._template = template
        self._deterministic = deterministic

    def _make_placeholder(self, category: str, index: int) -> str:
        return self._template.format(category=category, index=index)

    def mask(self, text: str, entities: list[Entity]) -> MaskingResult:
        """Replace entity spans in *text* with placeholder tokens."""
        sorted_entities = sorted(entities, key=lambda e: (e.start, e.end))

        registry: list[PlaceholderEntry] = []
        category_counters: dict[str, int] = defaultdict(int)
        # deterministic: surface_form → placeholder
        surface_cache: dict[str, str] = {}

        result_parts: list[str] = []
        cursor = 0

        for entity in sorted_entities:
            if entity.start < cursor:
                # overlapping entity — skip (caller should resolve before masking)
                continue

            result_parts.append(text[cursor : entity.start])

            surface = entity.text
            category = entity.category.value

            if self._deterministic and surface in surface_cache:
                placeholder = surface_cache[surface]
            else:
                idx = category_counters[category]
                category_counters[category] += 1
                placeholder = self._make_placeholder(category, idx)
                if self._deterministic:
                    surface_cache[surface] = placeholder

            result_parts.append(placeholder)
            registry.append(
                PlaceholderEntry(
                    placeholder=placeholder,
                    original=surface,
                    category=entity.category,
                    start=entity.start,
                    end=entity.end,
                )
            )
            cursor = entity.end

        result_parts.append(text[cursor:])

        return MaskingResult(
            original_text=text,
            masked_text="".join(result_parts),
            registry=registry,
        )
