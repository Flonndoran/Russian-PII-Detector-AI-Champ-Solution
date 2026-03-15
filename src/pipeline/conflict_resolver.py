"""
Conflict resolver for overlapping and duplicate PII spans.

Responsibilities
────────────────
1. **Filter** spans below ``min_confidence`` threshold.
2. **Remove exact duplicates** — same ``(start, end, label)`` from multiple
   sources → keep the span with the highest priority score.
3. **Resolve overlapping spans** using a configurable strategy so that the
   output contains no mutually overlapping intervals.
4. **Convert** surviving ``RefinedSpan`` objects to compact ``EntitySpan``
   and return them sorted by ``(start, end, label)``.

Strategies
──────────
``CONFIDENCE``
    Higher detection confidence wins.  Tiebreaker: longer span.
    This is the recommended default for hybrid (rules + model) pipelines.

``LONGEST``
    Longer span wins.  Tiebreaker: higher confidence.
    Useful when models tend to produce overly short segments.

``SHORTEST``
    Shorter span wins.  Tiebreaker: higher confidence.
    Useful for high-precision extraction of minimal-form identifiers.

``LABEL_PRIORITY``
    A caller-supplied ordered list of labels determines priority.
    Spans whose label appears earlier in ``label_priority_order`` win.
    Tiebreaker: confidence.

Rule-source priority (orthogonal to strategy)
─────────────────────────────────────────────
When ``rules_priority_labels`` is non-empty, a span coming from a
*rule-based* recogniser (``span.source`` starts with ``"rule"``) whose
label is in that set is given an extra priority boost — it beats any
overlapping model span regardless of the active strategy.  This reflects
the fact that regex / checksum validators for labels like *Email*,
*СНИЛС*, *ИНН* are deterministic and nearly 100 % precise.

Usage
─────
    from src.pipeline.conflict_resolver import ConflictResolver, ResolverConfig

    cfg = ResolverConfig(strategy=OverlapStrategy.CONFIDENCE)
    resolver = ConflictResolver(cfg)

    entity_spans = resolver.resolve(refined_spans)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Sequence

from loguru import logger

from src.data.preprocess import EntitySpan
from src.pipeline.boundary_refiner import RefinedSpan


# ---------------------------------------------------------------------------
# Strategy enum
# ---------------------------------------------------------------------------


class OverlapStrategy(StrEnum):
    """Strategy used when two spans overlap and exactly one must survive."""

    CONFIDENCE = "confidence"
    """Higher ``score`` wins; tiebreaker: longer span."""

    LONGEST = "longest"
    """Longer span wins; tiebreaker: higher ``score``."""

    SHORTEST = "shortest"
    """Shorter span wins; tiebreaker: higher ``score``."""

    LABEL_PRIORITY = "label_priority"
    """Ordered label list wins; tiebreaker: ``score``."""


# ---------------------------------------------------------------------------
# Labels that are highly precise when detected by rules
# ---------------------------------------------------------------------------

#: Default set of labels for which rule-source spans take unconditional
#: priority over model-source spans when both overlap.
#: These are highly precise pattern-based detectors (checksum-validated or
#: structurally unambiguous), so their output should override model guesses.
DEFAULT_RULES_PRIORITY_LABELS: frozenset[str] = frozenset(
    {
        "Email",
        "Номер телефона",
        "СНИЛС клиента",
        "Сведения об ИНН",
        "API ключи",
        "Номер карты",
        "Номер банковского счета",
        "CVV/CVC",
        "ПИН код",
        "Одноразовые коды",
        "Дата окончания срока действия карты",
        "Данные об организации/юридическом лице (ИНН, КПП, ОГРН, БИК, адреса, расчётный счёт)",
    }
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class ResolverConfig:
    """Configuration for :class:`ConflictResolver`.

    Attributes
    ----------
    strategy:
        How to rank competing (overlapping) spans.
    rules_priority_labels:
        Labels for which rule-source spans unconditionally beat model-source
        spans.  Empty ``frozenset()`` disables the rule-priority override.
    label_priority_order:
        Ordered list of labels used by the ``LABEL_PRIORITY`` strategy.
        The first label has the highest priority.
    min_confidence:
        Spans with ``score < min_confidence`` are discarded before any
        conflict resolution.
    rule_source_prefix:
        ``span.source`` values starting with this string are treated as
        "rule-sourced".  Defaults to ``"rule"`` (matches ``"rule:email"``
        etc.).
    """

    strategy: OverlapStrategy = OverlapStrategy.CONFIDENCE
    rules_priority_labels: frozenset[str] = field(
        default_factory=lambda: DEFAULT_RULES_PRIORITY_LABELS
    )
    label_priority_order: list[str] = field(default_factory=list)
    min_confidence: float = 0.0
    rule_source_prefix: str = "rule"


# ---------------------------------------------------------------------------
# Internal overlap helpers
# ---------------------------------------------------------------------------


def _spans_overlap(a: RefinedSpan, b: RefinedSpan) -> bool:
    """Return ``True`` when *a* and *b* share at least one character position."""
    return not (a.end <= b.start or b.end <= a.start)


def _exact_dup_key(span: RefinedSpan) -> tuple[int, int, str]:
    return (span.start, span.end, span.label)


# ---------------------------------------------------------------------------
# ConflictResolver
# ---------------------------------------------------------------------------


class ConflictResolver:
    """Resolve duplicate and overlapping PII spans into a clean ``EntitySpan`` list.

    Parameters
    ----------
    config:
        :class:`ResolverConfig` instance.  When ``None``, default config is used.
    """

    def __init__(self, config: ResolverConfig | None = None) -> None:
        self.config = config or ResolverConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def resolve(self, spans: Sequence[RefinedSpan]) -> list[EntitySpan]:
        """Run the full conflict-resolution pipeline.

        Parameters
        ----------
        spans:
            Mixed list of ``RefinedSpan`` from rules and/or model.
            May contain duplicates and overlaps.

        Returns
        -------
        list[EntitySpan]
            Non-overlapping, deduplicated spans, sorted by
            ``(start, end, label)``.
        """
        if not spans:
            return []

        # 1. Filter by minimum confidence
        filtered = self._filter_confidence(list(spans))
        if not filtered:
            return []

        # 2. Remove exact duplicates (same start/end/label)
        deduped = self._remove_exact_duplicates(filtered)

        # 3. Resolve overlapping spans
        resolved = self._resolve_overlaps(deduped)

        # 4. Convert to EntitySpan and sort
        result = [EntitySpan(start=s.start, end=s.end, label=s.label) for s in resolved]
        result.sort(key=lambda e: (e.start, e.end, e.label))
        return result

    # ------------------------------------------------------------------
    # Source classification
    # ------------------------------------------------------------------

    def _is_rule_source(self, span: RefinedSpan) -> bool:
        """Return ``True`` when *span* originated from a rule-based recogniser."""
        return span.source.startswith(self.config.rule_source_prefix)

    def _is_rule_priority(self, span: RefinedSpan) -> bool:
        """Return ``True`` when *span* should receive rule-priority boost."""
        return (
            bool(self.config.rules_priority_labels)
            and span.label in self.config.rules_priority_labels
            and self._is_rule_source(span)
        )

    # ------------------------------------------------------------------
    # Priority key
    # ------------------------------------------------------------------

    def _priority_key(self, span: RefinedSpan) -> tuple[int, float, float]:
        """Return a 3-tuple used for ranking; *higher* = higher priority.

        The first element encodes the rule-priority boost (1 vs 0), so that
        rule spans for priority labels always beat model spans regardless of
        the active strategy.
        """
        is_prio = int(self._is_rule_priority(span))
        strategy = self.config.strategy

        if strategy == OverlapStrategy.CONFIDENCE:
            primary = span.score
            secondary = float(span.length())

        elif strategy == OverlapStrategy.LONGEST:
            primary = float(span.length())
            secondary = span.score

        elif strategy == OverlapStrategy.SHORTEST:
            primary = float(-span.length())
            secondary = span.score

        elif strategy == OverlapStrategy.LABEL_PRIORITY:
            order = self.config.label_priority_order
            if span.label in order:
                rank = len(order) - order.index(span.label)
            else:
                rank = 0
            primary = float(rank)
            secondary = span.score

        else:
            primary = span.score
            secondary = float(span.length())

        return (is_prio, primary, secondary)

    # ------------------------------------------------------------------
    # Step implementations
    # ------------------------------------------------------------------

    def _filter_confidence(self, spans: list[RefinedSpan]) -> list[RefinedSpan]:
        threshold = self.config.min_confidence
        if threshold <= 0.0:
            return spans
        kept = [s for s in spans if s.score >= threshold]
        dropped = len(spans) - len(kept)
        if dropped:
            logger.debug("Confidence filter: dropped {} spans below {:.2f}", dropped, threshold)
        return kept

    def _remove_exact_duplicates(
        self, spans: list[RefinedSpan]
    ) -> list[RefinedSpan]:
        """Keep at most one span per ``(start, end, label)`` key.

        When duplicates exist, the span with the highest ``_priority_key``
        is retained so that rule-priority and strategy are both respected.
        """
        best: dict[tuple[int, int, str], RefinedSpan] = {}
        for span in spans:
            key = _exact_dup_key(span)
            if key not in best or self._priority_key(span) > self._priority_key(best[key]):
                best[key] = span

        deduped = list(best.values())
        dropped = len(spans) - len(deduped)
        if dropped:
            logger.debug("Deduplication: removed {} exact duplicates", dropped)
        return deduped

    def _resolve_overlaps(self, spans: list[RefinedSpan]) -> list[RefinedSpan]:
        """Greedy interval scheduling: accept spans in priority order.

        Spans are sorted by ``_priority_key`` descending.  Each span is
        accepted only if it does not overlap with any already-accepted span.
        This is O(n²) in the number of spans but NER outputs are typically
        small lists (< 50 per sentence), so this is acceptable.
        """
        sorted_spans = sorted(spans, key=self._priority_key, reverse=True)

        accepted: list[RefinedSpan] = []
        for candidate in sorted_spans:
            if any(_spans_overlap(candidate, kept) for kept in accepted):
                logger.debug(
                    "Overlap: dropped {}:{} '{}' (score={:.3f})",
                    candidate.start,
                    candidate.end,
                    candidate.label,
                    candidate.score,
                )
                continue
            accepted.append(candidate)

        return accepted
