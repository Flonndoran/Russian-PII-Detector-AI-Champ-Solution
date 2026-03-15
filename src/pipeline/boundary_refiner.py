"""
Boundary refinement module for NER entity spans.

After rule-based or model-based detection, entity boundaries often contain
artifacts: leading/trailing whitespace, punctuation, unclosed quotes, or
broken initials/surname fragments.  This module provides a configurable
post-processing step that corrects span boundaries **per label**.

Architecture
────────────
``RefinedSpan``
    Canonical output type.  Extends ``(start, end, label)`` with ``score``,
    ``source``, and ``refinements`` — a trace of operation names applied
    to this span (useful for debugging and ablation studies).

``LabelPolicy``
    Dataclass holding all tuneable options for a single label:
    which operations to enable, which punctuation is structural (preserved),
    whether to expand partial names / merge adjacent fragments, etc.

``DEFAULT_POLICIES``
    Ready-made policies for all 30 Russian PII categories in the dataset.

``BoundaryRefiner``
    Main class.  Call :meth:`refine` with ``(text, spans)`` and receive a
    validated, refined span list.

Operations (applied in order per span)
───────────────────────────────────────
1. **trim_whitespace** — strip leading/trailing whitespace
2. **trim_punctuation** — strip edge punctuation that is NOT structural for
   the label (e.g. trailing ``,`` but preserve ``+`` for phone numbers)
3. **normalize_quotes** — remove unbalanced opening/closing quotes/brackets
4. **expand_initials** — extend leftward to capture initials before a surname
   (ФИО-specific: ``"А.Б. Иванов"`` instead of just ``"Иванов"``)
5. **expand_adjacent** (cross-span) — merge same-label spans whose gap
   contains only whitespace (and is within ``max_adjacent_gap`` chars)

After per-span operations, all spans are validated:
- Clamped to ``[0, len(text)]``
- Zero-length spans discarded

Factory helpers
───────────────
``RefinedSpan.from_recognized_span`` / ``from_model_span`` convert the two
existing rich span types without losing ``source`` or ``score``.

Usage
─────
    from src.pipeline.boundary_refiner import BoundaryRefiner, RefinedSpan

    refiner = BoundaryRefiner()

    # From RecognizedSpan (rules layer)
    spans = [RefinedSpan.from_recognized_span(s) for s in rule_spans]
    refined = refiner.refine(text, spans)

    # Directly from competition tuples
    spans = [RefinedSpan.from_tuple(t) for t in raw_tuples]
    refined = refiner.refine(text, spans)
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass, field
from typing import Sequence


# ---------------------------------------------------------------------------
# Punctuation constants
# ---------------------------------------------------------------------------

# Characters that are structurally part of specific PII and must never be
# stripped from edges.  Overridden per label via ``LabelPolicy``.
_DEFAULT_STRUCTURAL: frozenset[str] = frozenset()

# Quote / bracket characters: handled ONLY by _normalize_quotes (balanced check).
# _trim_punctuation must NOT touch these so that balanced pairs are preserved.
_QUOTE_AND_BRACKET_CHARS: frozenset[str] = frozenset(
    '"\'`'
    "\u00ab\u00bb"           # «  »  guillemets
    "\u2039\u203a"           # ‹  ›  single guillemets
    "\u201e\u201c\u201d"     # „  "  "  double quotation
    "\u201a\u2018\u2019"     # ‚  '  '  single quotation
    "\u201f\u201b"           # ‟  ‛  reversed quotation
    "()[]{}"
)

# Unicode dashes and ellipsis — always strippable from edges
_UNICODE_DASHES_ELLIPSIS: frozenset[str] = frozenset(
    "\u2014\u2013\u2012"     # —  –  ‒  dashes
    "\u2026"                 # …  ellipsis
)

# Punctuation safe to strip from edges (does NOT include quote/bracket chars).
_PUNCT_TO_STRIP: frozenset[str] = (
    frozenset(string.punctuation) - _QUOTE_AND_BRACKET_CHARS
    | _UNICODE_DASHES_ELLIPSIS
)

# Pairs: if a span starts with the key but does NOT contain the value,
# the opening character is unbalanced and should be removed (and vice-versa).
_OPEN_TO_CLOSE: dict[str, str] = {
    '"': '"',
    "'": "'",
    "\u00ab": "\u00bb",   # «  »
    "\u201e": "\u201c",   # „  "
    "\u2018": "\u2019",   # '  '
    "(": ")",
    "[": "]",
    "{": "}",
    "\u201c": "\u201d",   # "  "
}
_CLOSE_TO_OPEN: dict[str, str] = {v: k for k, v in _OPEN_TO_CLOSE.items()}

# Regex for Russian initials: uppercase letter + optional one lowercase + dot
# e.g. "А.", "Ив." — used for initials-lookbehind expansion only.
# We deliberately do NOT expand for full first names (e.g. "Иван ") because
# any capitalized Russian word would match, producing false positives.
_INITIAL_ATOM = r"[А-ЯЁ][а-яё]?\."
_INITIALS_PATTERN = re.compile(
    r"(?:" + _INITIAL_ATOM + r"\s*)+$"  # one or more initials at end of lookbehind
)


# ---------------------------------------------------------------------------
# LabelPolicy
# ---------------------------------------------------------------------------


@dataclass
class LabelPolicy:
    """Refinement configuration for a single entity label.

    Attributes
    ----------
    trim_whitespace:
        Remove leading/trailing whitespace characters.
    trim_punctuation:
        Remove leading/trailing punctuation that is not in ``structural_punct``.
    structural_punct:
        Characters that belong to the surface form and must NOT be stripped
        (e.g. ``+`` for phone, ``@`` for email).
    normalize_quotes:
        Remove unbalanced quote/bracket characters at span edges.
    expand_initials:
        For person-name labels: extend the span leftward to capture initials
        (e.g. ``"А.Б."`` before a surname).  Looks up to
        ``initials_lookbehind`` characters before ``start``.
    initials_lookbehind:
        Maximum characters to look left when ``expand_initials`` is ``True``.
    expand_adjacent:
        If ``True``, same-label spans whose gap is ≤ ``max_adjacent_gap``
        chars of whitespace are merged in a single cross-span pass.
    max_adjacent_gap:
        Maximum number of characters between two spans that can be merged.
        The gap must contain only whitespace.
    """

    trim_whitespace: bool = True
    trim_punctuation: bool = True
    structural_punct: frozenset[str] = field(default_factory=frozenset)
    normalize_quotes: bool = True
    expand_initials: bool = False
    initials_lookbehind: int = 15
    expand_adjacent: bool = False
    max_adjacent_gap: int = 2


# ---------------------------------------------------------------------------
# Default policies (30 Russian PII labels from the dataset)
# ---------------------------------------------------------------------------

_PHONE_STRUCTURAL = frozenset("+-() ")
_EMAIL_STRUCTURAL = frozenset("@._-+")
_URL_STRUCTURAL = frozenset("@._-+/:?=&#%~")
_CARD_STRUCTURAL = frozenset("- ")
_DATE_STRUCTURAL = frozenset(".-/")
_SNILS_STRUCTURAL = frozenset("-")
_ADDR_STRUCTURAL = frozenset("-/")
_API_STRUCTURAL = frozenset("-_.")
_CRYPTO_STRUCTURAL = frozenset()


#: Default per-label policies.  Keys are the raw Russian label strings
#: as they appear in ``train_dataset.tsv``.
DEFAULT_POLICIES: dict[str, LabelPolicy] = {
    # Person names — expand initials, merge adjacent fragments
    "ФИО": LabelPolicy(
        structural_punct=frozenset(),
        expand_initials=True,
        expand_adjacent=True,
        max_adjacent_gap=2,
    ),
    "Имя держателя карты": LabelPolicy(
        structural_punct=frozenset(),
        expand_initials=True,
        expand_adjacent=True,
    ),

    # Phone numbers — preserve + ( ) -
    "Номер телефона": LabelPolicy(
        structural_punct=_PHONE_STRUCTURAL,
        normalize_quotes=False,
    ),

    # Email — preserve @ . - _ +
    "Email": LabelPolicy(
        structural_punct=_EMAIL_STRUCTURAL,
        normalize_quotes=False,
    ),

    # Addresses — merge adjacent fragments (house number, street, etc.)
    "Полный адрес": LabelPolicy(
        structural_punct=_ADDR_STRUCTURAL,
        expand_adjacent=True,
        max_adjacent_gap=3,
        normalize_quotes=False,
    ),
    "Место рождения": LabelPolicy(
        structural_punct=_ADDR_STRUCTURAL,
        expand_adjacent=True,
        max_adjacent_gap=2,
        normalize_quotes=False,
    ),
    "Дата регистрации по месту жительства или пребывания": LabelPolicy(
        structural_punct=_ADDR_STRUCTURAL,
    ),

    # Dates
    "Дата рождения": LabelPolicy(structural_punct=_DATE_STRUCTURAL),
    "Дата окончания срока действия карты": LabelPolicy(structural_punct=_DATE_STRUCTURAL),

    # Documents
    "Паспортные данные": LabelPolicy(structural_punct=_SNILS_STRUCTURAL),
    "СНИЛС клиента": LabelPolicy(structural_punct=_SNILS_STRUCTURAL),
    "Сведения об ИНН": LabelPolicy(structural_punct=frozenset()),
    "Номер банковского счета": LabelPolicy(structural_punct=_CARD_STRUCTURAL),
    "Номер карты": LabelPolicy(structural_punct=_CARD_STRUCTURAL),
    "CVV/CVC": LabelPolicy(structural_punct=frozenset()),
    "ПИН код": LabelPolicy(structural_punct=frozenset()),

    # API / digital
    "API ключи": LabelPolicy(structural_punct=_API_STRUCTURAL, normalize_quotes=False),

    # Organisation data — sometimes contains slashes and commas
    "Данные об организации/юридическом лице (ИНН, КПП, ОГРН, БИК, адреса, расчётный счёт)": LabelPolicy(
        structural_punct=frozenset("/-.,"),
        expand_adjacent=True,
        max_adjacent_gap=2,
    ),
    "Наименование банка": LabelPolicy(
        expand_adjacent=True,
        max_adjacent_gap=2,
    ),

    # Misc — trim only, no expansion
    "Пароли": LabelPolicy(structural_punct=_API_STRUCTURAL, normalize_quotes=False),
    "Одноразовые коды": LabelPolicy(structural_punct=frozenset()),
    "Кодовые слова": LabelPolicy(structural_punct=frozenset()),
    "Содержимое магнитной полосы": LabelPolicy(structural_punct=frozenset()),

    "Водительское удостоверение": LabelPolicy(structural_punct=_SNILS_STRUCTURAL),
    "Свидетельство о рождении": LabelPolicy(structural_punct=_SNILS_STRUCTURAL),
    "Временное удостоверение личности": LabelPolicy(structural_punct=_SNILS_STRUCTURAL),
    "Серия и номер вида на жительство": LabelPolicy(structural_punct=_SNILS_STRUCTURAL),
    "Разрешение на работу / визу": LabelPolicy(structural_punct=frozenset("/")),

    "Гражданство и названия стран": LabelPolicy(structural_punct=frozenset()),
    "Данные об автомобиле клиента": LabelPolicy(structural_punct=frozenset("-")),
}

#: Fallback policy applied when the label is not in ``DEFAULT_POLICIES``.
FALLBACK_POLICY: LabelPolicy = LabelPolicy()


# ---------------------------------------------------------------------------
# RefinedSpan — canonical output type
# ---------------------------------------------------------------------------


@dataclass
class RefinedSpan:
    """A PII span after boundary refinement.

    Attributes
    ----------
    start:
        Inclusive start character offset (after refinement).
    end:
        Exclusive end character offset (after refinement).
    label:
        Entity category string.
    text:
        Surface form ``document_text[start:end]`` (auto-updated on creation).
    source:
        Provenance string (preserved from the original span).
    score:
        Detection confidence (preserved from the original span).
    refinements:
        Ordered list of operation names applied to this span.
        Empty when no changes were made.  Each entry is a short descriptor
        like ``"trim_ws"``, ``"trim_punct:trail"``, ``"normalize_quotes"``,
        ``"expand_initials"``.
    """

    start: int
    end: int
    label: str
    text: str
    source: str = "unknown"
    score: float = 1.0
    refinements: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def from_tuple(
        cls,
        span: tuple[int, int, str],
        document_text: str,
        *,
        source: str = "unknown",
        score: float = 1.0,
    ) -> "RefinedSpan":
        """Create from a competition-format ``(start, end, label)`` tuple."""
        start, end, label = span
        return cls(
            start=start,
            end=end,
            label=label,
            text=document_text[start:end],
            source=source,
            score=score,
        )

    @classmethod
    def from_recognized_span(cls, span: object) -> "RefinedSpan":
        """Create from a ``RecognizedSpan`` (src.rules.recognizers)."""
        s = span  # type: ignore[assignment]
        return cls(
            start=s.start,  # type: ignore[attr-defined]
            end=s.end,  # type: ignore[attr-defined]
            label=s.label,  # type: ignore[attr-defined]
            text=s.text,  # type: ignore[attr-defined]
            source=s.source,  # type: ignore[attr-defined]
            score=s.confidence,  # type: ignore[attr-defined]
        )

    @classmethod
    def from_model_span(cls, span: object) -> "RefinedSpan":
        """Create from a ``ModelSpan`` (src.models.base)."""
        s = span  # type: ignore[assignment]
        return cls(
            start=s.start,  # type: ignore[attr-defined]
            end=s.end,  # type: ignore[attr-defined]
            label=s.label,  # type: ignore[attr-defined]
            text=s.text,  # type: ignore[attr-defined]
            source=s.source,  # type: ignore[attr-defined]
            score=s.score,  # type: ignore[attr-defined]
        )

    # ------------------------------------------------------------------
    # Derived helpers
    # ------------------------------------------------------------------

    def length(self) -> int:
        return self.end - self.start

    def to_tuple(self) -> tuple[int, int, str]:
        """Competition-compatible ``(start, end, label)``."""
        return (self.start, self.end, self.label)

    def was_refined(self) -> bool:
        return bool(self.refinements)

    def __repr__(self) -> str:
        ops = ",".join(self.refinements) or "—"
        return (
            f"RefinedSpan({self.start}:{self.end} {self.label!r}"
            f" text={self.text!r} ops=[{ops}])"
        )


# ---------------------------------------------------------------------------
# Low-level operation functions
# ---------------------------------------------------------------------------


def _trim_whitespace(text: str, start: int, end: int) -> tuple[int, int, list[str]]:
    """Return (new_start, new_end, ops) after stripping whitespace."""
    content = text[start:end]
    lstripped = content.lstrip()
    new_start = start + (len(content) - len(lstripped))
    rstripped = lstripped.rstrip()
    new_end = new_start + len(rstripped)

    ops: list[str] = []
    if new_start != start or new_end != end:
        ops.append("trim_ws")
    return new_start, new_end, ops


def _trim_punctuation(
    text: str,
    start: int,
    end: int,
    structural_punct: frozenset[str],
) -> tuple[int, int, list[str]]:
    """Return (new_start, new_end, ops) after stripping non-structural edge punctuation.

    Only strips characters in ``_PUNCT_TO_STRIP`` (which excludes quote/bracket
    chars handled by ``_normalize_quotes``).
    """
    strippable = _PUNCT_TO_STRIP - structural_punct
    content = text[start:end]

    # Strip from leading edge
    lead_stripped = 0
    for ch in content:
        if ch in strippable:
            lead_stripped += 1
        else:
            break

    content_after_lead = content[lead_stripped:]
    # Strip from trailing edge
    trail_stripped = 0
    for ch in reversed(content_after_lead):
        if ch in strippable:
            trail_stripped += 1
        else:
            break

    new_start = start + lead_stripped
    new_end = end - trail_stripped

    ops: list[str] = []
    if lead_stripped:
        ops.append("trim_punct:lead")
    if trail_stripped:
        ops.append("trim_punct:trail")
    return new_start, new_end, ops


def _normalize_quotes(
    text: str,
    start: int,
    end: int,
) -> tuple[int, int, list[str]]:
    """Remove unbalanced quote/bracket characters at span edges.

    A leading opening quote is removed if its closing counterpart does NOT
    appear anywhere inside the span (after the first character).
    A trailing closing quote is removed if its opening counterpart does NOT
    appear anywhere inside the span (before the last character).
    Balanced pairs are left intact.
    """
    if end <= start:
        return start, end, []

    content = text[start:end]
    ops: list[str] = []

    # --- Check leading character ---
    first = content[0] if content else ""
    if first in _OPEN_TO_CLOSE:
        closer = _OPEN_TO_CLOSE[first]
        if closer not in content[1:]:
            start += 1
            content = text[start:end]
            ops.append("normalize_quotes:open")

    # --- Check trailing character ---
    if end > start:
        content = text[start:end]
        last = content[-1] if content else ""
        if last in _CLOSE_TO_OPEN:
            opener = _CLOSE_TO_OPEN[last]
            if opener not in content[:-1]:
                end -= 1
                ops.append("normalize_quotes:close")

    return start, end, ops


def _expand_initials(
    text: str,
    start: int,
    lookbehind: int = 15,
) -> tuple[int, list[str]]:
    """Extend ``start`` leftward to capture initials before a surname.

    Looks up to ``lookbehind`` characters before ``start`` for patterns like
    ``"А."`` or ``"А.Б. "`` immediately preceding the span.

    Only expands for *initials* (letter + dot), not full first names, to
    avoid false positives on ordinary capitalized words (e.g. nouns at the
    start of a sentence).

    Returns ``(new_start, ops)``.
    """
    if start == 0:
        return start, []

    window = text[max(0, start - lookbehind): start]

    # Match one or more initials (letter + dot) at the end of the window
    m = _INITIALS_PATTERN.search(window)
    if m:
        new_start = start - (len(window) - m.start())
        return new_start, ["expand_initials"]

    return start, []


def _clamp(start: int, end: int, text_len: int) -> tuple[int, int]:
    """Clamp span to valid ``[0, text_len]`` range."""
    return max(0, start), min(text_len, end)


# ---------------------------------------------------------------------------
# BoundaryRefiner
# ---------------------------------------------------------------------------


class BoundaryRefiner:
    """Refine entity span boundaries according to per-label policies.

    Parameters
    ----------
    policies:
        Mapping from label string to :class:`LabelPolicy`.  When ``None``,
        :data:`DEFAULT_POLICIES` is used.  You can pass a partial dict; labels
        not in the dict fall back to ``FALLBACK_POLICY``.
    fallback_policy:
        Policy used for labels not found in ``policies``.

    Example
    -------
    .. code-block:: python

        refiner = BoundaryRefiner()

        spans = [
            RefinedSpan.from_tuple((10, 18, "ФИО"), text),
            RefinedSpan.from_tuple((25, 34, "Номер телефона"), text),
        ]
        refined = refiner.refine(text, spans)
    """

    def __init__(
        self,
        policies: dict[str, LabelPolicy] | None = None,
        fallback_policy: LabelPolicy | None = None,
    ) -> None:
        self._policies: dict[str, LabelPolicy] = policies if policies is not None else DEFAULT_POLICIES
        self._fallback: LabelPolicy = fallback_policy if fallback_policy is not None else FALLBACK_POLICY

    def get_policy(self, label: str) -> LabelPolicy:
        """Return the policy for *label*, falling back to the default."""
        return self._policies.get(label, self._fallback)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def refine(
        self,
        text: str,
        spans: Sequence[RefinedSpan],
    ) -> list[RefinedSpan]:
        """Apply boundary refinement to all spans.

        Parameters
        ----------
        text:
            The original document text (character-indexed).
        spans:
            Spans to refine.  Must be :class:`RefinedSpan` instances
            (use factory classmethods to convert from other types).

        Returns
        -------
        list[RefinedSpan]
            Refined spans, sorted by ``start``, with zero-length spans
            discarded.  Spans are never extended beyond ``[0, len(text)]``.
        """
        text_len = len(text)

        # Step 1: Per-span operations
        step1: list[RefinedSpan] = []
        for span in spans:
            refined = self._refine_single(text, span, text_len)
            if refined is not None:
                step1.append(refined)

        # Step 2: Cross-span — expand adjacent same-label spans
        step2 = self._expand_adjacent_pass(text, step1)

        # Step 3: Final validation — discard zero-length, sort
        valid = [s for s in step2 if s.start < s.end]
        valid.sort(key=lambda s: (s.start, s.end))
        return valid

    # ------------------------------------------------------------------
    # Per-span pipeline
    # ------------------------------------------------------------------

    def _refine_single(
        self,
        text: str,
        span: RefinedSpan,
        text_len: int,
    ) -> RefinedSpan | None:
        """Apply all single-span operations and return a new ``RefinedSpan``.

        Returns ``None`` if the span becomes zero-length during processing.
        """
        policy = self.get_policy(span.label)
        start, end = span.start, span.end
        ops: list[str] = list(span.refinements)

        # 1. Trim whitespace ──────────────────────────────────────────
        if policy.trim_whitespace:
            start, end, new_ops = _trim_whitespace(text, start, end)
            ops.extend(new_ops)
            if start >= end:
                return None

        # 2. Trim punctuation ─────────────────────────────────────────
        if policy.trim_punctuation:
            start, end, new_ops = _trim_punctuation(
                text, start, end, policy.structural_punct
            )
            ops.extend(new_ops)
            if start >= end:
                return None

        # 3. Normalize quotes ─────────────────────────────────────────
        if policy.normalize_quotes:
            start, end, new_ops = _normalize_quotes(text, start, end)
            ops.extend(new_ops)
            if start >= end:
                return None

        # 4. Trim whitespace again (quotes removal may expose new ws) ──
        if policy.trim_whitespace and ops:
            start, end, extra_ws = _trim_whitespace(text, start, end)
            if extra_ws:
                ops.append("trim_ws:post_quote")
            if start >= end:
                return None

        # 5. Expand initials (person names) ───────────────────────────
        if policy.expand_initials:
            start, new_ops = _expand_initials(text, start, policy.initials_lookbehind)
            ops.extend(new_ops)

        # 6. Clamp to text boundaries ─────────────────────────────────
        start, end = _clamp(start, end, text_len)
        if start >= end:
            return None

        return RefinedSpan(
            start=start,
            end=end,
            label=span.label,
            text=text[start:end],
            source=span.source,
            score=span.score,
            refinements=ops,
        )

    # ------------------------------------------------------------------
    # Cross-span operations
    # ------------------------------------------------------------------

    def _expand_adjacent_pass(
        self,
        text: str,
        spans: list[RefinedSpan],
    ) -> list[RefinedSpan]:
        """Merge same-label adjacent spans when policy allows it.

        Two spans are merged when:
        - Both have the same ``label``
        - The label's policy has ``expand_adjacent=True``
        - The gap between them (``span2.start - span1.end``) is ≤
          ``policy.max_adjacent_gap`` characters
        - All characters in the gap are whitespace
        """
        if not spans:
            return spans

        # Group by label so we can apply per-label merge rules efficiently.
        # Then reconstruct the sorted list after merging.
        result: list[RefinedSpan] = []
        pending: RefinedSpan | None = None

        # Spans are already sorted by start; process left-to-right
        for span in spans:
            if pending is None:
                pending = span
                continue

            policy = self.get_policy(pending.label)
            can_merge = (
                policy.expand_adjacent
                and span.label == pending.label
                and (span.start - pending.end) <= policy.max_adjacent_gap
                and text[pending.end: span.start].strip() == ""
            )

            if can_merge:
                # Merge: extend pending to cover span
                merged_refinements = list(pending.refinements)
                if "expand_adjacent" not in merged_refinements:
                    merged_refinements.append("expand_adjacent")
                pending = RefinedSpan(
                    start=pending.start,
                    end=span.end,
                    label=pending.label,
                    text=text[pending.start: span.end],
                    source=pending.source,
                    score=min(pending.score, span.score),
                    refinements=merged_refinements,
                )
            else:
                result.append(pending)
                pending = span

        if pending is not None:
            result.append(pending)

        return result
