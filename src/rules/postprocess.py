"""
Postprocessing pipeline for ``RecognizedSpan`` lists.

Functions
─────────
trim_whitespace(span, text)
    Shrink ``start``/``end`` so the span no longer contains leading or
    trailing whitespace characters.  Updates ``text`` accordingly.

trim_punctuation(span, text)
    Shrink ``start``/``end`` to remove edge punctuation characters
    (configurable via ``PUNCT_CHARS``).  Runs AFTER whitespace trimming.

deduplicate(spans)
    Remove exact duplicates: spans with identical ``(start, end, label)``.
    When duplicates exist, the one with highest ``confidence`` is kept.

resolve_overlaps(spans)
    When two spans overlap (but are not identical), keep the one with higher
    ``priority`` = confidence × length.  Ties broken by longest span.

merge_adjacent(spans, text, max_gap, same_label_only)
    Merge consecutive spans that are separated by at most ``max_gap``
    characters (default 0).  Only merges when the gap contains only
    whitespace or the configured fill characters.

postprocess(spans, text, ...)
    Convenience entry-point that calls all steps in order.

Design notes
────────────
- All functions are **pure** (no mutation of input ``spans``).
- They return new lists; callers can chain them freely.
- ``trim_*`` functions never produce zero-length spans; such spans are dropped.
"""

from __future__ import annotations

import string
from dataclasses import replace
from typing import Collection

from src.rules.recognizers import RecognizedSpan

# Characters considered punctuation at span edges
# Characters that are part of PII surface forms and must NOT be stripped
# even though Python's string.punctuation considers them punctuation.
_STRUCTURAL_PUNCT: frozenset[str] = frozenset("+-@#_/")

PUNCT_CHARS: frozenset[str] = (
    frozenset(string.punctuation)
    - _STRUCTURAL_PUNCT
    | frozenset(
        "\u00ab\u00bb"          # « »  (guillemets)
        "\u201e\u201c\u201d"    # „ " "  (double quotation)
        "\u201a\u2018\u2019"    # ‚ ' '  (single quotation)
        "\u201f\u201b"          # ‟ ‛  (reversed)
        "\u2014\u2013"          # — –  (dashes)
        "\u2026"                # …  (ellipsis)
    )
)


# ---------------------------------------------------------------------------
# trim_whitespace
# ---------------------------------------------------------------------------


def trim_whitespace(span: RecognizedSpan, text: str) -> RecognizedSpan | None:
    """Remove leading / trailing whitespace from a span.

    Returns ``None`` when the trimmed span becomes empty.

    Parameters
    ----------
    span:
        The span to trim (not mutated).
    text:
        The source text used to recompute the surface form.

    Returns
    -------
    RecognizedSpan | None
        New span with adjusted offsets and updated ``text``, or ``None``
        if trimming left nothing.
    """
    start, end = span.start, span.end
    surface = text[start:end]

    # Trim leading
    lstripped = surface.lstrip()
    if not lstripped:
        return None
    start += len(surface) - len(lstripped)

    # Trim trailing
    rstripped = lstripped.rstrip()
    if not rstripped:
        return None
    end = start + len(rstripped)

    if start == span.start and end == span.end:
        return span

    return replace(span, start=start, end=end, text=text[start:end])


# ---------------------------------------------------------------------------
# trim_punctuation
# ---------------------------------------------------------------------------


def trim_punctuation(
    span: RecognizedSpan,
    text: str,
    punct_chars: Collection[str] = PUNCT_CHARS,
) -> RecognizedSpan | None:
    """Remove edge punctuation characters from a span.

    Punctuation is defined by ``punct_chars`` (default: ``PUNCT_CHARS``).
    Always call :func:`trim_whitespace` first for best results.

    Returns ``None`` when trimming leaves an empty span.
    """
    start, end = span.start, span.end
    surface = text[start:end]

    # Trim leading punctuation
    i = 0
    while i < len(surface) and surface[i] in punct_chars:
        i += 1
    if i == len(surface):
        return None
    start += i
    surface = surface[i:]

    # Trim trailing punctuation
    j = len(surface)
    while j > 0 and surface[j - 1] in punct_chars:
        j -= 1
    if j == 0:
        return None
    end = start + j

    if start == span.start and end == span.end:
        return span

    return replace(span, start=start, end=end, text=text[start:end])


# ---------------------------------------------------------------------------
# deduplicate
# ---------------------------------------------------------------------------


def deduplicate(spans: list[RecognizedSpan]) -> list[RecognizedSpan]:
    """Remove exact duplicate spans, keeping the highest-confidence copy.

    Two spans are duplicates when ``(start, end, label)`` all match.

    Parameters
    ----------
    spans:
        Input spans (not mutated).

    Returns
    -------
    list[RecognizedSpan]
        De-duplicated spans, sorted by ``(start, end)``.
    """
    best: dict[tuple[int, int, str], RecognizedSpan] = {}

    for span in spans:
        key = (span.start, span.end, span.label)
        existing = best.get(key)
        if existing is None or span.confidence > existing.confidence:
            best[key] = span

    return sorted(best.values(), key=lambda s: (s.start, s.end))


# ---------------------------------------------------------------------------
# resolve_overlaps
# ---------------------------------------------------------------------------


def resolve_overlaps(spans: list[RecognizedSpan]) -> list[RecognizedSpan]:
    """Remove overlapping spans using a greedy longest-highest-priority strategy.

    Priority score = ``confidence × length``.  When two spans overlap, the one
    with the higher score survives.  Ties are broken by longer span.

    Parameters
    ----------
    spans:
        Input spans (not mutated).  Should already be deduplicated.

    Returns
    -------
    list[RecognizedSpan]
        Non-overlapping spans sorted by ``start``.
    """

    def _score(s: RecognizedSpan) -> float:
        return s.confidence * s.length()

    sorted_spans = sorted(spans, key=lambda s: (-_score(s), s.start))
    result: list[RecognizedSpan] = []

    for candidate in sorted_spans:
        # Check against already-accepted spans
        conflict = any(
            candidate.start < accepted.end and accepted.start < candidate.end
            for accepted in result
        )
        if not conflict:
            result.append(candidate)

    return sorted(result, key=lambda s: s.start)


# ---------------------------------------------------------------------------
# merge_adjacent
# ---------------------------------------------------------------------------


def merge_adjacent(
    spans: list[RecognizedSpan],
    text: str,
    *,
    max_gap: int = 0,
    same_label_only: bool = True,
    gap_chars: Collection[str] = frozenset(" \t\n\r"),
) -> list[RecognizedSpan]:
    """Merge consecutive spans separated by at most ``max_gap`` characters.

    Merging is justified when:
    - The gap between them is ≤ ``max_gap`` characters **AND**
    - All gap characters are in ``gap_chars`` (whitespace by default) **AND**
    - Either ``same_label_only=False`` OR the labels match.

    When spans are merged:
    - ``start`` = earlier span's start
    - ``end``   = later span's end
    - ``text``  = ``original_text[start:end]``
    - ``confidence`` = ``min(a.confidence, b.confidence)`` (conservative)
    - ``label`` = earlier span's label (or shared label)

    Parameters
    ----------
    spans:
        Input spans sorted by ``start`` (assumed non-overlapping).
    text:
        Source text for recomputing surface form of merged spans.
    max_gap:
        Maximum number of characters allowed in the gap.  0 means spans
        must be immediately adjacent (no gap at all).
    same_label_only:
        When ``True`` (default), only merge spans with the same label.
    gap_chars:
        Characters that are allowed in the gap region.

    Returns
    -------
    list[RecognizedSpan]
        Spans after merging, sorted by ``start``.
    """
    if not spans:
        return []

    sorted_spans = sorted(spans, key=lambda s: s.start)
    result: list[RecognizedSpan] = [sorted_spans[0]]

    for current in sorted_spans[1:]:
        prev = result[-1]

        gap = current.start - prev.end
        if gap < 0:
            # Overlapping — keep current (longer/higher confidence)
            if current.length() * current.confidence > prev.length() * prev.confidence:
                result[-1] = current
            continue

        # Check merge conditions
        gap_text = text[prev.end: current.start]
        gap_ok = gap <= max_gap and all(ch in gap_chars for ch in gap_text)
        label_ok = (not same_label_only) or (prev.label == current.label)

        if gap_ok and label_ok:
            merged = replace(
                prev,
                end=current.end,
                text=text[prev.start: current.end],
                confidence=min(prev.confidence, current.confidence),
            )
            result[-1] = merged
        else:
            result.append(current)

    return result


# ---------------------------------------------------------------------------
# postprocess (entry-point)
# ---------------------------------------------------------------------------


def postprocess(
    spans: list[RecognizedSpan],
    text: str,
    *,
    trim_whitespace: bool = True,
    trim_punctuation: bool = True,
    deduplicate: bool = True,
    merge_adjacent_cfg: dict[str, object] | None = None,
) -> list[RecognizedSpan]:
    """Apply the full postprocessing chain to a list of raw recognized spans.

    Steps (in order):
    1. ``trim_whitespace`` — strip whitespace from span edges
    2. ``trim_punctuation`` — strip punctuation from span edges
    3. ``deduplicate`` — remove exact ``(start, end, label)`` duplicates
    4. ``resolve_overlaps`` — keep highest-priority span when two overlap
    5. ``merge_adjacent`` — optionally merge consecutive spans (disabled by default)

    Parameters
    ----------
    spans:
        Raw spans from one or more recognizers.
    text:
        Source text (used for surface-form recomputation).
    trim_whitespace:
        Enable whitespace trimming (default ``True``).
    trim_punctuation:
        Enable punctuation trimming (default ``True``).
    deduplicate:
        Enable duplicate removal (default ``True``).
    merge_adjacent_cfg:
        When given, :func:`merge_adjacent` is called with these kwargs.
        Example: ``{"max_gap": 1, "same_label_only": True}``.

    Returns
    -------
    list[RecognizedSpan]
        Processed spans sorted by ``start``.
    """
    # Bind module-level functions under private aliases to avoid being shadowed
    # by the boolean parameters that share the same names.
    _trim_ws = globals()["trim_whitespace"]
    _trim_pu = globals()["trim_punctuation"]
    _dedup = globals()["deduplicate"]
    _resolve = globals()["resolve_overlaps"]
    _merge = globals()["merge_adjacent"]

    result: list[RecognizedSpan] = list(spans)

    # 1. Trim whitespace
    if trim_whitespace:
        trimmed_ws: list[RecognizedSpan] = []
        for s in result:
            t = _trim_ws(s, text)
            if t is not None:
                trimmed_ws.append(t)
        result = trimmed_ws

    # 2. Trim punctuation
    if trim_punctuation:
        trimmed_pu: list[RecognizedSpan] = []
        for s in result:
            t = _trim_pu(s, text)
            if t is not None:
                trimmed_pu.append(t)
        result = trimmed_pu

    # 3. Deduplicate
    if deduplicate:
        result = _dedup(result)

    # 4. Resolve overlaps
    result = _resolve(result)

    # 5. Merge adjacent (opt-in)
    if merge_adjacent_cfg is not None:
        result = _merge(result, text, **merge_adjacent_cfg)  # type: ignore[arg-type]

    return result
