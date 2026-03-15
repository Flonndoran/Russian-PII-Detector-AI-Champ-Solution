"""Text processing utilities shared across detectors and pipeline."""

from __future__ import annotations

import unicodedata


def normalize_text(text: str) -> str:
    """NFC-normalise unicode and collapse non-breaking spaces."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00a0", " ").replace("\u2009", " ")
    return text


def char_to_token_offsets(
    text: str,
    token_offsets: list[tuple[int, int]],
) -> dict[int, int]:
    """Build a mapping from character offset → token index.

    token_offsets: list of (char_start, char_end) from a fast tokeniser.
    Returns dict[char_offset -> token_idx] for every character in the text.
    """
    mapping: dict[int, int] = {}
    for token_idx, (start, end) in enumerate(token_offsets):
        for char_idx in range(start, end):
            mapping[char_idx] = token_idx
    return mapping


def align_labels_to_tokens(
    char_spans: list[tuple[int, int, str]],
    token_offsets: list[tuple[int, int]],
    default_label: str = "O",
) -> list[str]:
    """Convert character-level BIO spans to per-token labels.

    char_spans: [(char_start, char_end, category), ...]
    token_offsets: [(tok_char_start, tok_char_end), ...] from fast tokeniser
    Returns list of BIO labels aligned to tokens.
    """
    labels = [default_label] * len(token_offsets)

    for span_start, span_end, category in char_spans:
        first_token = True
        for tok_idx, (tok_start, tok_end) in enumerate(token_offsets):
            if tok_start is None or tok_end is None:
                continue
            if tok_end <= span_start or tok_start >= span_end:
                continue
            prefix = "B-" if first_token else "I-"
            labels[tok_idx] = f"{prefix}{category}"
            first_token = False

    return labels


def resolve_overlaps(
    spans: list[tuple[int, int, str]],
    *,
    strategy: str = "longest",
) -> list[tuple[int, int, str]]:
    """Remove overlapping spans, keeping the preferred one.

    strategy:
        "longest" — keep the span with the greatest length
        "first"   — keep the span that starts earlier
    """
    sorted_spans = sorted(spans, key=lambda s: (s[0], -(s[1] - s[0])))
    result: list[tuple[int, int, str]] = []
    last_end = -1

    for span in sorted_spans:
        start, end, category = span
        if start >= last_end:
            result.append(span)
            last_end = end
        elif strategy == "longest":
            if result and (end - start) > (result[-1][1] - result[-1][0]):
                result[-1] = span
                last_end = end

    return result


def truncate_text(text: str, max_chars: int, ellipsis: str = "…") -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - len(ellipsis)] + ellipsis
