"""
Character-offset alignment utilities for HuggingFace fast tokenizers.

HuggingFace fast tokenizers return an ``offset_mapping`` — a list of
``(char_start, char_end)`` pairs, one per token.  Special tokens
([CLS], [SEP], padding) are conventionally represented as ``(0, 0)``.

The functions here isolate all offset-related arithmetic so the BIO decoder
and adapter code stay clean of this book-keeping.

Key invariant
─────────────
A token at position ``i`` is a **real** (non-special) token when:
    ``offset_mapping[i][0] != offset_mapping[i][1]``

This covers both ``(0, 0)`` from special tokens and any hypothetical
zero-length tokens (which should not appear in practice for real text).

Usage
─────
    from src.models.offset_utils import (
        filter_real_tokens,
        token_span_to_char_span,
        is_word_start,
    )

    offsets = tokenizer(text, return_offsets_mapping=True).offset_mapping
    real = filter_real_tokens(offsets)
    char_start, char_end = token_span_to_char_span(real, tok_i=2, tok_j=5)
"""

from __future__ import annotations

from typing import Sequence


# Type alias: a single (char_start, char_end) pair from offset_mapping
TokenOffset = tuple[int, int]


# ---------------------------------------------------------------------------
# Token filtering
# ---------------------------------------------------------------------------


def is_real_token(offset: TokenOffset) -> bool:
    """Return ``True`` if *offset* belongs to a real (non-special) token.

    Special tokens ([CLS], [SEP], padding) have ``offset == (0, 0)``.
    Real tokens always satisfy ``char_end > char_start``.
    """
    return offset[1] > offset[0]


def filter_real_tokens(
    offset_mapping: Sequence[TokenOffset],
) -> list[tuple[int, TokenOffset]]:
    """Return ``[(token_idx, (char_start, char_end)), ...]`` for real tokens.

    Parameters
    ----------
    offset_mapping:
        Full offset_mapping from a HF tokenizer encoding, length = seq_len.

    Returns
    -------
    list[tuple[int, TokenOffset]]
        Pairs of ``(original_token_index, char_offset)`` for every token
        that is NOT a special token.  Index refers to position in the
        original ``offset_mapping`` list.
    """
    return [
        (idx, offset)
        for idx, offset in enumerate(offset_mapping)
        if is_real_token(offset)
    ]


def real_token_indices(offset_mapping: Sequence[TokenOffset]) -> list[int]:
    """Return the indices (in the full token list) of real tokens."""
    return [idx for idx, off in enumerate(offset_mapping) if is_real_token(off)]


# ---------------------------------------------------------------------------
# Char-span reconstruction
# ---------------------------------------------------------------------------


def token_span_to_char_span(
    offsets: Sequence[TokenOffset],
    tok_start: int,
    tok_end_exclusive: int,
) -> tuple[int, int]:
    """Convert a token-index range to a character-offset span.

    Parameters
    ----------
    offsets:
        Offset mapping (full or filtered — just the real tokens).
    tok_start:
        Index of the first token in the span (inclusive).
    tok_end_exclusive:
        Index of the token AFTER the last token in the span (exclusive).

    Returns
    -------
    tuple[int, int]
        ``(char_start, char_end)`` where
        ``char_start = offsets[tok_start][0]``
        ``char_end   = offsets[tok_end_exclusive - 1][1]``

    Raises
    ------
    ValueError
        When the token range is invalid or the slice is empty.
    """
    if tok_start >= tok_end_exclusive:
        raise ValueError(
            f"tok_start ({tok_start}) must be < tok_end_exclusive ({tok_end_exclusive})"
        )
    if tok_end_exclusive > len(offsets):
        raise ValueError(
            f"tok_end_exclusive ({tok_end_exclusive}) > len(offsets) ({len(offsets)})"
        )
    char_start = offsets[tok_start][0]
    char_end = offsets[tok_end_exclusive - 1][1]
    return (char_start, char_end)


# ---------------------------------------------------------------------------
# Word-boundary detection
# ---------------------------------------------------------------------------


def is_word_start(
    token_idx: int,
    offset_mapping: Sequence[TokenOffset],
    word_ids: Sequence[int | None] | None = None,
) -> bool:
    """Return ``True`` when the token at *token_idx* starts a new word.

    Uses ``word_ids`` from the tokenizer encoding when available (preferred).
    Falls back to comparing char offsets with the previous token.

    Parameters
    ----------
    token_idx:
        Position in the full token sequence (including special tokens).
    offset_mapping:
        Full offset_mapping from the tokenizer.
    word_ids:
        Optional ``encoding.word_ids()`` list.  When provided, a new word
        starts whenever ``word_ids[token_idx] != word_ids[token_idx - 1]``.

    Returns
    -------
    bool
        ``True`` when this token begins a new word.
    """
    if not is_real_token(offset_mapping[token_idx]):
        return False

    if word_ids is not None:
        if token_idx == 0:
            return True
        return word_ids[token_idx] != word_ids[token_idx - 1]

    # Fallback: first real token or gap between consecutive offsets
    if token_idx == 0:
        return True
    prev = offset_mapping[token_idx - 1]
    curr = offset_mapping[token_idx]
    if not is_real_token(prev):
        return True
    # Tokens are adjacent if prev.end == curr.start (sub-word) or if there's
    # a gap (next word).  A gap means this is a word start.
    return prev[1] < curr[0]


# ---------------------------------------------------------------------------
# Batch utilities
# ---------------------------------------------------------------------------


def batch_offsets_to_char_spans(
    batch_offsets: list[list[TokenOffset]],
    batch_token_spans: list[list[tuple[int, int]]],
) -> list[list[tuple[int, int]]]:
    """Vectorised conversion for a batch of documents.

    Parameters
    ----------
    batch_offsets:
        List of per-document offset_mappings.
    batch_token_spans:
        For each document, a list of ``(tok_start, tok_end_exclusive)`` pairs.

    Returns
    -------
    list[list[tuple[int, int]]]
        For each document, a list of ``(char_start, char_end)`` spans.
    """
    result: list[list[tuple[int, int]]] = []
    for offsets, spans in zip(batch_offsets, batch_token_spans):
        char_spans = [
            token_span_to_char_span(offsets, s, e)
            for s, e in spans
        ]
        result.append(char_spans)
    return result


# ---------------------------------------------------------------------------
# Alignment sanity check
# ---------------------------------------------------------------------------


def verify_char_span(text: str, char_start: int, char_end: int) -> bool:
    """Return ``True`` when the char span is valid for *text*."""
    return 0 <= char_start < char_end <= len(text)
