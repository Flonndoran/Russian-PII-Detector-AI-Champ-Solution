"""
BIO-tag sequence → ``ModelSpan`` list decoder.

Responsibilities
────────────────
- Consume per-token ``(label, score, char_offset)`` triples produced by
  ``TokenClsAdapter`` after the forward pass + argmax.
- Merge consecutive B-/I- tokens into contiguous character-level spans.
- Return ``list[ModelSpan]`` with correct offsets, aggregated score, and
  surface text sliced from the original string.

BIO scheme
──────────
    B-<LABEL>   — begin a new entity of type LABEL
    I-<LABEL>   — continue the current entity (same LABEL expected)
    O           — outside any entity; closes the current span

Edge cases handled
──────────────────
- Stray I- tag with no matching B-: treated as a new B- (liberal decoding).
- I- tag with different label than current: closes old span, starts new.
- Consecutive B- tags (no I- in between): each is its own entity.
- Zero-length char spans are discarded (can arise from (0,0) offsets that
  slipped through filtering).

Score aggregation
─────────────────
The span score is the **mean** of all constituent token scores.  Callers
that need a different strategy (e.g. min, geometric mean) can subclass
``BioDecoder`` and override ``_aggregate_scores``.

Usage
─────
    from src.models.bio_decoder import BioDecoder

    decoder = BioDecoder(source="model:tokencls")
    spans = decoder.decode(
        labels    = ["O", "B-PHONE", "I-PHONE", "O"],
        scores    = [0.99, 0.95, 0.92, 0.98],
        offsets   = [(0,1), (2,5), (5,9), (9,10)],
        text      = "Тел +749...",
    )
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Callable, Sequence

from loguru import logger

from src.models.base import ModelSpan
from src.models.offset_utils import TokenOffset, is_real_token


# ---------------------------------------------------------------------------
# Internal accumulator
# ---------------------------------------------------------------------------


@dataclass
class _Accumulator:
    """Working memory while building a single entity span."""

    label: str
    char_start: int
    char_end: int
    scores: list[float] = field(default_factory=list)

    def extend(self, char_end: int, score: float) -> None:
        self.char_end = char_end
        self.scores.append(score)

    def is_empty(self) -> bool:
        return self.char_start >= self.char_end


# ---------------------------------------------------------------------------
# BioDecoder
# ---------------------------------------------------------------------------


class BioDecoder:
    """Convert a sequence of BIO token labels into character-level spans.

    Parameters
    ----------
    source:
        Value placed into ``ModelSpan.source`` for all produced spans.
    score_aggregator:
        A callable ``(scores: list[float]) -> float``.
        Defaults to ``statistics.mean``.
    skip_stray_i:
        When ``True``, a stray I- tag (no prior B- with matching label)
        is silently ignored instead of being treated as a new B-.
    min_score:
        Spans whose aggregated score is below this threshold are discarded.
    """

    def __init__(
        self,
        *,
        source: str = "model",
        score_aggregator: Callable[[list[float]], float] | None = None,
        skip_stray_i: bool = False,
        min_score: float = 0.0,
    ) -> None:
        self.source = source
        self._aggregate = score_aggregator or statistics.mean
        self.skip_stray_i = skip_stray_i
        self.min_score = min_score

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def decode(
        self,
        labels: Sequence[str],
        scores: Sequence[float],
        offsets: Sequence[TokenOffset],
        text: str,
        *,
        only_real_tokens: bool = True,
    ) -> list[ModelSpan]:
        """Decode BIO sequence into spans.

        Parameters
        ----------
        labels:
            Per-token label strings (e.g. ``"B-PHONE"``, ``"I-PHONE"``, ``"O"``).
        scores:
            Per-token confidence values (softmax probability of the chosen label).
        offsets:
            Per-token ``(char_start, char_end)`` from the tokenizer's offset_mapping.
            Must have the same length as *labels* and *scores*.
        text:
            Original text string used to slice surface forms.
        only_real_tokens:
            When ``True`` (default), tokens where
            ``offsets[i][0] == offsets[i][1]`` are skipped before decoding.
            Set ``False`` only when offsets have already been pre-filtered.

        Returns
        -------
        list[ModelSpan]
            Spans sorted by ``start`` offset.  Overlapping spans are not
            produced by BIO decoding; no post-processing is applied here.
        """
        if not (len(labels) == len(scores) == len(offsets)):
            raise ValueError(
                f"labels ({len(labels)}), scores ({len(scores)}), "
                f"offsets ({len(offsets)}) must have the same length."
            )

        spans: list[ModelSpan] = []
        acc: _Accumulator | None = None

        for tok_label, tok_score, tok_offset in zip(labels, scores, offsets):
            # Skip special/padding tokens
            if only_real_tokens and not is_real_token(tok_offset):
                continue

            char_start, char_end = tok_offset

            prefix, sep, body = tok_label.partition("-")

            if prefix == "O":
                if acc is not None:
                    span = self._build_span(acc, text)
                    if span is not None:
                        spans.append(span)
                    acc = None

            elif prefix == "B":
                if acc is not None:
                    span = self._build_span(acc, text)
                    if span is not None:
                        spans.append(span)
                acc = _Accumulator(
                    label=body,
                    char_start=char_start,
                    char_end=char_end,
                    scores=[tok_score],
                )

            elif prefix == "I":
                if acc is not None and acc.label == body:
                    acc.extend(char_end, tok_score)
                else:
                    # Stray I- or label mismatch
                    if acc is not None:
                        span = self._build_span(acc, text)
                        if span is not None:
                            spans.append(span)

                    if self.skip_stray_i:
                        logger.debug(
                            "Stray I-{} at {}:{} — skipped (skip_stray_i=True)",
                            body,
                            char_start,
                            char_end,
                        )
                        acc = None
                    else:
                        logger.debug(
                            "Stray I-{} at {}:{} — treating as B-",
                            body,
                            char_start,
                            char_end,
                        )
                        acc = _Accumulator(
                            label=body,
                            char_start=char_start,
                            char_end=char_end,
                            scores=[tok_score],
                        )
            else:
                # Unknown prefix: treat as O
                logger.warning("Unknown BIO prefix '{}' in label '{}' — treated as O", prefix, tok_label)
                if acc is not None:
                    span = self._build_span(acc, text)
                    if span is not None:
                        spans.append(span)
                    acc = None

        # Flush trailing accumulator
        if acc is not None:
            span = self._build_span(acc, text)
            if span is not None:
                spans.append(span)

        return spans

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _aggregate_scores(self, scores: list[float]) -> float:
        return self._aggregate(scores)

    def _build_span(self, acc: _Accumulator, text: str) -> ModelSpan | None:
        if acc.is_empty():
            logger.debug("Discarding zero-length span for label '{}'", acc.label)
            return None

        span_text = text[acc.char_start : acc.char_end]
        agg_score = self._aggregate_scores(acc.scores)

        if agg_score < self.min_score:
            logger.debug(
                "Discarding span '{}' — score {:.3f} < min_score {:.3f}",
                span_text,
                agg_score,
                self.min_score,
            )
            return None

        return ModelSpan(
            start=acc.char_start,
            end=acc.char_end,
            label=acc.label,
            score=agg_score,
            text=span_text,
            source=self.source,
        )


# ---------------------------------------------------------------------------
# Module-level convenience function
# ---------------------------------------------------------------------------


def decode_bio_tags(
    labels: Sequence[str],
    scores: Sequence[float],
    offsets: Sequence[TokenOffset],
    text: str,
    *,
    source: str = "model",
    skip_stray_i: bool = False,
    min_score: float = 0.0,
) -> list[ModelSpan]:
    """Functional wrapper around :class:`BioDecoder`.

    Creates a temporary decoder instance and returns the result of
    :meth:`BioDecoder.decode`.  Suitable for one-off calls; prefer
    reusing a ``BioDecoder`` instance in loops.
    """
    decoder = BioDecoder(
        source=source,
        skip_stray_i=skip_stray_i,
        min_score=min_score,
    )
    return decoder.decode(labels, scores, offsets, text)
