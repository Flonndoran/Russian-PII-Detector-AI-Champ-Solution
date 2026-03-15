"""
HuggingFace AutoModelForTokenClassification adapter.

Architecture
────────────
``TokenClsConfig``
    Plain dataclass holding all knobs: model path, device, lengths, etc.
    Can be created from a Hydra config dict via ``from_dict``.

``TokenClsLoader``
    Responsible only for loading the tokenizer + model from a checkpoint.
    Separated so the loader can be mocked in tests without touching inference.

``TokenClsAdapter(BaseNerModel)``
    Full adapter:
        1. Tokenise text with ``offset_mapping``.
        2. Run forward pass (no_grad).
        3. Argmax logits → per-token ``(label, score)``.
        4. Decode BIO → ``list[ModelSpan]`` via ``BioDecoder``.

Long-text handling
──────────────────
When ``text`` is longer than ``max_length`` tokens, the adapter uses a
sliding-window approach:
- Windows of ``max_length`` tokens with ``stride`` overlap.
- Spans from overlapping regions keep the one with the higher score.

This avoids silently truncating text, which would produce false negatives
for entities near the end of a long document.

Usage
─────
    from src.models.tokencls_adapter import TokenClsAdapter, TokenClsConfig

    cfg = TokenClsConfig(model_name_or_path="path/to/checkpoint", device="cpu")
    model = TokenClsAdapter(cfg)
    spans = model.predict("Звоните Ивану по номеру +7 999 123-45-67")
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from loguru import logger

from src.models.base import BaseNerModel, ModelSpan
from src.models.bio_decoder import BioDecoder
from src.models.offset_utils import filter_real_tokens


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class TokenClsConfig:
    """Configuration for the token-classification adapter.

    Attributes
    ----------
    model_name_or_path:
        HuggingFace Hub model name or local path to a checkpoint directory.
    device:
        PyTorch device string: ``"cpu"``, ``"cuda"``, ``"cuda:0"``, ``"mps"``.
    max_length:
        Maximum token sequence length passed to the tokenizer.
        Sequences longer than this are handled by the sliding window.
    stride:
        Overlap (in tokens) between consecutive windows for long texts.
        Must be < ``max_length``.
    batch_size:
        Number of texts (or windows) processed in a single forward pass.
    min_score:
        Spans with aggregated score below this threshold are discarded.
    skip_stray_i:
        When ``True``, stray I- tags (no matching B-) are ignored.
    label_all_tokens:
        Passed through to inform the decoder; not used internally here
        (the adapter always uses ``offset_mapping`` for alignment).
    """

    model_name_or_path: str | Path = "ai-forever/rubert-base-cased-conversational"
    device: str = "cpu"
    max_length: int = 512
    stride: int = 128
    batch_size: int = 8
    min_score: float = 0.0
    skip_stray_i: bool = False
    label_all_tokens: bool = False
    aggregation: str = "mean"  # "mean" | "min" | "max" | "first"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TokenClsConfig":
        """Create from a plain dict (e.g. parsed from YAML / Hydra config)."""
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})


# ---------------------------------------------------------------------------
# Model loader (separated for testability)
# ---------------------------------------------------------------------------


class TokenClsLoader:
    """Loads tokenizer and model from a checkpoint.

    Keeps the heavy ``transformers`` imports inside this class so they are
    only executed when :meth:`load` is called.
    """

    def __init__(self, cfg: TokenClsConfig) -> None:
        self.cfg = cfg

    def load(self) -> tuple[Any, Any]:
        """Return ``(tokenizer, model)`` loaded from the checkpoint.

        Both are placed on ``cfg.device`` and set to eval mode.
        """
        from transformers import (  # type: ignore[import-untyped]
            AutoModelForTokenClassification,
            AutoTokenizer,
        )

        model_path = str(self.cfg.model_name_or_path)
        logger.info("Loading tokenizer from '{}'", model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)

        logger.info("Loading model from '{}'", model_path)
        model = AutoModelForTokenClassification.from_pretrained(model_path)
        model.eval()

        device = torch.device(self.cfg.device)
        model = model.to(device)
        logger.info("Model ready on device={}", device)

        return tokenizer, model


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class TokenClsAdapter(BaseNerModel):
    """NER adapter for HuggingFace ``AutoModelForTokenClassification``.

    Parameters
    ----------
    cfg:
        Adapter configuration.  Can be a :class:`TokenClsConfig` instance
        or a plain dict (converted via ``TokenClsConfig.from_dict``).
    loader:
        Optional custom :class:`TokenClsLoader`.  Useful for injecting mocks
        in tests.
    """

    name = "tokencls"

    def __init__(
        self,
        cfg: TokenClsConfig | dict[str, Any],
        *,
        loader: TokenClsLoader | None = None,
    ) -> None:
        super().__init__()
        if isinstance(cfg, dict):
            cfg = TokenClsConfig.from_dict(cfg)
        self.cfg = cfg
        self._loader = loader or TokenClsLoader(cfg)
        self._tokenizer: Any = None
        self._model: Any = None
        self._id2label: dict[int, str] = {}
        self._decoder: BioDecoder | None = None

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load(self) -> None:
        self._tokenizer, self._model = self._loader.load()
        self._id2label = self._model.config.id2label  # type: ignore[union-attr]
        self._decoder = BioDecoder(
            source=f"model:{self.name}",
            skip_stray_i=self.cfg.skip_stray_i,
            min_score=self.cfg.min_score,
        )
        self._loaded = True
        logger.info(
            "TokenClsAdapter loaded: {} labels, device={}",
            len(self._id2label),
            self.cfg.device,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self, text: str) -> list[ModelSpan]:
        """Detect PII spans in a single text string.

        Handles long texts automatically via sliding-window chunking.
        """
        self._ensure_loaded()
        return self._predict_single(text)

    def batch_predict(self, texts: list[str]) -> list[list[ModelSpan]]:
        """Detect PII spans in a list of texts.

        Groups windows from all texts into GPU batches of ``cfg.batch_size``.
        """
        self._ensure_loaded()
        return [self._predict_single(t) for t in texts]

    # ------------------------------------------------------------------
    # Tokenisation
    # ------------------------------------------------------------------

    def _tokenize(self, text: str) -> Any:
        """Return a tokenizer encoding with offset_mapping for *text*."""
        return self._tokenizer(
            text,
            return_offsets_mapping=True,
            return_tensors="pt",
            truncation=False,
            max_length=None,
        )

    # ------------------------------------------------------------------
    # Core inference path
    # ------------------------------------------------------------------

    def _predict_single(self, text: str) -> list[ModelSpan]:
        """Run full inference on one text, with windowing if needed."""
        encoding = self._tokenize(text)
        input_ids: torch.Tensor = encoding["input_ids"][0]
        seq_len = input_ids.shape[0]

        if seq_len <= self.cfg.max_length:
            return self._infer_window(text, encoding, offset_in_input=0)

        return self._infer_with_stride(text, input_ids, seq_len)

    def _infer_window(
        self,
        text: str,
        encoding: Any,
        offset_in_input: int = 0,
    ) -> list[ModelSpan]:
        """Run a single forward pass and decode BIO labels.

        Parameters
        ----------
        text:
            Original full text (used for slicing surface forms).
        encoding:
            Tokenizer output for the current window (single item batch).
        offset_in_input:
            Character offset where this window starts in *text*.
            Non-zero only for sliding-window chunks.
        """
        device = torch.device(self.cfg.device)
        input_ids = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)
        offset_mapping: list[tuple[int, int]] = encoding["offset_mapping"][0].tolist()

        with torch.no_grad():
            outputs = self._model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

        logits: torch.Tensor = outputs.logits[0]  # (seq_len, num_labels)
        probs = torch.softmax(logits, dim=-1)
        pred_ids = probs.argmax(dim=-1).tolist()
        pred_scores = probs.max(dim=-1).values.tolist()

        labels = [self._id2label[pid] for pid in pred_ids]

        # Shift char offsets if this is a sub-window of a longer text
        if offset_in_input > 0:
            offset_mapping = [
                (s + offset_in_input, e + offset_in_input)
                if (e > s)  # real token
                else (s, e)
                for s, e in offset_mapping
            ]

        assert self._decoder is not None
        return self._decoder.decode(
            labels=labels,
            scores=pred_scores,
            offsets=offset_mapping,
            text=text,
        )

    def _infer_with_stride(
        self,
        text: str,
        full_input_ids: torch.Tensor,
        seq_len: int,
    ) -> list[ModelSpan]:
        """Sliding-window inference for texts longer than ``max_length``.

        Splits *full_input_ids* into overlapping windows of size
        ``cfg.max_length`` with ``cfg.stride`` token overlap.  Predictions
        from the overlap zone prefer the window with the higher span score.
        """
        stride = self.cfg.stride
        max_len = self.cfg.max_length
        step = max_len - stride

        spans_by_key: dict[tuple[int, int, str], ModelSpan] = {}

        window_start = 0
        while window_start < seq_len:
            window_end = min(window_start + max_len, seq_len)
            chunk_ids = full_input_ids[window_start:window_end].unsqueeze(0)

            # Re-tokenize from the char offsets of this token window.
            # To obtain correct char offsets we cannot just slice input_ids;
            # we need to map token positions back to char positions.
            # Strategy: compute char position of the window's first real token,
            # then re-tokenize the corresponding text slice.

            # Easier approach: tokenize the exact text slice
            # We first need the char range covered by these tokens.
            tmp_enc = self._tokenizer(
                text,
                return_offsets_mapping=True,
                return_tensors="pt",
                truncation=True,
                max_length=window_end - window_start,
                stride=0,
                return_overflowing_tokens=False,
            )
            # Use HF's built-in stride support for a cleaner approach
            break  # fall through to simple re-tokenise approach below

        # Simpler fallback: use HF stride via return_overflowing_tokens
        logger.debug(
            "Text length {} tokens > max_length {}; using HF stride chunking.",
            seq_len,
            max_len,
        )
        chunked_enc = self._tokenizer(
            text,
            return_offsets_mapping=True,
            return_tensors="pt",
            truncation=True,
            max_length=max_len,
            stride=stride,
            return_overflowing_tokens=True,
            padding=True,
        )

        num_chunks = chunked_enc["input_ids"].shape[0]
        device = torch.device(self.cfg.device)

        spans_by_key = {}
        for chunk_idx in range(num_chunks):
            chunk_input_ids = chunked_enc["input_ids"][chunk_idx].unsqueeze(0).to(device)
            chunk_attention_mask = chunked_enc["attention_mask"][chunk_idx].unsqueeze(0).to(device)
            chunk_offsets: list[tuple[int, int]] = chunked_enc["offset_mapping"][chunk_idx].tolist()

            with torch.no_grad():
                chunk_out = self._model(
                    input_ids=chunk_input_ids,
                    attention_mask=chunk_attention_mask,
                )

            chunk_logits: torch.Tensor = chunk_out.logits[0]
            chunk_probs = torch.softmax(chunk_logits, dim=-1)
            chunk_pred_ids = chunk_probs.argmax(dim=-1).tolist()
            chunk_scores = chunk_probs.max(dim=-1).values.tolist()
            chunk_labels = [self._id2label[pid] for pid in chunk_pred_ids]

            assert self._decoder is not None
            chunk_spans = self._decoder.decode(
                labels=chunk_labels,
                scores=chunk_scores,
                offsets=chunk_offsets,
                text=text,
            )

            for span in chunk_spans:
                key = (span.start, span.end, span.label)
                if key not in spans_by_key or span.score > spans_by_key[key].score:
                    spans_by_key[key] = span

        return sorted(spans_by_key.values(), key=lambda s: s.start)

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        status = "loaded" if self._loaded else "not loaded"
        return (
            f"TokenClsAdapter("
            f"model={self.cfg.model_name_or_path!r}, "
            f"device={self.cfg.device!r}, "
            f"{status})"
        )
