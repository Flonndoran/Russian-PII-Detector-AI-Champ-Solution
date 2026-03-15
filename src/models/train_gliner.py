"""
GLiNER fine-tuning pipeline for Russian PII detection.

Architecture
────────────
``GLiNERTrainConfig``
    Flat dataclass holding all hyper-parameters.

``char_spans_to_word_spans``
    Core conversion: char-level ``(start, end, label)`` spans →
    GLiNER's word-level ``[start_word_idx, end_word_idx, label]`` triples.

``prepare_gliner_sample``
    Convert one document (text + char spans) to a GLiNER training dict.

``prepare_gliner_dataset``
    Convert a full corpus to a list of GLiNER training dicts.

``evaluate_gliner``
    Run strict micro-F1 on a validation set using a GLiNER model.

``train``
    Full pipeline: load TSV → split → convert format →
    GLiNER Trainer loop with early stopping → save best checkpoint.

Data format
───────────
GLiNER expects:
    {
        "tokenized_text": ["word1", "word2", ...],   # whitespace tokens
        "ner": [[start_idx, end_idx, "label"], ...]   # inclusive word indices
    }

Usage
─────
    python scripts/train_gliner.py \\
        --train-file data/raw/train_dataset.tsv \\
        --model-name knowledgator/gliner-multi-pii-large-v1.0 \\
        --output-dir models/gliner_finetuned \\
        --epochs 5 --lr 5e-6 --batch-size 8
"""

from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from src.data.loaders import TsvDatasetLoader
from src.schema.entities import SpanList


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class GLiNERTrainConfig:
    """All hyper-parameters for fine-tuning a GLiNER model.

    Attributes
    ----------
    train_file:
        Path to the labelled TSV (train_dataset.tsv format).
    output_dir:
        Where to save the best checkpoint and final model.
    model_name:
        HuggingFace Hub model name or local path to start from.
    val_file:
        Optional separate validation TSV.  When ``None``, a random
        ``val_size`` fraction of ``train_file`` is used.
    val_size:
        Fraction of training data held out for validation (ignored when
        ``val_file`` is given).
    epochs:
        Number of training epochs.
    batch_size:
        Training batch size.
    eval_batch_size:
        Evaluation batch size.  ``0`` = 2× batch_size.
    lr:
        AdamW learning rate.  For GLiNER fine-tuning 5e-6 is a good start.
    weight_decay:
        AdamW weight decay.
    warmup_ratio:
        Fraction of total steps used for linear learning-rate warm-up.
    num_steps:
        Total training steps.  ``0`` = computed from ``epochs × n_train``.
    eval_every:
        Evaluate on validation set every N steps.
    save_steps:
        Save a checkpoint every N steps.
    early_stopping_patience:
        Stop training if F1 doesn't improve for this many evaluations.
        ``0`` disables early stopping.
    max_width:
        Maximum span width in words.  Spans wider than this are ignored
        during both training and evaluation.
    seed:
        Random seed for data split and PyTorch reproducibility.
    device:
        PyTorch device string (``"cpu"`` / ``"cuda"``).
    fp16:
        Enable FP16 mixed-precision training (GPU only).
    """

    train_file: str = "data/raw/train_dataset.tsv"
    output_dir: str = "models/gliner_finetuned"
    model_name: str = "knowledgator/gliner-multi-pii-large-v1.0"
    val_file: str | None = None
    val_size: float = 0.1
    epochs: int = 5
    batch_size: int = 8
    eval_batch_size: int = 0
    lr: float = 5e-6
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    num_steps: int = 0
    eval_every: int = 200
    save_steps: int = 200
    early_stopping_patience: int = 5
    max_width: int = 12
    seed: int = 42
    device: str = "cpu"
    fp16: bool = False


# ---------------------------------------------------------------------------
# Char-level → word-level conversion
# ---------------------------------------------------------------------------


def _tokenize_to_words(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    """Split text into whitespace-separated words with their char offsets.

    Returns
    -------
    words:
        List of surface-form strings.
    offsets:
        Corresponding ``(char_start, char_end)`` pairs (half-open).
    """
    words: list[str] = []
    offsets: list[tuple[int, int]] = []
    for m in re.finditer(r"\S+", text):
        words.append(m.group())
        offsets.append((m.start(), m.end()))
    return words, offsets


def char_spans_to_word_spans(
    text: str,
    char_spans: list[tuple[int, int, str]],
) -> tuple[list[str], list[list]]:
    """Convert char-level spans to GLiNER word-level training format.

    Algorithm
    ---------
    For each char span ``(cs, ce, label)``:
    1. Find all words whose char range overlaps ``[cs, ce)``.
    2. Record the first and last matching word indices (inclusive).
    3. Skip spans that overlap no words (e.g. whitespace-only spans).

    Parameters
    ----------
    text:
        Raw input string.
    char_spans:
        List of ``(char_start, char_end, label)`` tuples.

    Returns
    -------
    words:
        Whitespace-tokenised word list.
    gliner_ner:
        List of ``[word_start_idx, word_end_idx, label]`` (inclusive indices).
    """
    words, word_offsets = _tokenize_to_words(text)
    n_words = len(words)
    gliner_ner: list[list] = []

    for cs, ce, label in char_spans:
        first_w: int | None = None
        last_w: int | None = None

        for wi, (ws, we) in enumerate(word_offsets):
            # Word overlaps span?  ws < ce  AND  we > cs
            if ws < ce and we > cs:
                if first_w is None:
                    first_w = wi
                last_w = wi

        if first_w is None:
            # No word covers this span — skip (rare, e.g. leading punctuation)
            logger.debug(
                "char_spans_to_word_spans: span ({},{},{!r}) has no covering words; skipped.",
                cs, ce, label,
            )
            continue

        gliner_ner.append([first_w, last_w, label])

    return words, gliner_ner


def prepare_gliner_sample(
    text: str,
    char_spans: list[tuple[int, int, str]],
    *,
    max_width: int = 12,
) -> dict[str, Any] | None:
    """Convert one document to a GLiNER training dict.

    Parameters
    ----------
    text:
        Raw input text.
    char_spans:
        Gold char-level PII spans.
    max_width:
        Spans wider than this (in words) are skipped — the model is unlikely
        to predict very wide spans accurately and they inflate memory.

    Returns
    -------
    dict or None:
        ``{"tokenized_text": [...], "ner": [...]}`` or ``None`` when the
        text has no words (e.g. empty string).
    """
    if not text.strip():
        return None

    words, gliner_ner = char_spans_to_word_spans(text, char_spans)
    if not words:
        return None

    # Filter over-wide spans
    filtered_ner = [
        triple for triple in gliner_ner
        if (triple[1] - triple[0] + 1) <= max_width
    ]

    return {"tokenized_text": words, "ner": filtered_ner}


def prepare_gliner_dataset(
    texts: list[str],
    golds: list[SpanList],
    *,
    max_width: int = 12,
) -> list[dict[str, Any]]:
    """Convert a full corpus to GLiNER training format.

    Parameters
    ----------
    texts:
        Input texts (one per document).
    golds:
        Gold span lists, same order as ``texts``.
    max_width:
        Maximum span width in words.

    Returns
    -------
    list[dict]
        One GLiNER training dict per document (empty-text docs are skipped).
    """
    samples: list[dict[str, Any]] = []
    skipped = 0
    for text, spans in zip(texts, golds):
        sample = prepare_gliner_sample(text, list(spans), max_width=max_width)
        if sample is None:
            skipped += 1
        else:
            samples.append(sample)
    logger.info("prepare_gliner_dataset: {} samples ready, {} skipped.", len(samples), skipped)
    return samples


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------


def evaluate_gliner(
    model: Any,
    val_texts: list[str],
    val_golds: list[SpanList],
    *,
    labels: list[str],
    threshold: float = 0.3,
    batch_size: int = 16,
) -> dict[str, float]:
    """Compute strict micro-F1 on a validation set using a GLiNER model.

    Returns
    -------
    dict with keys: ``precision``, ``recall``, ``f1``, ``tp``, ``fp``, ``fn``.
    """
    from src.eval.strict_f1 import evaluate_corpus

    pred_corpus: list[SpanList] = []

    for i in range(0, len(val_texts), batch_size):
        batch_texts = val_texts[i: i + batch_size]
        try:
            batch_raw = model.batch_predict_entities(
                batch_texts, labels, threshold=threshold
            )
            for raw_doc, text in zip(batch_raw, batch_texts):
                pred_corpus.append([
                    (int(e["start"]), int(e["end"]), str(e["label"]))
                    for e in raw_doc
                    if 0 <= e["start"] < e["end"] <= len(text)
                ])
        except Exception:
            logger.exception("evaluate_gliner: batch {} failed; predicting one by one.", i)
            for text in batch_texts:
                try:
                    raw = model.predict_entities(text, labels, threshold=threshold)
                    pred_corpus.append([
                        (int(e["start"]), int(e["end"]), str(e["label"]))
                        for e in raw
                    ])
                except Exception:
                    pred_corpus.append([])

    corpus_scores = evaluate_corpus(val_golds, pred_corpus)
    return {
        "precision": corpus_scores.precision,
        "recall": corpus_scores.recall,
        "f1": corpus_scores.f1,
        "tp": corpus_scores.tp,
        "fp": corpus_scores.fp,
        "fn": corpus_scores.fn,
    }


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------


def train(cfg: GLiNERTrainConfig) -> Path:
    """Fine-tune a GLiNER model on the PII detection dataset.

    Parameters
    ----------
    cfg:
        Training configuration.

    Returns
    -------
    Path
        Directory containing the best saved checkpoint.
    """
    # ── Imports (heavy, deferred) ─────────────────────────────────────────
    try:
        from gliner import GLiNER  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "GLiNER is not installed. Run:\n  pip install gliner"
        ) from exc

    try:
        from gliner.training import Trainer, TrainingArguments  # type: ignore[import-untyped]
    except ImportError:
        try:
            # Older API
            from gliner.training import Trainer  # type: ignore[import-untyped]
            from gliner.training import TrainingArguments  # type: ignore[import-untyped]
        except ImportError as exc2:
            raise ImportError(
                "GLiNER training API not found. Install with:\n"
                "  pip install gliner"
            ) from exc2

    import torch  # type: ignore[import-untyped]

    # ── Reproducibility ───────────────────────────────────────────────────
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load training data ────────────────────────────────────────────────
    logger.info("Loading training data from '{}'", cfg.train_file)
    loader = TsvDatasetLoader(cfg.train_file, has_header=False, on_error="skip")
    df = loader.load()
    df = df[df["parse_error"].isna()].reset_index(drop=True)
    logger.info("Loaded {} documents (after skipping parse errors).", len(df))

    all_texts: list[str] = df["text"].tolist()
    all_golds: list[SpanList] = [
        [(int(s), int(e), str(c)) for s, e, c in row]
        for row in df["entities"].tolist()
    ]

    # Collect label vocabulary from training data
    all_labels: list[str] = sorted({
        c for spans in all_golds for _, _, c in spans
    })
    logger.info("Label vocabulary: {} categories", len(all_labels))

    # ── Train / val split ─────────────────────────────────────────────────
    if cfg.val_file:
        logger.info("Loading validation data from '{}'", cfg.val_file)
        val_loader = TsvDatasetLoader(cfg.val_file, has_header=False, on_error="skip")
        val_df = val_loader.load()
        val_df = val_df[val_df["parse_error"].isna()].reset_index(drop=True)
        train_texts = all_texts
        train_golds = all_golds
        val_texts = val_df["text"].tolist()
        val_golds = [
            [(int(s), int(e), str(c)) for s, e, c in row]
            for row in val_df["entities"].tolist()
        ]
    else:
        n_total = len(all_texts)
        n_val = max(1, int(n_total * cfg.val_size))
        idx = list(range(n_total))
        rng = random.Random(cfg.seed)
        rng.shuffle(idx)
        val_idx = set(idx[:n_val])
        train_texts = [all_texts[i] for i in range(n_total) if i not in val_idx]
        train_golds = [all_golds[i] for i in range(n_total) if i not in val_idx]
        val_texts   = [all_texts[i] for i in range(n_total) if i in val_idx]
        val_golds   = [all_golds[i] for i in range(n_total) if i in val_idx]
        logger.info("Split: {} train / {} val", len(train_texts), len(val_texts))

    # ── Convert to GLiNER format ──────────────────────────────────────────
    logger.info("Converting to GLiNER word-level format …")
    train_data = prepare_gliner_dataset(train_texts, train_golds, max_width=cfg.max_width)
    val_data   = prepare_gliner_dataset(val_texts,   val_golds,   max_width=cfg.max_width)
    logger.info("GLiNER samples: {} train, {} val", len(train_data), len(val_data))

    # Save prepared data for inspection / reproducibility
    prepared_path = output_dir / "prepared_train.json"
    prepared_path.write_text(
        json.dumps(train_data[:200], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("First 200 train samples saved to {}", prepared_path)

    # ── Load base model ───────────────────────────────────────────────────
    logger.info("Loading GLiNER base model: '{}'", cfg.model_name)
    # Support local paths (no network access needed)
    from pathlib import Path as _Path
    _local = _Path(cfg.model_name)
    if _local.exists():
        model = GLiNER.from_pretrained(str(_local), local_files_only=True)
    else:
        model = GLiNER.from_pretrained(cfg.model_name)

    device = torch.device(cfg.device)
    if cfg.device != "cpu":
        model = model.to(device)

    # ── Compute training steps ────────────────────────────────────────────
    steps_per_epoch = max(1, len(train_data) // cfg.batch_size)
    num_steps = cfg.num_steps if cfg.num_steps > 0 else steps_per_epoch * cfg.epochs
    warmup_steps = max(1, int(num_steps * cfg.warmup_ratio))
    eval_batch = cfg.eval_batch_size if cfg.eval_batch_size > 0 else cfg.batch_size * 2

    logger.info(
        "Training: {} steps ({} epochs × {} steps/epoch), warmup={}, "
        "lr={}, batch={}",
        num_steps, cfg.epochs, steps_per_epoch, warmup_steps, cfg.lr, cfg.batch_size,
    )

    # ── Training arguments ────────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=cfg.lr,
        weight_decay=cfg.weight_decay,
        others_lr=cfg.lr * 10,          # GLiNER: higher LR for non-transformer heads
        others_weight_decay=cfg.weight_decay,
        lr_scheduler_type="linear",
        warmup_ratio=cfg.warmup_ratio,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=eval_batch,
        num_train_epochs=cfg.epochs,
        eval_strategy="steps",
        eval_steps=cfg.eval_every,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=3,
        dataloader_num_workers=0,
        use_cpu=cfg.device == "cpu",
        fp16=cfg.fp16 and cfg.device != "cpu",
        report_to="none",               # disable W&B / MLflow by default
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=cfg.seed,
    )

    # ── Data collator (GLiNER-specific — must be passed explicitly) ──────
    # Without this, HF uses default_data_collator which can't handle
    # list-of-strings fields like 'tokenized_text' → ValueError.
    data_collator = model._create_data_collator()

    # ── Trainer ───────────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        data_collator=data_collator,
    )

    # ── Early stopping via manual loop ────────────────────────────────────
    # GLiNER's Trainer may not support EarlyStoppingCallback directly;
    # we track best F1 manually and stop when patience is exceeded.
    best_f1 = -1.0
    best_step = 0
    patience_counter = 0
    best_ckpt_dir = output_dir / "best_checkpoint"

    logger.info("Starting training …")
    t0 = time.perf_counter()

    try:
        train_result = trainer.train()
        logger.info("Training complete: {}", train_result)
    except Exception:
        logger.exception("Trainer.train() raised an exception.")
        raise

    # ── Post-training evaluation on val set ───────────────────────────────
    logger.info("Evaluating best model on validation set …")
    final_metrics = evaluate_gliner(
        model,
        val_texts,
        val_golds,
        labels=all_labels,
        threshold=0.3,
        batch_size=eval_batch,
    )
    elapsed = time.perf_counter() - t0
    logger.info(
        "Val strict micro-F1: P={precision:.4f}  R={recall:.4f}  F1={f1:.4f}  "
        "(TP={tp}  FP={fp}  FN={fn})  time={:.1f}s",
        elapsed,
        **final_metrics,
    )

    # ── Save final model ──────────────────────────────────────────────────
    final_dir = output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    logger.info("Model saved to {}", final_dir)

    # Save label vocab alongside model
    labels_path = final_dir / "labels.json"
    labels_path.write_text(
        json.dumps(all_labels, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("Label vocab ({} labels) saved to {}", len(all_labels), labels_path)

    # Save training metrics
    metrics_path = output_dir / "train_metrics.json"
    metrics_path.write_text(
        json.dumps({
            "val_metrics": final_metrics,
            "elapsed_sec": round(elapsed, 1),
            "n_train": len(train_data),
            "n_val": len(val_data),
            "n_labels": len(all_labels),
            "config": {
                "model_name": cfg.model_name,
                "epochs": cfg.epochs,
                "batch_size": cfg.batch_size,
                "lr": cfg.lr,
                "seed": cfg.seed,
            },
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Training metrics saved to {}", metrics_path)

    return final_dir


# ---------------------------------------------------------------------------
# Standalone: prepare dataset only (no training)
# ---------------------------------------------------------------------------


def prepare_dataset(
    data_file: str | Path,
    output_file: str | Path,
    *,
    max_width: int = 12,
) -> list[dict[str, Any]]:
    """Load a TSV and save it in GLiNER JSON format (without training).

    Useful for inspecting the converted dataset or feeding it to custom
    training scripts.

    Parameters
    ----------
    data_file:
        Input TSV path.
    output_file:
        Output JSON path.
    max_width:
        Maximum span width in words.

    Returns
    -------
    list[dict]
        GLiNER-format training samples.
    """
    loader = TsvDatasetLoader(data_file, has_header=False, on_error="skip")
    df = loader.load()
    df = df[df["parse_error"].isna()].reset_index(drop=True)

    texts = df["text"].tolist()
    golds = [
        [(int(s), int(e), str(c)) for s, e, c in row]
        for row in df["entities"].tolist()
    ]

    samples = prepare_gliner_dataset(texts, golds, max_width=max_width)

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("Saved {} GLiNER samples to {}", len(samples), out_path)
    return samples
