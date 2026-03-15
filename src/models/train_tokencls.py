"""
Token-classification training pipeline for Russian PII detection.

Architecture
────────────
``align_labels_to_tokens``
    Core function: converts char-level PII spans into per-token BIO label IDs
    using the tokenizer's ``offset_mapping``.  Handles subwords, special
    tokens, adjacent spans, and boundary-straddling tokens correctly.

``build_bio_label_vocab``
    Builds a deterministic BIO label→id mapping from raw category names
    extracted from the dataset (not from the PiiCategory enum, so it works
    with any labels in the data).

``NerTokenDataset``
    ``torch.utils.data.Dataset`` wrapping a list of ``ProcessedDocument``
    objects.  Each ``__getitem__`` call returns a dict ready for
    ``DataCollatorForTokenClassification``.

``TrainConfig``
    Flat dataclass holding all hyper-parameters so train scripts stay thin.

``compute_ner_metrics``
    ``seqeval``-based metric function compatible with HuggingFace ``Trainer``.

``train``
    Full pipeline: load data → split / k-fold → tokenise → HF Trainer loop
    with EarlyStopping and best-checkpoint saving.

``prepare_dataset``
    Tokenise and align *without* training.  Useful for inspection and tests.

Data format
───────────
The training TSV has columns: text | target | entity
``target`` column: Python repr of ``[(start, end, "Label"), ...]``
Labels are the **raw Russian strings** from the dataset, e.g. ``"ФИО"``,
``"Номер телефона"``.  The BIO vocab is built from these strings.
"""

from __future__ import annotations

import random
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from loguru import logger
from torch.utils.data import Dataset

from src.data.label_mapping import LabelMapping
from src.data.loaders import TsvDatasetLoader
from src.data.preprocess import EntitySpan, Preprocessor, ProcessedDocument


# ---------------------------------------------------------------------------
# Label vocabulary helpers
# ---------------------------------------------------------------------------


def build_bio_label_vocab(category_names: Sequence[str]) -> dict[str, int]:
    """Build a BIO label → ID mapping from raw category name strings.

    The output is deterministic: categories are sorted alphabetically so the
    same set of labels always maps to the same IDs across runs.

    Parameters
    ----------
    category_names:
        Raw category strings (e.g. ``["ФИО", "Номер телефона", ...]``).
        Duplicates are ignored.

    Returns
    -------
    dict[str, int]
        Maps ``"O"`` → 0, ``"B-<cat>"`` → 1, 2, … ``"I-<cat>"`` → …
        in alternating B/I order for each sorted category.
    """
    unique_sorted = sorted(set(category_names))
    label2id: dict[str, int] = {"O": 0}
    idx = 1
    for cat in unique_sorted:
        label2id[f"B-{cat}"] = idx
        idx += 1
        label2id[f"I-{cat}"] = idx
        idx += 1
    return label2id


def id2label_from_vocab(label2id: dict[str, int]) -> dict[int, str]:
    """Invert ``label2id`` to ``id2label``."""
    return {v: k for k, v in label2id.items()}


# ---------------------------------------------------------------------------
# Core alignment: char spans → token BIO labels
# ---------------------------------------------------------------------------


def align_labels_to_tokens(
    spans: list[tuple[int, int, str]],
    offset_mapping: list[tuple[int, int]],
    label2id: dict[str, int],
    *,
    label_all_tokens: bool = False,
    ignore_index: int = -100,
) -> list[int]:
    """Convert char-level PII spans to per-token BIO label IDs.

    Parameters
    ----------
    spans:
        List of ``(char_start, char_end, category)`` PII spans in the text.
    offset_mapping:
        Per-token ``(char_start, char_end)`` from the HF tokenizer.
        Special tokens have ``(0, 0)`` (or any pair where start == end).
    label2id:
        Mapping from BIO label string to integer id.
        Must contain at minimum ``"O"`` and all relevant ``"B-<cat>"``/
        ``"I-<cat>"`` strings.
    label_all_tokens:
        When ``False`` (default), subword continuations (tokens that are NOT
        word-initial within a span) receive ``ignore_index`` so they do NOT
        contribute to the training loss.  This matches the HuggingFace NER
        tutorial recommendation.
        When ``True``, all tokens inside a span receive a B-/I- label.
    ignore_index:
        Value used for positions that should be ignored by the loss function
        (special tokens and, when ``label_all_tokens=False``, non-first
        subwords).  Typically ``-100`` for PyTorch ``CrossEntropyLoss``.

    Returns
    -------
    list[int]
        One integer label per token (same length as ``offset_mapping``).

    Notes
    -----
    Overlap detection uses a **half-open interval** rule:
        token overlaps span  ⟺  tok_start < span_end  AND  tok_end > span_start

    The first token whose char_start falls at or before the span start is
    assigned ``B-<cat>``; subsequent overlapping tokens are ``I-<cat>``.
    Tokens that straddle a span boundary (start before, end inside) are
    counted as part of the span.

    Tokens overlapping *multiple* spans (which should not occur in valid
    non-overlapping data) are assigned to the **first** span by start order.
    """
    # Sort spans by start for O(n) scan; spans must be non-overlapping in
    # valid labelled data, so we just iterate left-to-right.
    sorted_spans: list[tuple[int, int, str]] = sorted(spans, key=lambda s: s[0])

    o_id = label2id.get("O", 0)
    result: list[int] = []
    current_span_idx: int | None = None  # index into sorted_spans
    prev_tok_end: int = -1              # track word boundaries for subword logic

    for tok_start, tok_end in offset_mapping:
        # ------------------------------------------------------------------
        # Special / padding token: char_start == char_end → ignore
        # ------------------------------------------------------------------
        if tok_start == tok_end:
            result.append(ignore_index)
            # Reset span context at special tokens (CLS / SEP boundaries)
            current_span_idx = None
            prev_tok_end = -1
            continue

        # ------------------------------------------------------------------
        # Find the first span that overlaps this token
        # ------------------------------------------------------------------
        matched_idx: int | None = None
        for si, (s_start, s_end, _) in enumerate(sorted_spans):
            # Fast skip: spans are sorted, so once s_start >= tok_end we're done
            if s_start >= tok_end:
                break
            if tok_start < s_end and tok_end > s_start:
                matched_idx = si
                break

        # ------------------------------------------------------------------
        # Assign label
        # ------------------------------------------------------------------
        if matched_idx is None:
            result.append(o_id)
            current_span_idx = None
        else:
            _, _, cat = sorted_spans[matched_idx]
            is_new_span = matched_idx != current_span_idx

            if is_new_span:
                # First token of a new entity → always B-
                bio_label = f"B-{cat}"
                current_span_idx = matched_idx
            else:
                # Continuation of the same entity
                is_word_initial = tok_start > prev_tok_end  # gap ⟹ new word
                if not label_all_tokens and not is_word_initial:
                    # Non-first subword in the same word → ignore_index
                    result.append(ignore_index)
                    prev_tok_end = tok_end
                    continue
                bio_label = f"I-{cat}"

            label_id = label2id.get(bio_label, ignore_index)
            if label_id == ignore_index and bio_label not in label2id:
                logger.warning(
                    "BIO label '{}' not in label2id — position set to ignore_index.",
                    bio_label,
                )
            result.append(label_id)

        prev_tok_end = tok_end

    return result


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------


class NerTokenDataset(Dataset):  # type: ignore[type-arg]
    """Token-classification dataset wrapping ``ProcessedDocument`` objects.

    Each ``__getitem__`` returns a dict with:
        ``input_ids``, ``attention_mask``, ``labels`` — all as ``torch.Tensor``.

    The dict is compatible with ``transformers.DataCollatorForTokenClassification``
    for batching (the collator handles per-sample padding / truncation).

    Parameters
    ----------
    docs:
        List of pre-validated ``ProcessedDocument`` objects.
    tokenizer:
        A HuggingFace fast tokenizer (must support ``return_offsets_mapping``).
    label2id:
        BIO label → integer id mapping (from :func:`build_bio_label_vocab`).
    max_length:
        Maximum tokenised sequence length.  Longer texts are truncated.
        Use 128–256 for most BERT-family models with short-to-medium texts.
    label_all_tokens:
        Passed through to :func:`align_labels_to_tokens`.
    ignore_index:
        Passed through to :func:`align_labels_to_tokens` (default ``-100``).
    """

    def __init__(
        self,
        docs: list[ProcessedDocument],
        tokenizer: Any,
        label2id: dict[str, int],
        max_length: int = 128,
        label_all_tokens: bool = False,
        ignore_index: int = -100,
    ) -> None:
        self.docs = docs
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_length = max_length
        self.label_all_tokens = label_all_tokens
        self.ignore_index = ignore_index
        self._cache: dict[int, dict[str, torch.Tensor]] = {}

    def __len__(self) -> int:
        return len(self.docs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if idx in self._cache:
            return self._cache[idx]

        doc = self.docs[idx]
        encoding = self.tokenizer(
            doc.text,
            return_offsets_mapping=True,
            truncation=True,
            max_length=self.max_length,
            # No padding here — DataCollator handles batch-level padding
        )

        offset_mapping: list[tuple[int, int]] = encoding["offset_mapping"]
        spans: list[tuple[int, int, str]] = [
            (e.start, e.end, e.label) for e in doc.entities
        ]

        labels = align_labels_to_tokens(
            spans=spans,
            offset_mapping=offset_mapping,
            label2id=self.label2id,
            label_all_tokens=self.label_all_tokens,
            ignore_index=self.ignore_index,
        )

        item: dict[str, torch.Tensor] = {
            "input_ids": torch.tensor(encoding["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(encoding["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
        if "token_type_ids" in encoding:
            item["token_type_ids"] = torch.tensor(
                encoding["token_type_ids"], dtype=torch.long
            )

        self._cache[idx] = item
        return item


# ---------------------------------------------------------------------------
# Training configuration
# ---------------------------------------------------------------------------


@dataclass
class TrainConfig:
    """All hyper-parameters for the token-classification training pipeline.

    Attributes
    ----------
    train_file:
        Path to training TSV (columns: text | target [| entity]).
    val_file:
        Optional path to a separate validation TSV.  When ``None``,
        ``val_size`` fraction of the training data is used.
    output_dir:
        Directory for checkpoints and final model.
    model_name:
        HuggingFace model identifier or local path.
    max_length:
        Max token sequence length (after tokenisation).
    batch_size:
        Per-device training batch size.
    eval_batch_size:
        Per-device evaluation batch size (default = 2× train batch size).
    epochs:
        Number of training epochs.
    learning_rate:
        AdamW learning rate.
    weight_decay:
        AdamW weight decay applied to non-bias parameters.
    warmup_ratio:
        Fraction of total steps used for linear warmup.
    val_size:
        Fraction of training data used for validation (ignored when
        ``val_file`` is given or ``n_folds`` > 1).
    seed:
        Random seed for reproducibility (data split + Trainer).
    n_folds:
        Number of cross-validation folds.  ``None`` disables k-fold.
    fold:
        Which fold index (0-based) to train when ``n_folds`` is set.
        ``None`` trains all folds sequentially.
    early_stopping_patience:
        Number of evaluation steps without improvement before stopping.
        ``0`` disables early stopping.
    save_steps:
        Save a checkpoint every N steps.
    eval_steps:
        Run evaluation every N steps.
    fp16:
        Enable mixed-precision (FP16) training.
    label_all_tokens:
        If ``True``, non-first subwords inside an entity span get I- labels
        instead of ``ignore_index``.
    text_col:
        Column name for the text in the TSV.
    entities_col:
        Column name for the entities in the TSV.
    """

    # Data
    train_file: str = "data/raw/train_dataset.tsv"
    val_file: str | None = None
    output_dir: str = "models/tokencls"

    # Model
    model_name: str = "DeepPavlov/rubert-base-cased"
    max_length: int = 128

    # Training
    batch_size: int = 16
    eval_batch_size: int = 0        # 0 → use 2 × batch_size
    epochs: int = 5
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1

    # Splitting
    val_size: float = 0.1
    seed: int = 42

    # K-fold
    n_folds: int | None = None
    fold: int | None = None          # None → train all folds

    # Training loop
    early_stopping_patience: int = 3
    save_steps: int = 100
    eval_steps: int = 100
    fp16: bool = False

    # Dataset
    label_all_tokens: bool = False
    text_col: str = "text"
    entities_col: str = "target"

    def __post_init__(self) -> None:
        if self.eval_batch_size == 0:
            self.eval_batch_size = self.batch_size * 2


# ---------------------------------------------------------------------------
# seqeval metrics
# ---------------------------------------------------------------------------


def compute_ner_metrics(
    eval_pred: Any,
    id2label: dict[int, str],
    ignore_index: int = -100,
) -> dict[str, float]:
    """Compute seqeval precision / recall / F1 for a HF Trainer eval loop.

    Parameters
    ----------
    eval_pred:
        ``transformers.EvalPrediction`` namedtuple with ``predictions`` and
        ``label_ids`` attributes.
    id2label:
        Maps integer ids back to BIO label strings.
    ignore_index:
        Token positions with this label id are excluded.

    Returns
    -------
    dict[str, float]
        ``precision``, ``recall``, ``f1``, ``accuracy`` keys.
    """
    try:
        from seqeval.metrics import (  # type: ignore[import-untyped]
            accuracy_score,
            f1_score,
            precision_score,
            recall_score,
        )
    except ImportError:
        logger.warning("seqeval not installed; returning dummy metrics.")
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 0.0}

    logits, label_ids = eval_pred
    predictions = np.argmax(logits, axis=-1)

    true_labels: list[list[str]] = []
    pred_labels: list[list[str]] = []

    for pred_row, label_row in zip(predictions, label_ids):
        true_seq: list[str] = []
        pred_seq: list[str] = []
        for p, l in zip(pred_row, label_row):
            if l == ignore_index:
                continue
            true_seq.append(id2label.get(int(l), "O"))
            pred_seq.append(id2label.get(int(p), "O"))
        true_labels.append(true_seq)
        pred_labels.append(pred_seq)

    return {
        "precision": precision_score(true_labels, pred_labels),
        "recall": recall_score(true_labels, pred_labels),
        "f1": f1_score(true_labels, pred_labels),
        "accuracy": accuracy_score(true_labels, pred_labels),
    }


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------


def load_documents(
    path: str | Path,
    *,
    text_col: str = "text",
    entities_col: str = "target",
    seed: int = 42,
) -> list[ProcessedDocument]:
    """Load and validate a training TSV → list of ``ProcessedDocument``."""
    loader = TsvDatasetLoader(
        path=path,
        text_col=text_col,
        entities_col=entities_col,
        sep="\t",
        has_header=True,
        on_error="skip",
    )
    records = loader.as_records()
    preprocessor = Preprocessor()
    docs, stats = preprocessor.run(records)
    logger.info(
        "Loaded {} docs from '{}' (skipped {} invalid rows).",
        len(docs),
        path,
        stats.invalid_rows,
    )
    return docs


def split_docs(
    docs: list[ProcessedDocument],
    val_size: float = 0.1,
    seed: int = 42,
) -> tuple[list[ProcessedDocument], list[ProcessedDocument]]:
    """Random train / validation split."""
    rng = random.Random(seed)
    indices = list(range(len(docs)))
    rng.shuffle(indices)
    n_val = max(1, int(len(docs) * val_size))
    val_idx = set(indices[:n_val])
    train_docs = [d for i, d in enumerate(docs) if i not in val_idx]
    val_docs = [d for i, d in enumerate(docs) if i in val_idx]
    logger.info("Split: {} train / {} val", len(train_docs), len(val_docs))
    return train_docs, val_docs


def kfold_split(
    docs: list[ProcessedDocument],
    n_folds: int,
    fold: int,
    seed: int = 42,
) -> tuple[list[ProcessedDocument], list[ProcessedDocument]]:
    """Return (train_docs, val_docs) for a specific k-fold split.

    Parameters
    ----------
    docs:
        Full document list (will be shuffled once with *seed* before folding).
    n_folds:
        Total number of folds.
    fold:
        0-based index of the validation fold.
    seed:
        Shuffle seed for reproducibility.
    """
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold={fold} is out of range for n_folds={n_folds}")

    rng = random.Random(seed)
    indices = list(range(len(docs)))
    rng.shuffle(indices)

    fold_size = len(docs) // n_folds
    val_start = fold * fold_size
    val_end = val_start + fold_size if fold < n_folds - 1 else len(docs)
    val_idx = set(indices[val_start:val_end])

    train_docs = [d for i, d in enumerate(docs) if i not in val_idx]
    val_docs = [d for i, d in enumerate(docs) if i in val_idx]
    logger.info(
        "K-fold {}/{}: {} train / {} val",
        fold + 1,
        n_folds,
        len(train_docs),
        len(val_docs),
    )
    return train_docs, val_docs


# ---------------------------------------------------------------------------
# prepare_dataset — tokenise + align without training
# ---------------------------------------------------------------------------


def prepare_dataset(
    docs: list[ProcessedDocument],
    tokenizer: Any,
    label2id: dict[str, int],
    max_length: int = 128,
    label_all_tokens: bool = False,
) -> NerTokenDataset:
    """Tokenise and align labels for a list of documents.

    Returns a :class:`NerTokenDataset` ready for inspection or training.
    Does NOT train the model.
    """
    return NerTokenDataset(
        docs=docs,
        tokenizer=tokenizer,
        label2id=label2id,
        max_length=max_length,
        label_all_tokens=label_all_tokens,
    )


# ---------------------------------------------------------------------------
# Reproducibility helpers
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    """Set seeds for Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.debug("Global seed set to {}", seed)


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------


def train(cfg: TrainConfig) -> None:
    """Run the full token-classification training pipeline.

    Steps
    ─────
    1. Set random seed.
    2. Load and preprocess training (and optionally validation) data.
    3. Build BIO label vocabulary from all spans in the training data.
    4. Load tokenizer and model.
    5. Split data (val fraction or k-fold).
    6. Create ``NerTokenDataset`` objects.
    7. Configure HF ``Trainer`` with early stopping and best-checkpoint saving.
    8. Run training and save final model + label mapping.

    Parameters
    ----------
    cfg:
        :class:`TrainConfig` with all hyper-parameters.
    """
    from transformers import (  # type: ignore[import-untyped]
        AutoModelForTokenClassification,
        AutoTokenizer,
        DataCollatorForTokenClassification,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
    )

    set_seed(cfg.seed)

    # 1. Load data ──────────────────────────────────────────────────────────
    all_docs = load_documents(
        cfg.train_file,
        text_col=cfg.text_col,
        entities_col=cfg.entities_col,
    )

    val_docs_external: list[ProcessedDocument] | None = None
    if cfg.val_file:
        val_docs_external = load_documents(
            cfg.val_file,
            text_col=cfg.text_col,
            entities_col=cfg.entities_col,
        )

    # 2. Build label vocab ──────────────────────────────────────────────────
    all_categories = sorted(
        {e.label for doc in all_docs for e in doc.entities}
    )
    label2id = build_bio_label_vocab(all_categories)
    _id2label = id2label_from_vocab(label2id)
    num_labels = len(label2id)
    logger.info("Label vocab: {} BIO labels ({} categories)", num_labels, len(all_categories))

    # 3. Load tokenizer ─────────────────────────────────────────────────────
    logger.info("Loading tokenizer: {}", cfg.model_name)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)

    # 4. Determine folds ────────────────────────────────────────────────────
    folds_to_run: list[int]
    if cfg.n_folds is not None:
        folds_to_run = (
            list(range(cfg.n_folds)) if cfg.fold is None else [cfg.fold]
        )
    else:
        folds_to_run = [-1]  # sentinel: no k-fold

    for fold_idx in folds_to_run:
        fold_label = f"fold_{fold_idx}" if fold_idx >= 0 else "default"
        output_dir = (
            Path(cfg.output_dir) / fold_label
            if fold_idx >= 0
            else Path(cfg.output_dir)
        )

        # 5. Split ──────────────────────────────────────────────────────────
        if val_docs_external is not None:
            train_docs = all_docs
            val_docs = val_docs_external
        elif cfg.n_folds is not None and fold_idx >= 0:
            train_docs, val_docs = kfold_split(
                all_docs, cfg.n_folds, fold_idx, seed=cfg.seed
            )
        else:
            train_docs, val_docs = split_docs(
                all_docs, val_size=cfg.val_size, seed=cfg.seed
            )

        # 6. Datasets ───────────────────────────────────────────────────────
        train_dataset = NerTokenDataset(
            docs=train_docs,
            tokenizer=tokenizer,
            label2id=label2id,
            max_length=cfg.max_length,
            label_all_tokens=cfg.label_all_tokens,
        )
        val_dataset = NerTokenDataset(
            docs=val_docs,
            tokenizer=tokenizer,
            label2id=label2id,
            max_length=cfg.max_length,
            label_all_tokens=cfg.label_all_tokens,
        )

        # 7. Model ──────────────────────────────────────────────────────────
        logger.info("Loading model: {}", cfg.model_name)
        model = AutoModelForTokenClassification.from_pretrained(
            cfg.model_name,
            num_labels=num_labels,
            id2label=_id2label,
            label2id=label2id,
            ignore_mismatched_sizes=True,
        )

        # 8. Training arguments ─────────────────────────────────────────────
        callbacks = []
        if cfg.early_stopping_patience > 0:
            callbacks.append(
                EarlyStoppingCallback(
                    early_stopping_patience=cfg.early_stopping_patience
                )
            )

        training_args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=cfg.epochs,
            per_device_train_batch_size=cfg.batch_size,
            per_device_eval_batch_size=cfg.eval_batch_size,
            learning_rate=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            warmup_ratio=cfg.warmup_ratio,
            eval_strategy="steps",
            save_strategy="steps",
            eval_steps=cfg.eval_steps,
            save_steps=cfg.save_steps,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            fp16=cfg.fp16 and torch.cuda.is_available(),
            seed=cfg.seed,
            data_seed=cfg.seed,
            report_to="none",
            logging_steps=min(cfg.eval_steps, 50),
        )

        def _metrics(eval_pred: Any) -> dict[str, float]:
            return compute_ner_metrics(eval_pred, _id2label)

        collator = DataCollatorForTokenClassification(tokenizer)

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=collator,
            compute_metrics=_metrics,
            callbacks=callbacks,
        )

        # 9. Train ──────────────────────────────────────────────────────────
        logger.info("Starting training (fold={})…", fold_label)
        trainer.train()

        # 10. Save ──────────────────────────────────────────────────────────
        best_path = output_dir / "best"
        trainer.save_model(str(best_path))
        tokenizer.save_pretrained(str(best_path))

        # Save label mapping alongside the model
        lm = LabelMapping(label2id=label2id, id2label=_id2label)
        lm.save(output_dir / "label_map.json")

        logger.info("Model saved to '{}'", best_path)
        logger.info(
            "Final eval metrics: {}",
            trainer.evaluate(),
        )
