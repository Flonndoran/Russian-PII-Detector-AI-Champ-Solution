"""
CLI: fine-tune a token-classification NER model for Russian PII detection.

Usage examples
──────────────
    # Basic run with defaults
    python scripts/train.py --train-file data/raw/train_dataset.tsv \\
                            --model-name DeepPavlov/rubert-base-cased \\
                            --output-dir models/tokencls

    # Custom hyper-parameters
    python scripts/train.py \\
        --train-file   data/raw/train_dataset.tsv \\
        --model-name   ai-forever/rubert-base-cased-conversational \\
        --output-dir   models/my_experiment \\
        --batch-size   32 \\
        --epochs       10 \\
        --lr           3e-5 \\
        --max-length   256 \\
        --val-size     0.15 \\
        --seed         123

    # K-fold cross-validation (train fold 0 only)
    python scripts/train.py \\
        --train-file data/raw/train_dataset.tsv \\
        --model-name DeepPavlov/rubert-base-cased \\
        --output-dir models/kfold \\
        --n-folds 5 --fold 0

    # Separate validation file
    python scripts/train.py \\
        --train-file data/raw/train_dataset.tsv \\
        --val-file   data/raw/val_dataset.tsv \\
        --model-name DeepPavlov/rubert-base-cased \\
        --output-dir models/tokencls

    # Installed as console script (pyproject.toml)
    pdn-train --train-file data/raw/train_dataset.tsv
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from loguru import logger

from src.models.train_tokencls import TrainConfig, train

app = typer.Typer(
    name="pdn-train",
    help="Fine-tune a HuggingFace token-classification model for PII NER.",
    add_completion=False,
)


@app.command()
def main(
    # ── Data ────────────────────────────────────────────────────────────────
    train_file: Path = typer.Option(
        Path("data/raw/train_dataset.tsv"),
        "--train-file", "-t",
        help="Path to the training TSV file (text | target | entity).",
        exists=True,
        readable=True,
    ),
    val_file: Optional[Path] = typer.Option(
        None,
        "--val-file", "-v",
        help="Optional separate validation TSV.  When not set, val-size "
             "fraction of train data is used.",
    ),
    text_col: str = typer.Option(
        "text",
        "--text-col",
        help="Column name for text in the TSV.",
    ),
    entities_col: str = typer.Option(
        "target",
        "--entities-col",
        help="Column name for entity spans in the TSV.",
    ),

    # ── Model ───────────────────────────────────────────────────────────────
    model_name: str = typer.Option(
        "DeepPavlov/rubert-base-cased",
        "--model-name", "-m",
        help="HuggingFace model name or local path.",
    ),
    output_dir: Path = typer.Option(
        Path("models/tokencls"),
        "--output-dir", "-o",
        help="Directory for checkpoints and the final saved model.",
    ),
    max_length: int = typer.Option(
        128,
        "--max-length",
        help="Maximum token sequence length (texts longer than this are truncated).",
        min=32,
        max=512,
    ),

    # ── Training hyper-parameters ────────────────────────────────────────────
    batch_size: int = typer.Option(
        16,
        "--batch-size", "-b",
        help="Per-device training batch size.",
        min=1,
    ),
    eval_batch_size: int = typer.Option(
        0,
        "--eval-batch-size",
        help="Per-device eval batch size.  0 = 2 × batch-size.",
        min=0,
    ),
    epochs: int = typer.Option(
        5,
        "--epochs", "-e",
        help="Number of training epochs.",
        min=1,
    ),
    lr: float = typer.Option(
        2e-5,
        "--lr", "--learning-rate",
        help="AdamW learning rate.",
    ),
    weight_decay: float = typer.Option(
        0.01,
        "--weight-decay",
        help="AdamW weight decay.",
    ),
    warmup_ratio: float = typer.Option(
        0.1,
        "--warmup-ratio",
        help="Fraction of total steps used for linear warmup.",
    ),
    fp16: bool = typer.Option(
        False,
        "--fp16/--no-fp16",
        help="Enable FP16 mixed-precision training (GPU only).",
    ),
    label_all_tokens: bool = typer.Option(
        False,
        "--label-all-tokens/--no-label-all-tokens",
        help="Assign I- labels to all subword tokens in a span (not just the first).",
    ),

    # ── Splitting ────────────────────────────────────────────────────────────
    val_size: float = typer.Option(
        0.1,
        "--val-size",
        help="Fraction of training data to use for validation (ignored "
             "when --val-file or --n-folds is given).",
        min=0.0,
        max=0.5,
    ),
    n_folds: Optional[int] = typer.Option(
        None,
        "--n-folds",
        help="Number of cross-validation folds.  Omit to disable k-fold.",
        min=2,
    ),
    fold: Optional[int] = typer.Option(
        None,
        "--fold",
        help="Which fold to train (0-based).  Omit to train all folds "
             "(only used when --n-folds is given).",
        min=0,
    ),

    # ── Callbacks ────────────────────────────────────────────────────────────
    early_stopping_patience: int = typer.Option(
        3,
        "--early-stopping-patience",
        help="Early stopping patience (number of evals with no improvement). "
             "Set 0 to disable.",
        min=0,
    ),
    save_steps: int = typer.Option(
        100,
        "--save-steps",
        help="Save a checkpoint every N steps.",
        min=1,
    ),
    eval_steps: int = typer.Option(
        100,
        "--eval-steps",
        help="Run evaluation every N steps.",
        min=1,
    ),

    # ── Reproducibility ──────────────────────────────────────────────────────
    seed: int = typer.Option(
        42,
        "--seed",
        help="Random seed for reproducibility.",
    ),
) -> None:
    """Fine-tune a token-classification NER model for Russian PII detection."""

    # Validate fold argument
    if fold is not None and n_folds is None:
        typer.echo(
            "Error: --fold requires --n-folds to be set.", err=True
        )
        raise typer.Exit(code=1)
    if n_folds is not None and fold is not None and fold >= n_folds:
        typer.echo(
            f"Error: --fold {fold} is out of range for --n-folds {n_folds}.",
            err=True,
        )
        raise typer.Exit(code=1)

    # Print configuration summary
    typer.echo("=" * 60)
    typer.echo("  PII NER — Token Classification Training")
    typer.echo("=" * 60)
    typer.echo(f"  Train file   : {train_file}")
    typer.echo(f"  Val file     : {val_file or '(auto split)'}")
    typer.echo(f"  Model        : {model_name}")
    typer.echo(f"  Output dir   : {output_dir}")
    typer.echo(f"  Max length   : {max_length}")
    typer.echo(f"  Batch size   : {batch_size}")
    typer.echo(f"  Epochs       : {epochs}")
    typer.echo(f"  Learning rate: {lr}")
    typer.echo(f"  Val size     : {val_size}")
    if n_folds:
        typer.echo(f"  K-fold       : {n_folds} folds, fold={fold or 'all'}")
    typer.echo(f"  Seed         : {seed}")
    typer.echo("=" * 60)

    cfg = TrainConfig(
        train_file=str(train_file),
        val_file=str(val_file) if val_file else None,
        output_dir=str(output_dir),
        model_name=model_name,
        max_length=max_length,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        epochs=epochs,
        learning_rate=lr,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        val_size=val_size,
        seed=seed,
        n_folds=n_folds,
        fold=fold,
        early_stopping_patience=early_stopping_patience,
        save_steps=save_steps,
        eval_steps=eval_steps,
        fp16=fp16,
        label_all_tokens=label_all_tokens,
        text_col=text_col,
        entities_col=entities_col,
    )

    try:
        train(cfg)
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user.")
        raise typer.Exit(code=130)
    except Exception as exc:
        logger.exception("Training failed: {}", exc)
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
