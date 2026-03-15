"""
CLI: fine-tune a GLiNER model for Russian PII detection.

Usage examples
──────────────
    # Basic run
    python scripts/train_gliner.py \\
        --train-file data/raw/train_dataset.tsv \\
        --output-dir models/gliner_finetuned

    # Custom hyper-parameters
    python scripts/train_gliner.py \\
        --train-file  data/raw/train_dataset.tsv \\
        --model-name  knowledgator/gliner-multi-pii-large-v1.0 \\
        --output-dir  models/gliner_large \\
        --epochs      5 \\
        --lr          5e-6 \\
        --batch-size  8 \\
        --val-size    0.15 \\
        --seed        42

    # GPU training with FP16
    python scripts/train_gliner.py \\
        --train-file data/raw/train_dataset.tsv \\
        --output-dir models/gliner_gpu \\
        --device cuda --fp16

    # Only convert data (no training)
    python scripts/train_gliner.py \\
        --train-file  data/raw/train_dataset.tsv \\
        --output-dir  data/processed \\
        --prepare-only

    # After training — make hybrid submission
    python scripts/make_submission.py \\
        --input-file  data/raw/private_test_dataset.csv \\
        --output-file submissions/gliner_hybrid.csv \\
        --mode        hybrid \\
        --model-path  models/gliner_finetuned/final \\
        --model-type  gliner
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import typer
from loguru import logger

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.train_gliner import GLiNERTrainConfig, prepare_dataset, train

app = typer.Typer(
    name="train-gliner",
    help="Fine-tune a GLiNER span-prediction model for Russian PII NER.",
    add_completion=False,
)


@app.command()
def main(
    # ── Data ────────────────────────────────────────────────────────────────
    train_file: Path = typer.Option(
        Path("data/raw/train_dataset.tsv"),
        "--train-file", "-t",
        help="Path to the labelled TSV (train_dataset.tsv format).",
    ),
    val_file: Optional[Path] = typer.Option(
        None,
        "--val-file", "-v",
        help="Optional separate validation TSV.  When not set, val-size "
             "fraction of train data is used.",
    ),

    # ── Model ────────────────────────────────────────────────────────────────
    model_name: str = typer.Option(
        "knowledgator/gliner-multi-pii-large-v1.0",
        "--model-name", "-m",
        help="HuggingFace Hub model name or local path to a GLiNER checkpoint.",
    ),
    output_dir: Path = typer.Option(
        Path("models/gliner_finetuned"),
        "--output-dir", "-o",
        help="Directory for checkpoints and the saved final model.",
    ),

    # ── Training hyper-parameters ────────────────────────────────────────────
    epochs: int = typer.Option(
        5, "--epochs", "-e",
        help="Number of training epochs.",
        min=1,
    ),
    batch_size: int = typer.Option(
        8, "--batch-size", "-b",
        help="Training batch size.",
        min=1,
    ),
    eval_batch_size: int = typer.Option(
        0, "--eval-batch-size",
        help="Evaluation batch size.  0 = 2 × batch-size.",
        min=0,
    ),
    lr: float = typer.Option(
        5e-6, "--lr", "--learning-rate",
        help="AdamW learning rate (5e-6 is a good GLiNER fine-tuning default).",
    ),
    weight_decay: float = typer.Option(
        0.01, "--weight-decay",
        help="AdamW weight decay.",
    ),
    warmup_ratio: float = typer.Option(
        0.1, "--warmup-ratio",
        help="Fraction of total steps used for linear LR warm-up.",
    ),

    # ── Validation / splitting ────────────────────────────────────────────────
    val_size: float = typer.Option(
        0.1, "--val-size",
        help="Fraction of training data held out for validation "
             "(ignored when --val-file is given).",
        min=0.01,
        max=0.49,
    ),

    # ── GLiNER-specific ───────────────────────────────────────────────────────
    max_width: int = typer.Option(
        12, "--max-width",
        help="Maximum span width in words.  Wider spans are ignored.",
        min=1,
        max=50,
    ),
    eval_every: int = typer.Option(
        200, "--eval-every",
        help="Evaluate on the validation set every N steps.",
        min=1,
    ),
    save_steps: int = typer.Option(
        200, "--save-steps",
        help="Save a checkpoint every N steps.",
        min=1,
    ),
    early_stopping_patience: int = typer.Option(
        5, "--early-stopping-patience",
        help="Stop if val-loss doesn't improve for this many evals.  0 = off.",
        min=0,
    ),

    # ── Hardware ─────────────────────────────────────────────────────────────
    device: str = typer.Option(
        "cpu", "--device",
        help="PyTorch device: cpu | cuda | cuda:0 | mps.",
    ),
    fp16: bool = typer.Option(
        False, "--fp16/--no-fp16",
        help="Enable FP16 mixed-precision (GPU only).",
    ),

    # ── Reproducibility ──────────────────────────────────────────────────────
    seed: int = typer.Option(
        42, "--seed",
        help="Random seed.",
    ),

    # ── Misc ─────────────────────────────────────────────────────────────────
    prepare_only: bool = typer.Option(
        False, "--prepare-only",
        help="Convert training data to GLiNER JSON format and exit without training.",
    ),
) -> None:
    """Fine-tune a GLiNER span-prediction model for Russian PII detection."""

    typer.echo("=" * 60)
    typer.echo("  GLiNER Fine-tuning for Russian PII")
    typer.echo("=" * 60)
    typer.echo(f"  Train file  : {train_file}")
    typer.echo(f"  Val file    : {val_file or '(auto split)'}")
    typer.echo(f"  Model       : {model_name}")
    typer.echo(f"  Output dir  : {output_dir}")
    typer.echo(f"  Epochs      : {epochs}")
    typer.echo(f"  Batch size  : {batch_size}")
    typer.echo(f"  LR          : {lr}")
    typer.echo(f"  Val size    : {val_size}")
    typer.echo(f"  Device      : {device}")
    typer.echo(f"  Seed        : {seed}")
    typer.echo("=" * 60)

    if not train_file.exists():
        typer.echo(f"ERROR: train file not found: {train_file}", err=True)
        raise typer.Exit(1)

    if prepare_only:
        out_json = output_dir / "gliner_train_data.json"
        typer.echo(f"\nConvert-only mode -> {out_json}")
        prepare_dataset(train_file, out_json, max_width=max_width)
        typer.echo("Done.")
        return

    cfg = GLiNERTrainConfig(
        train_file=str(train_file),
        val_file=str(val_file) if val_file else None,
        output_dir=str(output_dir),
        model_name=model_name,
        val_size=val_size,
        epochs=epochs,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        lr=lr,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        eval_every=eval_every,
        save_steps=save_steps,
        early_stopping_patience=early_stopping_patience,
        max_width=max_width,
        device=device,
        fp16=fp16,
        seed=seed,
    )

    try:
        final_dir = train(cfg)
    except ImportError as exc:
        typer.echo(f"\nERROR: {exc}", err=True)
        raise typer.Exit(1)
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user.")
        raise typer.Exit(130)
    except Exception as exc:
        logger.exception("Training failed: {}", exc)
        raise typer.Exit(1) from exc

    typer.echo("\n" + "=" * 60)
    typer.echo("  Training complete!")
    typer.echo(f"  Model saved to: {final_dir}")
    typer.echo("=" * 60)
    typer.echo("\nNext step — generate hybrid submission:")
    typer.echo(
        f"  python scripts/make_submission.py \\\n"
        f"      --input-file  data/raw/private_test_dataset.csv \\\n"
        f"      --output-file submissions/gliner_hybrid.csv \\\n"
        f"      --mode        hybrid \\\n"
        f"      --model-path  {final_dir} \\\n"
        f"      --model-type  gliner"
    )


if __name__ == "__main__":
    app()
