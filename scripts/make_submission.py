"""
CLI: generate a Kaggle submission file for the Russian PII detection competition.

Usage examples
──────────────
    # Rules-only baseline (no model required)
    python scripts/make_submission.py \\
        --input-file  data/raw/private_test_dataset.csv \\
        --output-file submissions/rules_baseline.csv

    # Hybrid mode with a fine-tuned model
    python scripts/make_submission.py \\
        --input-file  data/raw/private_test_dataset.csv \\
        --output-file submissions/hybrid.csv \\
        --mode        hybrid \\
        --model-path  models/tokencls/best_model

    # Model-only
    python scripts/make_submission.py \\
        --input-file  data/raw/private_test_dataset.csv \\
        --output-file submissions/model_only.csv \\
        --mode        model-only \\
        --model-path  models/tokencls/best_model \\
        --strategy    longest \\
        --batch-size  32

    # Installed as a console script
    pdn-submit --input-file data/raw/private_test_dataset.csv \\
               --output-file submissions/sub.csv

Output format
─────────────
CSV with two columns:
    id      — integer row identifier from the test file
    target  — Python-repr list of entity tuples, e.g.
              [(0, 5, 'ФИО'), (12, 27, 'Номер телефона')]
              or [] when no PII is detected.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from loguru import logger

from src.serving.cli import PredictorFactory, SubmissionConfig, SubmissionPipeline

app = typer.Typer(
    name="pdn-submit",
    help="Generate a Kaggle submission file for the Russian PII detection competition.",
    add_completion=False,
)


@app.command()
def main(
    # ── I/O ─────────────────────────────────────────────────────────────────
    input_file: Path = typer.Option(
        Path("data/raw/private_test_dataset.csv"),
        "--input-file", "-i",
        help="Path to the test CSV file (must contain 'id' and 'text' columns).",
        exists=True,
        readable=True,
        show_default=True,
    ),
    output_file: Path = typer.Option(
        Path("submissions/submission.csv"),
        "--output-file", "-o",
        help="Destination path for the submission CSV.",
        show_default=True,
    ),

    # ── Predictor ────────────────────────────────────────────────────────────
    mode: str = typer.Option(
        "rules_only",
        "--mode",
        help="Prediction mode: rules_only | model_only | hybrid.",
        show_default=True,
    ),
    model_path: Optional[Path] = typer.Option(
        None,
        "--model-path", "-m",
        help=(
            "Path to a fine-tuned model directory (HuggingFace TokenCls or GLiNER). "
            "Required for --mode model_only or hybrid."
        ),
    ),
    model_type: str = typer.Option(
        "tokencls",
        "--model-type",
        help="NER model backend: tokencls (HuggingFace BIO) | gliner.",
        show_default=True,
    ),
    strategy: str = typer.Option(
        "confidence",
        "--strategy",
        help="Overlap resolution strategy: confidence | longest | shortest | label_priority.",
        show_default=True,
    ),
    min_confidence: float = typer.Option(
        0.0,
        "--min-confidence",
        help="Minimum detection confidence; spans below this threshold are dropped.",
        min=0.0,
        max=1.0,
        show_default=True,
    ),

    # ── CSV columns ──────────────────────────────────────────────────────────
    id_col: str = typer.Option(
        "id",
        "--id-col",
        help="Name of the ID column in the test CSV.",
        show_default=True,
    ),
    text_col: str = typer.Option(
        "text",
        "--text-col",
        help="Name of the text column in the test CSV.",
        show_default=True,
    ),
    target_col: str = typer.Option(
        "Prediction",
        "--target-col",
        help="Name of the prediction column in the output CSV.",
        show_default=True,
    ),
    encoding: str = typer.Option(
        "utf-8",
        "--encoding",
        help="File encoding for reading and writing CSVs.",
        show_default=True,
    ),

    # ── Performance ──────────────────────────────────────────────────────────
    batch_size: int = typer.Option(
        64,
        "--batch-size", "-b",
        help="Number of texts per inference batch.",
        min=1,
        show_default=True,
    ),
    no_progress: bool = typer.Option(
        False,
        "--no-progress",
        help="Suppress the tqdm progress bar.",
    ),
    no_validate: bool = typer.Option(
        False,
        "--no-validate",
        help="Skip submission format validation after inference.",
    ),
) -> None:
    """Generate a Kaggle submission CSV using the hybrid PII predictor."""

    # Normalize mode string (allow dashes for CLI ergonomics)
    normalized_mode = mode.replace("-", "_")
    allowed_modes = {"rules_only", "model_only", "hybrid"}
    if normalized_mode not in allowed_modes:
        typer.echo(
            f"Error: --mode must be one of {sorted(allowed_modes)}, got {mode!r}.",
            err=True,
        )
        raise typer.Exit(code=1)

    allowed_strategies = {"confidence", "longest", "shortest", "label_priority"}
    if strategy not in allowed_strategies:
        typer.echo(
            f"Error: --strategy must be one of {sorted(allowed_strategies)}, got {strategy!r}.",
            err=True,
        )
        raise typer.Exit(code=1)

    # Print run summary
    typer.echo("=" * 60)
    typer.echo("  PII NER — Submission Generator")
    typer.echo("=" * 60)
    typer.echo(f"  Input file   : {input_file}")
    typer.echo(f"  Output file  : {output_file}")
    typer.echo(f"  Mode         : {normalized_mode}")
    if model_path:
        typer.echo(f"  Model path   : {model_path}")
        typer.echo(f"  Model type   : {model_type}")
    typer.echo(f"  Strategy     : {strategy}")
    typer.echo(f"  Min confidence: {min_confidence}")
    typer.echo(f"  Batch size   : {batch_size}")
    typer.echo("=" * 60)

    cfg = SubmissionConfig(
        input_file=str(input_file),
        output_file=str(output_file),
        mode=normalized_mode,  # type: ignore[arg-type]
        model_path=str(model_path) if model_path else None,
        model_type=model_type,
        batch_size=batch_size,
        id_col=id_col,
        text_col=text_col,
        target_col=target_col,
        encoding=encoding,
        strategy=strategy,
        min_confidence=min_confidence,
        validate_output=not no_validate,
        show_progress=not no_progress,
    )

    try:
        predictor = PredictorFactory.build(cfg)
    except ValueError as exc:
        typer.echo(f"Error building predictor: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    pipeline = SubmissionPipeline(predictor, cfg)

    try:
        df_out = pipeline.execute()
    except FileNotFoundError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        logger.exception("Submission generation failed: {}", exc)
        raise typer.Exit(code=1) from exc

    # Success summary
    n_with_pii = (df_out[target_col] != "[]").sum()
    typer.echo(f"\nDone. {len(df_out)} rows written to {output_file}")
    typer.echo(f"  Rows with PII    : {n_with_pii} ({n_with_pii / len(df_out) * 100:.1f}%)")
    typer.echo(f"  Rows without PII : {len(df_out) - n_with_pii}")


if __name__ == "__main__":
    app()
