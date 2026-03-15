"""
CLI: load train_dataset.tsv → validate → export processed JSONL + label map.

Steps
─────
1. Read TSV with :class:`TsvDatasetLoader`
2. Validate and normalise with :class:`Preprocessor`
3. Build :class:`LabelMapping` from all observed labels
4. Save processed JSONL to ``data/processed/<split>.jsonl``
5. Save label map to ``data/processed/label_map.json``
6. Print dataset statistics

Example
───────
    python scripts/prepare_data.py data/raw/train_dataset.tsv
    python scripts/prepare_data.py data/raw/train.tsv --split train --out data/processed
"""

from __future__ import annotations

from pathlib import Path

import typer
from loguru import logger

from src.data.label_mapping import LabelMapping
from src.data.loaders import TsvDatasetLoader
from src.data.preprocess import Preprocessor
from src.utils.logging import configure_logging

app = typer.Typer(
    help="Prepare TSV dataset: validate, convert to JSONL, build label map.",
    add_completion=False,
)


@app.command()
def main(
    tsv_path: Path = typer.Argument(
        ...,
        help="Path to the raw TSV file (e.g. data/raw/train_dataset.tsv)",
        exists=True,
        file_okay=True,
        dir_okay=False,
    ),
    out_dir: Path = typer.Option(
        Path("data/processed"),
        "--out",
        "-o",
        help="Output directory for JSONL and label map",
    ),
    split: str = typer.Option(
        "train",
        "--split",
        "-s",
        help="Split name used in output filenames (train / val / test)",
    ),
    text_col: int = typer.Option(
        0,
        "--text-col",
        help="0-based column index for the text field",
    ),
    entities_col: int = typer.Option(
        1,
        "--entities-col",
        help="0-based column index for the entities field",
    ),
    on_error: str = typer.Option(
        "skip",
        "--on-error",
        help="What to do on entity parse errors: skip | empty | raise",
    ),
    no_bio: bool = typer.Option(
        False,
        "--no-bio",
        help="Save label map without BIO expansion (plain labels only)",
    ),
    log_level: str = typer.Option("INFO", "--log-level"),
) -> None:
    configure_logging(log_level)  # type: ignore[arg-type]

    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load ─────────────────────────────────────────────────────────────
    logger.info("Loading TSV: {}", tsv_path)
    loader = TsvDatasetLoader(
        tsv_path,
        text_col=text_col,
        entities_col=entities_col,
        on_error=on_error,  # type: ignore[arg-type]
    )
    records = loader.as_records()
    logger.info("Loaded {} raw records", len(records))

    # ── 2. Preprocess ───────────────────────────────────────────────────────
    preprocessor = Preprocessor(normalize=True, drop_invalid_spans=True)
    docs, stats = preprocessor.run(records)

    typer.echo("")
    stats.print()

    if not docs:
        typer.echo("[ERROR] No valid documents after preprocessing. Aborting.", err=True)
        raise typer.Exit(code=1)

    # ── 3. Label mapping ────────────────────────────────────────────────────
    all_spans = [doc.spans for doc in docs]
    label_map = LabelMapping.from_spans(all_spans, include_bio=not no_bio)
    logger.info(
        "Label mapping: {} unique categories, {} total labels",
        len(label_map.category_labels), label_map.num_labels,
    )
    typer.echo(f"\nCategories found ({len(label_map.category_labels)}):")
    for cat in label_map.category_labels:
        typer.echo(f"  • {cat}  (freq={stats.category_freq.get(cat, 0)})")

    # ── 4. Save JSONL ───────────────────────────────────────────────────────
    jsonl_path = out_dir / f"{split}.jsonl"
    Preprocessor.to_jsonl(docs, jsonl_path)
    typer.echo(f"\nSaved {len(docs)} documents → {jsonl_path}")

    # ── 5. Save label map ───────────────────────────────────────────────────
    label_map_path = out_dir / "label_map.json"
    label_map.save(label_map_path)
    typer.echo(f"Saved label map ({label_map.num_labels} labels) → {label_map_path}")

    # ── 6. Save stats ───────────────────────────────────────────────────────
    stats_path = out_dir / f"{split}_stats.json"
    import json
    with stats_path.open("w", encoding="utf-8") as fh:
        json.dump(stats.to_dict(), fh, ensure_ascii=False, indent=2)
    typer.echo(f"Saved statistics → {stats_path}")


if __name__ == "__main__":
    app()
