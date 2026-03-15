"""
Evaluation script for the PII detection pipeline.

Reads a labelled TSV, runs the HybridPredictor (rules / model / hybrid),
computes strict micro-F1, per-class report, and error buckets, then prints
a rich human-readable report.  Optionally writes a JSON result file.

Usage examples
──────────────
# Evaluate rule-based baseline on all labelled data
python scripts/evaluate.py --data-file data/raw/train_dataset.tsv --mode rules_only

# Evaluate with a trained model
python scripts/evaluate.py \\
    --data-file data/raw/train_dataset.tsv \\
    --mode hybrid \\
    --model-path models/bert_ner

# Apply pre-tuned per-label thresholds
python scripts/evaluate.py \\
    --data-file data/raw/train_dataset.tsv \\
    --mode rules_only \\
    --thresholds-file configs/thresholds.json

# Evaluate on a random 20 % validation split
python scripts/evaluate.py \\
    --data-file data/raw/train_dataset.tsv \\
    --val-size 0.2 \\
    --seed 42

# Save detailed JSON results
python scripts/evaluate.py \\
    --data-file data/raw/train_dataset.tsv \\
    --output-json results/eval_rules_baseline.json
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import typer
from loguru import logger
from tqdm import tqdm

# ── project root on path ────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loaders import TsvDatasetLoader
from src.eval.error_buckets import ErrorBucketAnalyzer, ErrorBuckets
from src.eval.per_class_report import (
    build_per_class_report,
    print_report,
    report_to_dict,
)
from src.eval.strict_f1 import evaluate_corpus
from src.pipeline.boundary_refiner import RefinedSpan
from src.pipeline.conflict_resolver import ConflictResolver, OverlapStrategy, ResolverConfig
from src.pipeline.predictor import HybridPredictor, PredictorConfig
from src.rules.recognizers import RulesPipeline
from src.schema.entities import SpanList
from src.tuning.thresholds import ThresholdTuner, apply_thresholds_to_spans

# ---------------------------------------------------------------------------
app = typer.Typer(
    name="evaluate",
    add_completion=False,
    help="Evaluate the PII detection pipeline on labelled data.",
)
# ---------------------------------------------------------------------------


def _build_predictor(
    mode: str,
    model_path: str | None,
    strategy: str,
    min_confidence: float,
) -> HybridPredictor:
    """Instantiate the predictor from CLI arguments."""
    resolver_cfg = ResolverConfig(
        strategy=OverlapStrategy(strategy),
        min_confidence=min_confidence,
    )
    cfg = PredictorConfig(
        mode=mode,
        resolver=resolver_cfg,
    )

    rules = RulesPipeline() if mode != "model_only" else None

    model = None
    if mode != "rules_only":
        if model_path is None:
            logger.error("--model-path is required for mode={}", mode)
            raise typer.Exit(1)
        from src.models.tokencls_adapter import TokenClsAdapter
        model = TokenClsAdapter(model_path=model_path)

    return HybridPredictor(config=cfg, rules=rules, model=model)


def _load_data(
    data_file: Path,
    val_size: float,
    seed: int,
) -> tuple[list[str], list[SpanList]]:
    """Load TSV and return (texts, gold_spans)."""
    loader = TsvDatasetLoader(data_file, has_header=False, on_error="skip")
    df = loader.load()
    df = df[df["parse_error"].isna()].reset_index(drop=True)

    texts: list[str] = df["text"].tolist()
    golds: list[SpanList] = [
        [(int(s), int(e), str(c)) for s, e, c in row]
        for row in df["entities"].tolist()
    ]

    if val_size > 0.0:
        n = len(texts)
        n_val = max(1, int(n * val_size))
        rng = random.Random(seed)
        indices = list(range(n))
        rng.shuffle(indices)
        val_idx = indices[:n_val]
        texts = [texts[i] for i in val_idx]
        golds = [golds[i] for i in val_idx]
        logger.info("Using {} / {} rows as validation split (seed={})", n_val, n, seed)

    return texts, golds


def _apply_thresholds(
    raw_preds: list[list[RefinedSpan]],
    thresholds_file: Path,
    resolver: ConflictResolver,
) -> list[SpanList]:
    """Filter raw preds by saved per-label thresholds + resolve conflicts."""
    thr_map = ThresholdTuner.load(thresholds_file)
    logger.info("Loaded {} per-label thresholds from {}", len(thr_map), thresholds_file)
    result: list[SpanList] = []
    for doc_spans in raw_preds:
        filtered = apply_thresholds_to_spans(doc_spans, thr_map)
        resolved = resolver.resolve(filtered)
        result.append([s.to_tuple() for s in resolved])
    return result


def _print_header(mode: str, data_file: Path, n_docs: int) -> None:
    width = 66
    sep = "=" * width
    typer.echo(f"\n{sep}")
    typer.echo(f"  PII Evaluation Report")
    typer.echo(f"  Mode       : {mode}")
    typer.echo(f"  Data       : {data_file}")
    typer.echo(f"  Documents  : {n_docs}")
    typer.echo(sep)


def _print_micro_scores(scores) -> None:
    typer.echo("\n-- Micro F1 (strict span + category) " + "-" * 30)
    typer.echo(f"  Precision : {scores.precision:.4f}")
    typer.echo(f"  Recall    : {scores.recall:.4f}")
    typer.echo(f"  F1        : {scores.f1:.4f}")
    typer.echo(f"  TP={scores.tp}  FP={scores.fp}  FN={scores.fn}")


def _print_error_buckets(buckets: ErrorBuckets) -> None:
    typer.echo("\n-- Error buckets " + "-" * 50)
    counts = buckets.counts()
    total = sum(counts.values())
    for name, cnt in sorted(counts.items(), key=lambda kv: -kv[1]):
        pct = 100 * cnt / total if total else 0
        typer.echo(f"  {name:<40} {cnt:>5}  ({pct:.1f} %)")


def _print_worst_classes(report: list[ClassReport], n: int = 10) -> None:
    typer.echo(f"\n-- {n} worst categories (by F1) " + "-" * 36)
    header = f"  {'Category':<50} {'F1':>6}  {'P':>6}  {'R':>6}  {'supp':>5}"
    typer.echo(header)
    typer.echo("  " + "-" * 76)
    worst = sorted(report, key=lambda c: c.f1)[:n]
    for cr in worst:
        typer.echo(
            f"  {cr.label:<50} {cr.f1:>6.4f}  {cr.precision:>6.4f}  "
            f"{cr.recall:>6.4f}  {cr.support:>5}"
        )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


@app.command()
def main(
    data_file: Path = typer.Option(
        ..., "--data-file", "-d",
        help="Path to labelled TSV (train_dataset.tsv format).",
    ),
    mode: str = typer.Option(
        "rules_only", "--mode", "-m",
        help="Predictor mode: rules_only | model_only | hybrid.",
    ),
    model_path: str | None = typer.Option(
        None, "--model-path",
        help="Path to a trained token-classification model (required for model/hybrid).",
    ),
    thresholds_file: Path | None = typer.Option(
        None, "--thresholds-file",
        help="JSON file with per-label thresholds (from threshold tuning).",
    ),
    val_size: float = typer.Option(
        0.0, "--val-size",
        help="Fraction of data to use as validation (0 = use all).",
    ),
    seed: int = typer.Option(42, "--seed", help="Random seed for val split."),
    strategy: str = typer.Option(
        "confidence", "--strategy",
        help="Overlap resolution strategy: confidence | longest | shortest | label_priority.",
    ),
    min_confidence: float = typer.Option(
        0.0, "--min-confidence",
        help="Global minimum confidence for all spans (pre-threshold).",
    ),
    output_json: Path | None = typer.Option(
        None, "--output-json", "-o",
        help="Write full evaluation result as JSON to this path.",
    ),
    show_full_report: bool = typer.Option(
        False, "--full-report",
        help="Print full per-class table (not just the worst classes).",
    ),
    progress: bool = typer.Option(True, "--progress/--no-progress"),
) -> None:
    t0 = time.perf_counter()

    # 1. Load data
    if not data_file.exists():
        logger.error("Data file not found: {}", data_file)
        raise typer.Exit(1)

    texts, golds = _load_data(data_file, val_size, seed)
    n_docs = len(texts)
    _print_header(mode, data_file, n_docs)

    # 2. Build predictor
    predictor = _build_predictor(mode, model_path, strategy, min_confidence)

    # 3. Get raw predictions (always scored for threshold support)
    logger.info("Running inference on {} documents …", n_docs)
    raw_preds: list[list[RefinedSpan]] = []
    it = tqdm(texts, desc="Predict", disable=not progress)
    for text in it:
        raw_preds.append(predictor.predict_scored(text))

    # 4. Convert to final spans — with or without saved thresholds
    if thresholds_file is not None and thresholds_file.exists():
        pred_corpus = _apply_thresholds(
            raw_preds,
            thresholds_file,
            predictor._resolver,  # reuse configured resolver
        )
    else:
        resolver = predictor._resolver
        pred_corpus: list[SpanList] = []
        for doc_spans in raw_preds:
            resolved = resolver.resolve(doc_spans)
            pred_corpus.append([s.to_tuple() for s in resolved])

    # 5. Strict micro-F1
    corpus_scores = evaluate_corpus(golds, pred_corpus)
    _print_micro_scores(corpus_scores)

    # 6. Per-class report
    per_class = build_per_class_report(corpus_scores, sort_by="f1")
    if show_full_report:
        print_report(per_class)
    else:
        _print_worst_classes(per_class)

    # 7. Error buckets (aggregate over corpus)
    analyzer = ErrorBucketAnalyzer()
    agg_buckets = ErrorBuckets()
    for gold, pred in zip(golds, pred_corpus):
        agg_buckets = agg_buckets + analyzer.analyze(gold, pred)
    _print_error_buckets(agg_buckets)

    elapsed = time.perf_counter() - t0
    typer.echo(f"\nDone in {elapsed:.1f}s\n")

    # 8. Optional JSON output
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        result = {
            "micro": corpus_scores.as_dict(),
            "counts": {"tp": corpus_scores.tp, "fp": corpus_scores.fp, "fn": corpus_scores.fn},
            "per_class": report_to_dict(per_class),
            "error_buckets": agg_buckets.counts(),
            "meta": {
                "mode": mode,
                "n_docs": n_docs,
                "val_size": val_size,
                "thresholds_file": str(thresholds_file) if thresholds_file else None,
                "elapsed_sec": round(elapsed, 2),
            },
        }
        output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Results saved to {}", output_json)


if __name__ == "__main__":
    app()
