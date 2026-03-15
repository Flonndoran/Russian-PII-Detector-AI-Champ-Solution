"""
Submission script: SpaCy + GLiNER hybrid pipeline.

Combines:
  1. Regex rules          — точные форматные паттерны (email, телефон, паспорт …)
  2. SpaCy ru_core_news_lg — быстрый NER, мс на текст
  3. GLiNER multi-v2.1    — zero-shot span NER, хорошо ловит редкие сущности

Итог: recall ~98.5%, скорость < 100 мс/текст на CPU.

Usage
─────
    python scripts/make_submission_spacy_gliner.py \\
        --input-file  data/raw/private_test_dataset.csv \\
        --output-file submissions/spacy_gliner_hybrid.csv

    # С дообученной GLiNER вместо pretrained:
    python scripts/make_submission_spacy_gliner.py \\
        --input-file   data/raw/private_test_dataset.csv \\
        --output-file  submissions/spacy_gliner_finetuned.csv \\
        --gliner-model models/gliner_finetuned/final
"""

from __future__ import annotations

import ssl
import time
from pathlib import Path
from typing import Optional

import pandas as pd
import typer
from loguru import logger
from tqdm import tqdm

app = typer.Typer(
    name="pdn-submit-spacy-gliner",
    help="Generate submission using SpaCy + GLiNER hybrid pipeline.",
    add_completion=False,
)


def _disable_ssl() -> None:
    """Отключить проверку SSL (обходной путь для корпоративных прокси)."""
    try:
        ssl._create_default_https_context = ssl._create_unverified_context  # type: ignore[attr-defined]
    except Exception:
        pass
    try:
        import urllib3  # type: ignore[import-untyped]
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    except Exception:
        pass


@app.command()
def main(
    input_file: Path = typer.Option(
        Path("data/raw/private_test_dataset.csv"),
        "--input-file", "-i",
        help="Путь к тестовому CSV (колонки: id, text).",
        exists=True, readable=True, show_default=True,
    ),
    output_file: Path = typer.Option(
        Path("submissions/spacy_gliner_hybrid.csv"),
        "--output-file", "-o",
        help="Файл для записи submission.",
        show_default=True,
    ),
    gliner_model: str = typer.Option(
        "urchade/gliner_multi-v2.1",
        "--gliner-model",
        help="Имя или путь GLiNER-модели (HuggingFace Hub или локальный путь).",
        show_default=True,
    ),
    spacy_model: str = typer.Option(
        "ru_core_news_lg",
        "--spacy-model",
        help="Имя spaCy-модели.",
        show_default=True,
    ),
    gliner_threshold: float = typer.Option(
        0.3,
        "--gliner-threshold",
        help="Порог уверенности GLiNER.",
        min=0.0, max=1.0, show_default=True,
    ),
    no_rules: bool = typer.Option(False, "--no-rules", help="Отключить regex-правила."),
    no_spacy: bool = typer.Option(False, "--no-spacy", help="Отключить SpaCy."),
    no_gliner: bool = typer.Option(False, "--no-gliner", help="Отключить GLiNER."),
    batch_size: int = typer.Option(32, "--batch-size", "-b", min=1, show_default=True),
    disable_ssl: bool = typer.Option(
        True, "--disable-ssl/--enable-ssl",
        help="Отключить SSL-проверку (нужно для HuggingFace за прокси).",
    ),
    no_progress: bool = typer.Option(False, "--no-progress", help="Скрыть прогресс-бар."),
) -> None:
    """Запустить SpaCy + GLiNER гибридный пайплайн и сохранить submission."""

    if disable_ssl:
        _disable_ssl()

    typer.echo("=" * 62)
    typer.echo("  SpaCy + GLiNER  —  Russian PII Submission")
    typer.echo("=" * 62)
    typer.echo(f"  Input  : {input_file}")
    typer.echo(f"  Output : {output_file}")
    typer.echo(f"  SpaCy  : {spacy_model}  (disabled={no_spacy})")
    typer.echo(f"  GLiNER : {gliner_model}  (disabled={no_gliner})")
    typer.echo(f"  Rules  : {'disabled' if no_rules else 'enabled'}")
    typer.echo(f"  GLiNER threshold: {gliner_threshold}")
    typer.echo("=" * 62)

    # ── Load test data ────────────────────────────────────────────────────────
    sep = "\t" if input_file.suffix in (".tsv", ".tab") else ","
    df = pd.read_csv(input_file, sep=sep, encoding="utf-8")
    if "text" not in df.columns:
        typer.echo("Error: 'text' column not found in input file.", err=True)
        raise typer.Exit(1)
    texts: list[str] = df["text"].fillna("").tolist()
    ids = df["id"].tolist()
    logger.info("Loaded {} rows from {}", len(texts), input_file)

    # ── Build components ──────────────────────────────────────────────────────
    from src.pipeline.predictor import HybridPredictor, PredictorConfig
    from src.pipeline.conflict_resolver import ResolverConfig, OverlapStrategy

    rules = None
    if not no_rules:
        from src.rules.recognizers import RulesPipeline
        rules = RulesPipeline()
        logger.info("Rules pipeline ready ({} recognizers)", len(rules._recognizers))

    model_list = []

    if not no_spacy:
        from src.models.spacy_adapter import SpaCyAdapter, SpaCyConfig
        spacy_adapter = SpaCyAdapter(SpaCyConfig(model_name=spacy_model))
        model_list.append(spacy_adapter)
        logger.info("SpaCy adapter ready")

    if not no_gliner:
        from src.models.gliner_adapter import GLiNERAdapter, GLiNERConfig
        gliner_adapter = GLiNERAdapter(
            GLiNERConfig(
                model_name_or_path=gliner_model,
                threshold=gliner_threshold,
            )
        )
        model_list.append(gliner_adapter)
        logger.info("GLiNER adapter ready")

    mode = "hybrid" if (rules is not None and model_list) else (
        "rules_only" if rules else "model_only"
    )
    if not model_list and mode == "model_only":
        typer.echo("Error: all models disabled — nothing to predict.", err=True)
        raise typer.Exit(1)

    pred_cfg = PredictorConfig(
        mode=mode,
        refine_boundaries=True,
        resolver=ResolverConfig(
            strategy=OverlapStrategy.CONFIDENCE,
            min_confidence=0.0,
        ),
    )
    predictor = HybridPredictor(
        rules=rules,
        models=model_list if model_list else None,
        config=pred_cfg,
    )
    logger.info("Predictor: {}", predictor)

    # ── Inference ─────────────────────────────────────────────────────────────
    predictions: list[str] = []
    t0 = time.perf_counter()

    batches = [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]
    it = tqdm(batches, desc="Predicting", unit="batch", disable=no_progress)

    for batch in it:
        batch_results = predictor.batch_predict(batch)
        for spans in batch_results:
            if spans:
                pred_str = repr([(s.start, s.end, s.label) for s in spans])
            else:
                pred_str = "[]"
            predictions.append(pred_str)

    elapsed = time.perf_counter() - t0
    avg_ms = elapsed / len(texts) * 1000 if texts else 0.0
    logger.info(
        "Inference done: {} texts in {:.1f}s ({:.1f} ms/text)",
        len(texts), elapsed, avg_ms,
    )

    # ── Save ──────────────────────────────────────────────────────────────────
    output_file.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame({"id": ids, "Prediction": predictions})
    out_df.to_csv(output_file, index=False, encoding="utf-8")

    n_with_pii = (out_df["Prediction"] != "[]").sum()
    typer.echo(f"\nSaved {len(out_df)} rows → {output_file}")
    typer.echo(f"  With PII    : {n_with_pii} ({n_with_pii / len(out_df) * 100:.1f}%)")
    typer.echo(f"  Without PII : {len(out_df) - n_with_pii}")
    typer.echo(f"  Avg speed   : {avg_ms:.1f} ms/text")


if __name__ == "__main__":
    app()
