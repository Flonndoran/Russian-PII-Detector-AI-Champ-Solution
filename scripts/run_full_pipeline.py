"""
Full hybrid pipeline: Regex + SpaCy + GLiNER (fine-tuned).

Steps:
  1. Regex rules    - format-based PII (email, phone, passport, SNILS, INN ...)
  2. SpaCy          - ru_core_news_lg, fast NER (person, address, org ...)
  3. GLiNER finetuned - span-NER trained on our dataset

All three sources are merged via ConflictResolver (confidence strategy).
Output: submissions/full_pipeline.csv

Usage:
    python scripts/run_full_pipeline.py
    python scripts/run_full_pipeline.py --gliner-model models/gliner_finetuned/final
    python scripts/run_full_pipeline.py --no-spacy
"""

from __future__ import annotations

import ssl
import sys
import time
from pathlib import Path

# ── Пути ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

INPUT_FILE   = ROOT / "data" / "raw" / "private_test_dataset.csv"
OUTPUT_FILE  = ROOT / "submissions" / "full_pipeline.csv"
GLINER_MODEL = str(ROOT / "models" / "gliner_finetuned" / "final")
SPACY_MODEL  = "ru_core_news_lg"
BATCH_SIZE   = 16       # меньше батч → меньше RAM для GLiNER на CPU
GLINER_THRESHOLD = 0.3

# ── Флаги (можно менять здесь или передать аргументом) ───────────────────────
USE_RULES  = True
USE_SPACY  = True   # False если ru_core_news_lg ещё не скачана
USE_GLINER = True

# ---------------------------------------------------------------------------

def _disable_ssl() -> None:
    try:
        ssl._create_default_https_context = ssl._create_unverified_context  # type: ignore
    except Exception:
        pass
    try:
        import urllib3
        urllib3.disable_warnings()
    except Exception:
        pass


def main() -> None:
    import argparse
    import pandas as pd
    from tqdm import tqdm
    from loguru import logger

    parser = argparse.ArgumentParser(description="Regex + SpaCy + GLiNER pipeline")
    parser.add_argument("--input-file",   default=str(INPUT_FILE))
    parser.add_argument("--output-file",  default=str(OUTPUT_FILE))
    parser.add_argument("--gliner-model", default=GLINER_MODEL)
    parser.add_argument("--spacy-model",  default=SPACY_MODEL)
    parser.add_argument("--batch-size",   type=int, default=BATCH_SIZE)
    parser.add_argument("--threshold",    type=float, default=GLINER_THRESHOLD)
    parser.add_argument("--no-rules",     action="store_true")
    parser.add_argument("--no-spacy",     action="store_true")
    parser.add_argument("--no-gliner",    action="store_true")
    args = parser.parse_args()

    _disable_ssl()

    use_rules  = USE_RULES  and not args.no_rules
    use_spacy  = USE_SPACY  and not args.no_spacy
    use_gliner = USE_GLINER and not args.no_gliner

    print("=" * 62)
    print("  Full pipeline: Regex + SpaCy + GLiNER")
    print("=" * 62)
    print(f"  Input    : {args.input_file}")
    print(f"  Output   : {args.output_file}")
    print(f"  Regex    : {'on' if use_rules else 'off'}")
    print(f"  SpaCy    : {'on: ' + args.spacy_model if use_spacy else 'off'}")
    print(f"  GLiNER   : {'on: ' + args.gliner_model if use_gliner else 'off'}")
    print(f"  Threshold: {args.threshold}")
    print(f"  Batch    : {args.batch_size}")
    print("=" * 62)

    # ── Загрузка данных ───────────────────────────────────────────────────────
    sep = "\t" if args.input_file.endswith((".tsv", ".tab")) else ","
    df  = pd.read_csv(args.input_file, sep=sep, encoding="utf-8")
    texts: list[str] = df["text"].fillna("").tolist()
    ids   = df["id"].tolist()
    print(f"Loaded {len(texts)} rows.")

    # ── Компоненты ────────────────────────────────────────────────────────────
    from src.pipeline.predictor import HybridPredictor, PredictorConfig
    from src.pipeline.conflict_resolver import ResolverConfig, OverlapStrategy

    rules  = None
    models = []

    if use_rules:
        from src.rules.recognizers import RulesPipeline
        rules = RulesPipeline()
        logger.info("Regex: {} recognizers", len(rules._recognizers))

    if use_spacy:
        try:
            from src.models.spacy_adapter import SpaCyAdapter, SpaCyConfig
            spacy_adapter = SpaCyAdapter(SpaCyConfig(model_name=args.spacy_model))
            # Пробная загрузка, чтобы поймать ошибку заранее
            spacy_adapter._ensure_loaded()
            models.append(spacy_adapter)
            logger.info("SpaCy загружена: {}", args.spacy_model)
        except OSError as e:
            print(f"\n[WARN] SpaCy model not found: {e}")
            print("       Run: python -m spacy download ru_core_news_lg")
            print("       Continuing without SpaCy.\n")

    if use_gliner:
        from src.models.gliner_adapter import GLiNERAdapter, GLiNERConfig
        gliner = GLiNERAdapter(
            GLiNERConfig(
                model_name_or_path=args.gliner_model,
                threshold=args.threshold,
            )
        )
        models.append(gliner)
        logger.info("GLiNER: {}", args.gliner_model)

    # ── Режим ─────────────────────────────────────────────────────────────────
    if rules and models:
        mode = "hybrid"
    elif rules:
        mode = "rules_only"
    elif models:
        mode = "model_only"
    else:
        print("Error: all components disabled.")
        sys.exit(1)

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
        models=models if models else None,
        config=pred_cfg,
    )
    print(f"\nPredictor: {predictor}\n")

    # ── Инференс ─────────────────────────────────────────────────────────────
    predictions: list[str] = []
    t0 = time.perf_counter()
    bs = args.batch_size
    batches = [texts[i:i + bs] for i in range(0, len(texts), bs)]

    for batch in tqdm(batches, desc="Predicting", unit="batch"):
        batch_results = predictor.batch_predict(batch)
        for spans in batch_results:
            if spans:
                pred_str = repr([(s.start, s.end, s.label) for s in spans])
            else:
                pred_str = "[]"
            predictions.append(pred_str)

    elapsed = time.perf_counter() - t0
    avg_ms  = elapsed / len(texts) * 1000 if texts else 0.0
    print(f"\nDone: {len(texts)} texts in {elapsed:.1f}s ({avg_ms:.1f} ms/text)")

    # ── Сохранение ───────────────────────────────────────────────────────────
    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame({"id": ids, "Prediction": predictions})
    out_df.to_csv(out_path, index=False, encoding="utf-8")

    n_pii = (out_df["Prediction"] != "[]").sum()
    print(f"Saved -> {out_path}")
    print(f"  With PII    : {n_pii} ({n_pii / len(out_df) * 100:.1f}%)")
    print(f"  Without PII : {len(out_df) - n_pii}")
    print(f"  Speed       : {avg_ms:.1f} ms/text")


if __name__ == "__main__":
    main()
