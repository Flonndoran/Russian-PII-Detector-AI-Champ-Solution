"""
Запуск гибридного предсказания:
  - Rules (regex) — src/rules/
  - GLiNER pretrained (без дообучения) — models/gliner_pretrained/
Объединяет оба источника через HybridPredictor и сохраняет submission.
"""
import os
import sys
import pathlib

# Чтобы работали импорты из src/
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import ssl
import urllib3
ssl._create_default_https_context = ssl._create_unverified_context
urllib3.disable_warnings()
os.environ["HF_HUB_DISABLE_SSL_VERIFICATION"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import ast
import pandas as pd
from loguru import logger
from tqdm import tqdm

from src.rules.recognizers import RulesPipeline
from src.models.gliner_adapter import GLiNERAdapter, GLiNERConfig
from src.pipeline.predictor import HybridPredictor, PredictorConfig
from src.rules.regex_patterns import ALL_LABELS

# ── Пути ──────────────────────────────────────────────────────────────────
INPUT_FILE  = pathlib.Path("data/raw/private_test_dataset.csv")
OUTPUT_FILE = pathlib.Path("submissions/gliner_pretrained_hybrid.csv")
MODEL_PATH  = pathlib.Path("models/gliner_pretrained")

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

# ── Загрузка тестового файла ───────────────────────────────────────────────
logger.info("Loading test file: {}", INPUT_FILE)
df = pd.read_csv(INPUT_FILE, dtype=str, na_filter=False)
logger.info("Columns: {}", list(df.columns))
logger.info("Rows: {}", len(df))

# Находим колонку с текстом
text_col = None
for candidate in ["text", "Text", "TEXT"]:
    if candidate in df.columns:
        text_col = candidate
        break
if text_col is None:
    # берём первую не-id колонку
    text_col = [c for c in df.columns if c.lower() not in ("id", "index")][0]
logger.info("Text column: '{}'", text_col)

# ── Строим pipeline ─────────────────────────────────────────────────────────
logger.info("Building rules pipeline...")
rules = RulesPipeline()

logger.info("Loading GLiNER from: {}", MODEL_PATH)
gliner_cfg = GLiNERConfig(
    model_name_or_path=str(MODEL_PATH),
    labels=sorted(ALL_LABELS),   # все метки проекта
    threshold=0.4,
    device="cpu",
    batch_size=8,
    flat_ner=True,
    multi_label=False,
    min_score=0.3,
)
model = GLiNERAdapter(gliner_cfg)

predictor = HybridPredictor(
    rules=rules,
    model=model,
    config=PredictorConfig(mode="hybrid", refine_boundaries=True),
)
logger.info("Pipeline ready.")

# ── Предсказания ────────────────────────────────────────────────────────────
predictions = []
texts = df[text_col].tolist()

logger.info("Running predictions on {} texts...", len(texts))
BATCH = 16
for i in tqdm(range(0, len(texts), BATCH), desc="Predicting"):
    batch = texts[i : i + BATCH]
    batch_spans = predictor.batch_predict(batch)
    for spans in batch_spans:
        tuples = sorted(
            [(s.start, s.end, s.label) for s in spans],
            key=lambda x: (x[0], x[1], x[2]),
        )
        predictions.append(str(tuples) if tuples else "[]")

# ── Сохранение ──────────────────────────────────────────────────────────────
out_df = pd.DataFrame({"id": df.get("id", pd.Series(range(len(df)))), "Prediction": predictions})
out_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

logger.info("Saved {} rows → {}", len(out_df), OUTPUT_FILE)

# Статистика
non_empty = sum(1 for p in predictions if p != "[]")
logger.info("Non-empty predictions: {}/{} ({:.1f}%)", non_empty, len(predictions), 100 * non_empty / len(predictions))
logger.info("Sample predictions:")
for i, (t, p) in enumerate(zip(texts[:3], predictions[:3])):
    logger.info("  [{}] text[:60]='{}...' → {}", i, t[:60], p[:120])
