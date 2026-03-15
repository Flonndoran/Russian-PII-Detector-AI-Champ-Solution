# Russian PII Detector — Kaggle Competition Solution

Production-ready pipeline для обнаружения персональных данных (ПДн) в русскоязычных текстах.  
Решение соревнования на Kaggle: задача NER с оценкой по **строгому micro-F1** (span + категория должны совпасть точно).

---

## Результаты

| Модель | Precision | Recall | F1 |
|--------|-----------|--------|----|
| GLiNER fine-tuned (`urchade/gliner_multi-v2.1`, 5 эпох) | 0.890 | 0.884 | **0.887** |
| Regex baseline | — | — | — |

---

## Архитектура пайплайна

```
Текст
  │
  ├─► Regex Rules        (email, телефон, паспорт, СНИЛС, ИНН, карта...)
  │
  ├─► SpaCy NER          (ru_core_news_lg — ФИО, адрес, организация)
  │
  └─► GLiNER fine-tuned  (span-NER, дообученная на 30 классах ПДн)
        │
        ▼
  ConflictResolver       (убирает пересечения, стратегия confidence)
        │
        ▼
  BoundaryRefiner        (уточняет границы спанов)
        │
        ▼
  [(start, end, "Категория"), ...]
```

---

## 30 классов ПДн

| Группа | Классы |
|--------|--------|
| Личность | ФИО, Место рождения, Дата рождения, Гражданство и названия стран |
| Документы | Паспортные данные, СНИЛС клиента, Сведения об ИНН, Водительское удостоверение, Свидетельство о рождении, Серия и номер вида на жительство, Временное удостоверение личности, Разрешение на работу / визу |
| Контакты | Номер телефона, Email |
| Адрес | Полный адрес, Дата регистрации по месту жительства или пребывания |
| Финансы | Номер карты, CVV/CVC, Дата окончания срока действия карты, Имя держателя карты, Номер банковского счета, ПИН код, Содержимое магнитной полосы, Наименование банка |
| Организация | Данные об организации/юридическом лице (ИНН, КПП, ОГРН, БИК, адреса, расчётный счёт), Данные об автомобиле клиента |
| Доступ | API ключи, Пароли, Одноразовые коды, Кодовые слова |

---

## Структура проекта

```
AI Champ/
├── data/
│   └── raw/
│       ├── train_dataset.tsv          # обучающая выборка (8288 строк)
│       └── private_test_dataset.csv   # тестовая выборка (3552 строки)
│
├── models/
│   ├── gliner_pretrained/             # базовая GLiNER (urchade/gliner_multi-v2.1)
│   └── gliner_finetuned/final/        # дообученная GLiNER (F1=0.887)
│       ├── pytorch_model.bin
│       ├── gliner_config.json
│       ├── labels.json
│       ├── metrics.json
│       └── tokenizer*.json
│
├── submissions/
│   ├── rules_baseline.csv             # только regex
│   ├── full_pipeline.csv              # regex + SpaCy + GLiNER
│   └── gliner_t05.csv                 # GLiNER + regex, threshold=0.5
│
├── notebooks/
│   ├── 02_error_analysis.ipynb        # анализ ошибок
│   ├── 03_threshold_tuning.ipynb      # подбор threshold
│   └── 04_train_gliner_colab.ipynb    # обучение GLiNER в Google Colab
│
├── src/
│   ├── data/
│   │   ├── loaders.py                 # загрузка TSV/CSV
│   │   ├── preprocess.py              # EntitySpan, парсинг аннотаций
│   │   └── label_mapping.py           # маппинг меток
│   ├── eval/
│   │   ├── strict_f1.py               # строгий micro-F1
│   │   ├── per_class_report.py        # отчёт по классам
│   │   └── error_buckets.py           # категоризация ошибок
│   ├── rules/
│   │   ├── regex_patterns.py          # паттерны и константы меток
│   │   ├── recognizers.py             # RulesPipeline
│   │   └── postprocess.py             # постобработка regex-спанов
│   ├── models/
│   │   ├── base.py                    # BaseNerModel, ModelSpan
│   │   ├── gliner_adapter.py          # GLiNERAdapter
│   │   ├── spacy_adapter.py           # SpaCyAdapter
│   │   ├── tokencls_adapter.py        # HuggingFace TokenCls
│   │   ├── train_gliner.py            # обучение GLiNER
│   │   └── train_tokencls.py          # обучение TokenCls
│   ├── pipeline/
│   │   ├── predictor.py               # HybridPredictor (главный оркестратор)
│   │   ├── conflict_resolver.py       # ConflictResolver
│   │   └── boundary_refiner.py        # BoundaryRefiner
│   ├── serving/
│   │   └── cli.py                     # PredictorFactory, SubmissionPipeline
│   └── tuning/
│       └── thresholds.py              # подбор threshold
│
├── scripts/
│   ├── run_full_pipeline.py           # ГЛАВНЫЙ СКРИПТ — запуск пайплайна
│   ├── make_submission.py             # генерация submission
│   ├── make_submission_spacy_gliner.py
│   ├── train.py                       # обучение TokenCls
│   ├── train_gliner.py                # обучение GLiNER
│   ├── evaluate.py                    # оценка на train данных
│   └── integrate_model.py             # интеграция модели из Colab
│
├── configs/
│   ├── gliner_hybrid.yaml
│   └── thresholds.json
│
├── tests/                             # unit + integration тесты
└── pyproject.toml
```

---

## Быстрый старт

### Установка

```bash
pip install -e ".[dev]"
pip install spacy gliner
python -m spacy download ru_core_news_lg
```

### Генерация submission

**Лучший вариант (GLiNER fine-tuned + Regex):**
```bash
python scripts/run_full_pipeline.py \
    --gliner-model models/gliner_finetuned/final \
    --no-spacy \
    --threshold 0.5 \
    --output-file submissions/gliner_rules_only.csv
```

**Полный пайплайн (Regex + SpaCy + GLiNER):**
```bash
python scripts/run_full_pipeline.py \
    --gliner-model models/gliner_finetuned/final \
    --threshold 0.5 \
    --output-file submissions/full_pipeline.csv
```

**Только Regex (быстрый baseline):**
```bash
python scripts/make_submission.py \
    --input-file data/raw/private_test_dataset.csv \
    --output-file submissions/rules_baseline.csv \
    --mode rules_only
```

### Оценка на train данных

```bash
python scripts/evaluate.py \
    --model-path models/gliner_finetuned/final \
    --model-type gliner
```

### Обучение GLiNER

**Локально (CPU, медленно):**
```bash
python scripts/train_gliner.py \
    --train-file data/raw/train_dataset.tsv \
    --model-name urchade/gliner_multi-v2.1 \
    --output-dir models/gliner_finetuned \
    --epochs 5 --lr 5e-6 --batch-size 8
```

**В Google Colab (GPU, рекомендуется):**  
Открой `notebooks/04_train_gliner_colab.ipynb`, загрузи в Colab, запусти все ячейки.  
После обучения скачай `gliner_finetuned_final.zip` и распакуй в `models/gliner_finetuned/final/`.

---

## Формат данных

**Вход (`train_dataset.tsv`):**
```
id  text                                        entities
0   Позвоните Ивану Петрову по +7 999 123-45-67 [(10, 22, 'ФИО'), (27, 43, 'Номер телефона')]
```

**Выход (submission CSV):**
```csv
id,Prediction
0,"[(10, 22, 'ФИО'), (27, 43, 'Номер телефона')]"
1,[]
```

---

## Метрика оценки

**Строгий micro-F1** — спан засчитывается как верный только если совпадают все три поля: `start`, `end`, `label`.

```
Precision = |TP| / |predicted|
Recall    = |TP| / |gold|
F1        = 2 * P * R / (P + R)
```

---

## Ключевые технические решения

| Компонент | Описание |
|-----------|----------|
| **GLiNER** | Span-based NER модель, принимает произвольные метки на inference. Не требует фиксированного словаря классов. |
| **Regex Rules** | Высокоточные паттерны для форматных ПДн (телефон, email, СНИЛС, ИНН, номер карты). Валидаторы Луна, контрольных сумм. |
| **ConflictResolver** | Жадный алгоритм устранения пересечений спанов. Стратегии: confidence, longest, label_priority. |
| **BoundaryRefiner** | Уточнение границ спанов по пунктуации и токенам. |
| **Sliding Window** | Обработка длинных текстов через GLiNER `split_length=384`. |

---

## Тесты

```bash
pytest tests/ -v
```

---

## Переменные окружения

Скопируй `.env.example` в `.env`:

```
LOG_LEVEL=INFO
MODEL_PATH=models/gliner_finetuned/final
```
