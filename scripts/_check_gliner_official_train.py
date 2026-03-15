"""Воспроизвести официальный пример обучения GLiNER."""
from gliner import GLiNER
from gliner.data_processing.collator import SpanDataCollator
from gliner.training import Trainer, TrainingArguments

# Загружаем модель
model = GLiNER.from_pretrained("models/gliner_pretrained", local_files_only=True)
print("Model loaded, config type:", type(model.config).__name__)
print("Model config attrs:", [a for a in dir(model.config) if not a.startswith('_')][:20])

# Получаем data_collator из модели
print("\nModel attributes related to data:")
for attr in dir(model):
    if any(kw in attr.lower() for kw in ['data', 'collat', 'processor', 'collator']):
        print(f"  model.{attr} = {type(getattr(model, attr, None)).__name__}")
