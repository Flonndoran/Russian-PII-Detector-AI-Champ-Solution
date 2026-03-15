"""Сигнатура _create_data_collator и пример правильного обучения."""
import inspect
from gliner import GLiNER

model = GLiNER.from_pretrained("models/gliner_pretrained", local_files_only=True)

# Смотрим сигнатуру
print("=== _create_data_collator ===")
print(inspect.signature(model._create_data_collator))

print("\n=== _create_data_processor ===")
print(inspect.signature(model._create_data_processor))

# Создаём collator
collator = model._create_data_collator()
print("\nCollator type:", type(collator).__name__)
print("Collator sig:", inspect.signature(collator.__call__))
