"""Правильная настройка GLiNER Trainer с data_collator."""
import inspect
from gliner import GLiNER
from gliner.training import Trainer

# Смотрим как Trainer создаёт data_collator по умолчанию
src = inspect.getsource(Trainer)
# Ищем строки с collator
for i, line in enumerate(src.split('\n')):
    if 'collat' in line.lower() or 'data_collator' in line.lower():
        print(f"{i:4d}: {line}")
