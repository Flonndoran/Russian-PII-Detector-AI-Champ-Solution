"""Найти как получить collator из GLiNER модели."""
import inspect
from gliner import GLiNER

# Смотрим методы модели связанные с data/collator
model_src = inspect.getsource(GLiNER)
collator_lines = []
for i, line in enumerate(model_src.split('\n')):
    if any(kw in line.lower() for kw in ['collat', 'data_collator', 'get_data', 'processor']):
        collator_lines.append(f"{i:4d}: {line}")

for l in collator_lines[:40]:
    print(l)

print("\n--- GLiNER methods with 'collat'/'data'/'processor' ---")
for name in dir(GLiNER):
    if any(kw in name.lower() for kw in ['collat', 'data_collator', 'processor']):
        print(f"  {name}")
