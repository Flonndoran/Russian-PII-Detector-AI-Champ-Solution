"""Изучить GLiNER collator и правильный формат данных."""
import inspect
import gliner.data_processing.collator as col_mod

print("Collator module exports:", [x for x in dir(col_mod) if not x.startswith("_")])

# Берём первый класс
for name in dir(col_mod):
    obj = getattr(col_mod, name)
    if inspect.isclass(obj):
        print(f"\n=== {name} ===")
        try:
            print(inspect.getsource(obj)[:2000])
        except Exception as e:
            print("  err:", e)
