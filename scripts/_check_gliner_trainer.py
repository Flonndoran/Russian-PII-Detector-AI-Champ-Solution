"""Проверяем формат данных и collator для GLiNER Trainer v0.2.25."""
import inspect
import pathlib
from gliner import GLiNER
from gliner.training import Trainer

gliner_path = pathlib.Path(inspect.getfile(GLiNER)).parent
print("GLiNER path:", gliner_path)

# Находим training файлы
for f in gliner_path.rglob("*.py"):
    if any(kw in f.name.lower() for kw in ["train", "collat", "data"]):
        print(" -", f.relative_to(gliner_path))

# Смотрим data_collator
training_path = gliner_path / "training"
if training_path.exists():
    for f in training_path.iterdir():
        print("  training/", f.name)

# Смотрим сигнатуру Trainer.__init__
sig = inspect.signature(Trainer.__init__)
print("\nTrainer params:", list(sig.parameters.keys()))

# Ищем collator в training модуле
import gliner.training as gt
print("\ntraining module attrs:", [x for x in dir(gt) if not x.startswith("_")])
