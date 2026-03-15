"""Быстрый тест загрузки GLiNER из локальной папки."""
from gliner import GLiNER

print("Loading model from local folder...")
m = GLiNER.from_pretrained("models/gliner_pretrained", local_files_only=True)
print("Model loaded OK!")

ents = m.predict_entities(
    "Ivan Petrov, passport 1234 567890, phone +7-916-111-22-33",
    ["person name", "passport", "phone number"],
    threshold=0.3,
)
print("Entities:", ents)
