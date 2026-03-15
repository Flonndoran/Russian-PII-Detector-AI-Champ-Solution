"""
NER model adapter layer.

Public API
──────────
    BaseNerModel      — abstract interface for all NER adapters
    ModelSpan         — universal output type
    BioDecoder        — BIO tag sequence → ModelSpan decoder
    decode_bio_tags   — functional convenience wrapper
    TokenClsConfig    — configuration dataclass for the HF adapter
    TokenClsLoader    — tokenizer + model loader (injectable for tests)
    TokenClsAdapter   — HuggingFace AutoModelForTokenClassification adapter
    GLiNERConfig      — configuration dataclass for the GLiNER adapter
    GLiNERAdapter     — GLiNER span-prediction model adapter

Utility modules (importable directly when needed)
──────────────────────────────────────────────────
    src.models.offset_utils — token-offset alignment helpers
    src.models.bio_decoder  — BIO decoding logic
"""

from src.models.base import BaseNerModel, ModelSpan
from src.models.bio_decoder import BioDecoder, decode_bio_tags
from src.models.gliner_adapter import GLiNERAdapter, GLiNERConfig
from src.models.spacy_adapter import SpaCyAdapter, SpaCyConfig
from src.models.tokencls_adapter import TokenClsAdapter, TokenClsConfig, TokenClsLoader

__all__ = [
    "BaseNerModel",
    "ModelSpan",
    "BioDecoder",
    "decode_bio_tags",
    "TokenClsAdapter",
    "TokenClsConfig",
    "TokenClsLoader",
    "GLiNERAdapter",
    "GLiNERConfig",
    "SpaCyAdapter",
    "SpaCyConfig",
]
