from src.rules.base import BaseDetector
from src.rules.postprocess import (
    deduplicate,
    merge_adjacent,
    postprocess,
    resolve_overlaps,
    trim_punctuation,
    trim_whitespace,
)
from src.rules.recognizers import (
    ApiKeyRecognizer,
    BaseRecognizer,
    CardRecognizer,
    DateRecognizer,
    DocumentRecognizer,
    EmailRecognizer,
    OtpRecognizer,
    PassportRecognizer,
    PatternRecognizer,
    PhoneRecognizer,
    RecognizedSpan,
    RulesPipeline,
)
from src.rules.regex_detector import RegexDetector
from src.rules.regex_patterns import REGISTRY, PatternSpec

__all__ = [
    # legacy interface
    "BaseDetector",
    "RegexDetector",
    # patterns
    "PatternSpec",
    "REGISTRY",
    # recognizers
    "BaseRecognizer",
    "PatternRecognizer",
    "RecognizedSpan",
    "RulesPipeline",
    "EmailRecognizer",
    "PhoneRecognizer",
    "DateRecognizer",
    "PassportRecognizer",
    "DocumentRecognizer",
    "CardRecognizer",
    "ApiKeyRecognizer",
    "OtpRecognizer",
    # postprocess
    "postprocess",
    "trim_whitespace",
    "trim_punctuation",
    "deduplicate",
    "resolve_overlaps",
    "merge_adjacent",
]
