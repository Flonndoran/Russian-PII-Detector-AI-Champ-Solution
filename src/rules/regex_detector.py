"""
Regex-based PII detector for high-precision, low-latency detection.

Covers patterns that are structurally well-defined:
    - PHONE (Russian mobile / landline)
    - EMAIL
    - IP_ADDRESS (v4 / v6)
    - SNILS
    - INN (10- and 12-digit)
    - CREDIT_CARD (Luhn-validated)
    - PASSPORT (Russian, series + number)
    - DATE_OF_BIRTH / DATE
    - URL

Extend by adding entries to PATTERNS below.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.rules.base import BaseDetector
from src.schema.categories import PiiCategory
from src.schema.entities import Entity
from src.utils.text import normalize_text, resolve_overlaps


@dataclass
class PatternRule:
    category: PiiCategory
    pattern: re.Pattern[str]
    # Optional post-match validator (e.g. Luhn check for credit cards)
    validator: object | None = field(default=None, repr=False)


def _luhn_check(number: str) -> bool:
    digits = [int(d) for d in re.sub(r"\D", "", number)]
    odd_digits = digits[-1::-2]
    even_digits = digits[-2::-2]
    total = sum(odd_digits) + sum(
        (d * 2 - 9 if d * 2 > 9 else d * 2) for d in even_digits
    )
    return total % 10 == 0


# ---------------------------------------------------------------------------
# Pattern registry
# ---------------------------------------------------------------------------

_PHONE_RE = re.compile(
    r"""
    (?<!\d)
    (?:\+7|8)[\s\-\(]*
    \d{3}[\s\-\)]*
    \d{3}[\s\-]*
    \d{2}[\s\-]*
    \d{2}
    (?!\d)
    """,
    re.VERBOSE,
)

_EMAIL_RE = re.compile(
    r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
)

_IPV4_RE = re.compile(
    r"(?<!\d)(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)(?!\d)"
)

_URL_RE = re.compile(
    r"https?://[^\s\"'>]+"
    r"|(?:www\.)[^\s\"'>]+",
    re.IGNORECASE,
)

_SNILS_RE = re.compile(
    r"(?<!\d)\d{3}[\s\-]\d{3}[\s\-]\d{3}[\s\-]\d{2}(?!\d)"
)

_INN_RE = re.compile(
    r"(?<!\d)\d{10}(?!\d)|(?<!\d)\d{12}(?!\d)"
)

_CREDIT_CARD_RE = re.compile(
    r"(?<!\d)(?:\d{4}[\s\-]){3}\d{4}(?!\d)"
)

_PASSPORT_RU_RE = re.compile(
    r"(?<!\d)\d{4}[\s]\d{6}(?!\d)"
)

_DATE_RE = re.compile(
    r"(?<!\d)"
    r"(?:\d{1,2}[.\/\-]\d{1,2}[.\/\-]\d{2,4}"
    r"|\d{1,2}\s+(?:январ[яеь]|феврал[яеь]|март[а]?|апрел[яеь]|ма[йя]|"
    r"июн[яеь]|июл[яеь]|август[а]?|сентябр[яеь]|октябр[яеь]|ноябр[яеь]|"
    r"декабр[яеь])\s+\d{2,4})"
    r"(?!\d)",
    re.IGNORECASE,
)

PATTERNS: list[PatternRule] = [
    PatternRule(category=PiiCategory.PHONE, pattern=_PHONE_RE),
    PatternRule(category=PiiCategory.EMAIL, pattern=_EMAIL_RE),
    PatternRule(category=PiiCategory.IP_ADDRESS, pattern=_IPV4_RE),
    PatternRule(category=PiiCategory.URL, pattern=_URL_RE),
    PatternRule(category=PiiCategory.SNILS, pattern=_SNILS_RE),
    PatternRule(category=PiiCategory.INN, pattern=_INN_RE),
    PatternRule(
        category=PiiCategory.CREDIT_CARD,
        pattern=_CREDIT_CARD_RE,
        validator=_luhn_check,
    ),
    PatternRule(category=PiiCategory.PASSPORT, pattern=_PASSPORT_RU_RE),
    PatternRule(category=PiiCategory.DATE, pattern=_DATE_RE),
]


class RegexDetector(BaseDetector):
    """Fast structural PII detector based on compiled regular expressions."""

    name = "regex"

    def __init__(self, patterns: list[PatternRule] | None = None) -> None:
        self._patterns = patterns if patterns is not None else PATTERNS

    def detect(self, text: str) -> list[Entity]:
        text = normalize_text(text)
        raw_spans: list[tuple[int, int, str]] = []

        for rule in self._patterns:
            for match in rule.pattern.finditer(text):
                surface = match.group()
                if rule.validator is not None and not rule.validator(surface):  # type: ignore[call-arg]
                    continue
                raw_spans.append((match.start(), match.end(), rule.category.value))

        resolved = resolve_overlaps(raw_spans, strategy="longest")

        return [
            Entity(
                start=start,
                end=end,
                category=PiiCategory(category),
                text=text[start:end],
                confidence=1.0,
                source=self.name,
            )
            for start, end, category in resolved
        ]
