"""
Compiled regex pattern library for PII recognition.

All labels match **exactly** the Russian category strings from the training
dataset (``train_dataset.tsv``).  Use the ``LABEL_*`` constants instead of
bare strings to avoid typos and to keep IDE auto-complete working.

Design principles
─────────────────
- Each pattern is wrapped in a ``PatternSpec`` with category, confidence,
  human-readable description, optional post-match validator, and priority.
- Higher ``priority`` value wins when two patterns overlap.
- Validators receive the raw matched string and return True / False.
- ``REGISTRY`` is the canonical ordered list used by ``recognizers.py``.

Label taxonomy
──────────────
All labels below correspond to the 29 Russian PII categories in the dataset.
Only the subset that can be reliably detected with regex is covered here;
the rest (ФИО, Полный адрес, Гражданство, …) require a trained NER model.

Adding a new pattern
────────────────────
    from src.rules.regex_patterns import REGISTRY, PatternSpec, LABEL_EMAIL
    import re

    REGISTRY.append(PatternSpec(
        label=LABEL_EMAIL,
        pattern=re.compile(r"<my_regex>"),
        confidence=0.9,
        description="My new pattern",
    ))
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable


# ---------------------------------------------------------------------------
# Russian label constants — exact strings from train_dataset.tsv
# ---------------------------------------------------------------------------

LABEL_EMAIL          = "Email"
LABEL_PHONE          = "Номер телефона"
LABEL_DATE_BIRTH     = "Дата рождения"
LABEL_DATE_CARD      = "Дата окончания срока действия карты"
LABEL_DATE_REG       = "Дата регистрации по месту жительства или пребывания"
LABEL_PASSPORT       = "Паспортные данные"
LABEL_SNILS          = "СНИЛС клиента"
LABEL_INN            = "Сведения об ИНН"
LABEL_ORG            = (
    "Данные об организации/юридическом лице "
    "(ИНН, КПП, ОГРН, БИК, адреса, расчётный счёт)"
)
LABEL_DRIVER_LICENSE = "Водительское удостоверение"
LABEL_CARD           = "Номер карты"
LABEL_BANK_ACCOUNT   = "Номер банковского счета"
LABEL_CVV            = "CVV/CVC"
LABEL_PIN            = "ПИН код"
LABEL_API            = "API ключи"
LABEL_OTP            = "Одноразовые коды"
LABEL_TEMP_ID        = "Временное удостоверение личности"
LABEL_BIRTH_CERT     = "Свидетельство о рождении"
LABEL_RESIDENCE      = "Серия и номер вида на жительство"


# ---------------------------------------------------------------------------
# PatternSpec
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PatternSpec:
    """Metadata wrapper around a compiled regex pattern."""

    label: str
    """Russian PII category string from the training dataset."""

    pattern: re.Pattern[str]
    """Compiled regex.  Must NOT use re.MULTILINE (offsets must be char-global)."""

    confidence: float = 1.0
    """Base confidence assigned to every match from this rule."""

    description: str = ""
    """Human-readable description, shown in reports and debug output."""

    validator: Callable[[str], bool] | None = field(
        default=None, compare=False, hash=False
    )
    """Optional post-match validation function.  Return True to accept match."""

    priority: int = 0
    """Tie-breaking priority when two patterns overlap (higher wins)."""


# ---------------------------------------------------------------------------
# Validators
# ---------------------------------------------------------------------------


def _luhn_check(number: str) -> bool:
    """Luhn algorithm for credit/debit card validation."""
    digits = [int(d) for d in re.sub(r"\D", "", number)]
    if not digits:
        return False
    odd_digits = digits[-1::-2]
    even_digits = digits[-2::-2]
    total = sum(odd_digits) + sum(
        (d * 2 - 9 if d * 2 > 9 else d * 2) for d in even_digits
    )
    return total % 10 == 0


def _snils_checksum(raw: str) -> bool:
    """Validate СНИЛС checksum (control digits match)."""
    digits = re.sub(r"\D", "", raw)
    if len(digits) != 11:
        return False
    number = digits[:9]
    control = int(digits[9:11])
    total = sum(int(d) * (9 - i) for i, d in enumerate(number))
    if total < 100:
        expected = total
    elif total in (100, 101):
        expected = 0
    else:
        expected = total % 101 % 100
    return control == expected


def _inn10_checksum(digits: str) -> bool:
    """INN 10-digit checksum."""
    w = [2, 4, 10, 3, 5, 9, 4, 6, 8]
    ctrl = sum(w[i] * int(digits[i]) for i in range(9)) % 11 % 10
    return ctrl == int(digits[9])


def _inn12_checksum(digits: str) -> bool:
    """INN 12-digit double checksum."""
    w1 = [7, 2, 4, 10, 3, 5, 9, 4, 6, 8]
    w2 = [3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8]
    c1 = sum(w1[i] * int(digits[i]) for i in range(10)) % 11 % 10
    c2 = sum(w2[i] * int(digits[i]) for i in range(11)) % 11 % 10
    return c1 == int(digits[10]) and c2 == int(digits[11])


def _inn_validator(raw: str) -> bool:
    digits = re.sub(r"\D", "", raw)
    if len(digits) == 10:
        return _inn10_checksum(digits)
    if len(digits) == 12:
        return _inn12_checksum(digits)
    return False


# ---------------------------------------------------------------------------
# Compiled patterns
# ---------------------------------------------------------------------------

# ── Email ───────────────────────────────────────────────────────────────────
_EMAIL = re.compile(
    r"(?<![^\s<(,;])"            # word boundary on the left
    r"[a-zA-Z0-9._%+\-]{1,64}"  # local part (max 64 per RFC)
    r"@"
    r"[a-zA-Z0-9.\-]{1,253}"    # domain
    r"\.[a-zA-Z]{2,}",          # TLD
    re.ASCII,
)

# ── Phone (Russian) ─────────────────────────────────────────────────────────
# Covers: +7, 8, optional (area), various separators
_PHONE_RU = re.compile(
    r"""
    (?<!\d)
    (?:
        (?:\+7|8)           # prefix
        [\s\-\(]*
        \d{3}               # area code
        [\s\-\)]*
        \d{3}               # first 3 digits
        [\s\-]*
        \d{2}               # next 2
        [\s\-]*
        \d{2}               # last 2
    )
    (?!\d)
    """,
    re.VERBOSE,
)

# International phone (non-Russian, starts with +, 7-15 digits)
_PHONE_INTL = re.compile(
    r"(?<!\d)\+(?!7\b)[1-9]\d{0,2}[\s\-]?\(?\d{1,4}\)?[\s\-]?\d{1,4}[\s\-]?\d{1,9}(?!\d)"
)

# ── Dates ───────────────────────────────────────────────────────────────────
_DATE_NUMERIC = re.compile(
    r"(?<!\d)"
    r"(?:"
    r"\d{4}[-/]\d{2}[-/]\d{2}"           # ISO 8601: YYYY-MM-DD
    r"|"
    r"\d{1,2}[.\-/]\d{1,2}[.\-/]\d{2,4}"  # DD.MM.YYYY or DD/MM/YY
    r")"
    r"(?!\d)",
    re.IGNORECASE,
)

_DATE_VERBAL_RU = re.compile(
    r"(?<!\d)\d{1,2}\s+"
    r"(?:январ[яеь]|феврал[яеь]|март[а]?|апрел[яеь]|ма[йя]"
    r"|июн[яеь]|июл[яеь]|август[а]?|сентябр[яеь]|октябр[яеь]"
    r"|ноябр[яеь]|декабр[яеь])"
    r"\s+\d{2,4}(?:\s*г\.?)?",
    re.IGNORECASE | re.UNICODE,
)

# Card expiry: MM/YY or MM/YYYY (2-digit month, slash, 2 or 4-digit year)
_DATE_CARD_EXPIRY = re.compile(
    r"(?<!\d)"
    r"(?:0[1-9]|1[0-2])"   # month 01-12
    r"/"
    r"(?:20\d{2}|\d{2})"   # year: 2000-2099 or 2-digit
    r"(?!\d)",
)

# ── Passport (Russian) ──────────────────────────────────────────────────────
# Contextual: keyword prefix (highest confidence)
_PASSPORT_RU_CTX = re.compile(
    r"(?:паспорт[а-яё]*|серия|пасп\.?)\s*"
    r"\d{2}[\s]?\d{2}"
    r"[\s]+"
    r"(?:№\s*)?"
    r"\d{6}",
    re.IGNORECASE | re.UNICODE,
)

# Bare: XX XX NNNNNN or XXXX NNNNNN (no keyword)
_PASSPORT_RU = re.compile(
    r"(?<!\d)"
    r"\d{2}[\s]?\d{2}"   # series (XX XX or XXXX)
    r"[\s]"
    r"\d{6}"             # number
    r"(?!\d)",
)

# ── SNILS ────────────────────────────────────────────────────────────────────
_SNILS = re.compile(
    r"(?<!\d)\d{3}[\s\-]\d{3}[\s\-]\d{3}[\s\-]\d{2}(?!\d)"
)

# ── INN ──────────────────────────────────────────────────────────────────────
# 10 or 12 consecutive digits, not inside longer digit runs
_INN = re.compile(
    r"(?<!\d)(?:\d{12}|\d{10})(?!\d)"
)

# ── ОГРН ─────────────────────────────────────────────────────────────────────
_OGRN = re.compile(
    r"(?<!\d)(?:\d{15}|\d{13})(?!\d)"
)

# ── Driver's license (Russian) ───────────────────────────────────────────────
# Format: XX XX XXXXXXX (2+2+6 digits with spaces)
_DRIVER_LICENSE = re.compile(
    r"(?<!\d)\d{2}[\s]\d{2}[\s]\d{6}(?!\d)"
)

# ── Credit / debit card ──────────────────────────────────────────────────────
_CREDIT_CARD = re.compile(
    r"(?<!\d)"
    r"(?:\d{4}[\s\-]){3}\d{4}"
    r"(?!\d)",
)

# ── Bank account (Russian 20-digit) ─────────────────────────────────────────
_BANK_ACCOUNT = re.compile(
    r"(?<!\d)\d{20}(?!\d)"
)

# IBAN
_IBAN = re.compile(
    r"\b[A-Z]{2}[0-9]{2}[A-Z0-9]{4}[0-9]{7}(?:[A-Z0-9]{0,16})\b"
)

# ── CVV / CVC ────────────────────────────────────────────────────────────────
# Requires keyword context to avoid false positives
_CVV_CTX = re.compile(
    r"(?:CVV2?|CVC2?|код\s+безопасности|security\s+code)"
    r"[\s:=«»\"']*"
    r"\d{3,4}"
    r"(?!\d)",
    re.IGNORECASE | re.UNICODE,
)

# ── PIN code ─────────────────────────────────────────────────────────────────
# Context-dependent: keyword + 4-6 digits
_PIN_CTX = re.compile(
    r"(?:ПИН[\s\-]?(?:код[а-я]*)?|PIN[\s\-]?(?:code)?)"
    r"[\s:=«»\"']*"
    r"\d{4,6}"
    r"(?!\d)",
    re.IGNORECASE | re.UNICODE,
)

# ── One-time codes ───────────────────────────────────────────────────────────
# Context-dependent: OTP / confirmation code + 4-8 digits
_OTP_CTX = re.compile(
    r"(?:"
    r"код\s+подтверждения"
    r"|одноразовый\s+код"
    r"|код\s+верификации"
    r"|OTP"
    r"|смс[\s\-]?код"
    r")"
    r"[\s:=«»\"']*"
    r"\d{4,8}"
    r"(?!\d)",
    re.IGNORECASE | re.UNICODE,
)

# ── API keys ─────────────────────────────────────────────────────────────────
# Telegram Bot token: {bot_id}:{token_body}
_BOT_TOKEN = re.compile(
    r"(?<![a-zA-Z0-9])"
    r"\d{8,12}"
    r":"
    r"[a-zA-Z0-9_\-]{30,60}"
    r"(?![a-zA-Z0-9_\-])",
)

# Generic API key with keyword prefix
_API_KEY_CTX = re.compile(
    r"(?:api[_\-]?key|token|secret[_\-]?key|access[_\-]?token|client[_\-]?secret)"
    r"[\s=:\"'_]*"
    r"[a-zA-Z0-9._\-/+]{16,128}"
    r"(?![a-zA-Z0-9._\-/+])",
    re.IGNORECASE,
)

# Bearer / Authorization header value
_BEARER_TOKEN = re.compile(
    r"(?:Bearer|Authorization:?\s*Bearer)\s+"
    r"[a-zA-Z0-9._\-/+]{20,512}",
    re.IGNORECASE,
)

# Long hex / base64 strings with variable-name context (e.g. bk_api_key_ABCDEF...)
_HEX_KEY_CTX = re.compile(
    r"[a-zA-Z0-9_]*(?:key|token|secret|hash|auth|cred)[a-zA-Z0-9_]*"
    r"[=:\s]+"
    r"[a-fA-F0-9]{24,}",
    re.IGNORECASE,
)

# Ethereum wallet address
_CRYPTO_ETH = re.compile(
    r"(?<![a-zA-Z0-9])0x[0-9a-fA-F]{40}(?![a-zA-Z0-9])"
)

# Bitcoin wallet address
_CRYPTO_BTC = re.compile(
    r"(?<![a-zA-Z0-9])[13][a-km-zA-HJ-NP-Z1-9]{25,34}(?![a-zA-Z0-9])"
)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

REGISTRY: list[PatternSpec] = [
    # ── Contact ─────────────────────────────────────────────────────────────
    PatternSpec(
        label=LABEL_EMAIL,
        pattern=_EMAIL,
        confidence=0.98,
        description="Email address (RFC 5321 local-part + domain)",
        priority=10,
    ),
    PatternSpec(
        label=LABEL_PHONE,
        pattern=_PHONE_RU,
        confidence=0.95,
        description="Russian mobile / landline phone number",
        priority=9,
    ),
    PatternSpec(
        label=LABEL_PHONE,
        pattern=_PHONE_INTL,
        confidence=0.85,
        description="International phone number (non-Russian prefix)",
        priority=8,
    ),
    # ── Dates ────────────────────────────────────────────────────────────────
    PatternSpec(
        label=LABEL_DATE_BIRTH,
        pattern=_DATE_VERBAL_RU,
        confidence=0.95,
        description="Russian verbal date (15 января 1990)",
        priority=6,
    ),
    PatternSpec(
        label=LABEL_DATE_BIRTH,
        pattern=_DATE_NUMERIC,
        confidence=0.80,
        description="Numeric date (DD.MM.YYYY, YYYY-MM-DD)",
        priority=5,
    ),
    PatternSpec(
        label=LABEL_DATE_CARD,
        pattern=_DATE_CARD_EXPIRY,
        confidence=0.90,
        description="Card expiry date (MM/YY or MM/YYYY)",
        priority=7,
    ),
    # ── Identity documents ───────────────────────────────────────────────────
    PatternSpec(
        label=LABEL_PASSPORT,
        pattern=_PASSPORT_RU_CTX,
        confidence=0.97,
        description="Russian passport with keyword context",
        priority=15,
    ),
    PatternSpec(
        label=LABEL_PASSPORT,
        pattern=_PASSPORT_RU,
        confidence=0.80,
        description="Russian passport series + number (bare format)",
        priority=4,
    ),
    PatternSpec(
        label=LABEL_SNILS,
        pattern=_SNILS,
        confidence=0.92,
        description="СНИЛС (XXX-XXX-XXX XX) with checksum validation",
        validator=_snils_checksum,
        priority=12,
    ),
    PatternSpec(
        label=LABEL_INN,
        pattern=_INN,
        confidence=0.90,
        description="ИНН (10 or 12 digits) with checksum validation",
        validator=_inn_validator,
        priority=12,
    ),
    PatternSpec(
        label=LABEL_ORG,
        pattern=_OGRN,
        confidence=0.80,
        description="ОГРН (13 or 15 digits)",
        priority=3,
    ),
    PatternSpec(
        label=LABEL_DRIVER_LICENSE,
        pattern=_DRIVER_LICENSE,
        confidence=0.80,
        description="Russian driver's license (XX XX XXXXXX)",
        priority=4,
    ),
    # ── Finance ──────────────────────────────────────────────────────────────
    PatternSpec(
        label=LABEL_CARD,
        pattern=_CREDIT_CARD,
        confidence=0.95,
        description="Credit / debit card number (Luhn-validated)",
        validator=_luhn_check,
        priority=11,
    ),
    PatternSpec(
        label=LABEL_BANK_ACCOUNT,
        pattern=_BANK_ACCOUNT,
        confidence=0.75,
        description="Russian bank account (20-digit)",
        priority=2,
    ),
    PatternSpec(
        label=LABEL_BANK_ACCOUNT,
        pattern=_IBAN,
        confidence=0.90,
        description="IBAN bank account number",
        priority=11,
    ),
    PatternSpec(
        label=LABEL_CVV,
        pattern=_CVV_CTX,
        confidence=0.95,
        description="CVV/CVC security code (context-dependent)",
        priority=13,
    ),
    PatternSpec(
        label=LABEL_PIN,
        pattern=_PIN_CTX,
        confidence=0.92,
        description="PIN code (context-dependent: keyword + 4-6 digits)",
        priority=12,
    ),
    # ── One-time codes ───────────────────────────────────────────────────────
    PatternSpec(
        label=LABEL_OTP,
        pattern=_OTP_CTX,
        confidence=0.90,
        description="One-time / confirmation code (context-dependent)",
        priority=11,
    ),
    # ── API keys & tokens ────────────────────────────────────────────────────
    PatternSpec(
        label=LABEL_API,
        pattern=_BOT_TOKEN,
        confidence=0.98,
        description="Telegram / generic bot token ({id}:{token})",
        priority=14,
    ),
    PatternSpec(
        label=LABEL_API,
        pattern=_BEARER_TOKEN,
        confidence=0.97,
        description="HTTP Authorization Bearer token",
        priority=13,
    ),
    PatternSpec(
        label=LABEL_API,
        pattern=_API_KEY_CTX,
        confidence=0.90,
        description="API key / secret with keyword context",
        priority=12,
    ),
    PatternSpec(
        label=LABEL_API,
        pattern=_HEX_KEY_CTX,
        confidence=0.85,
        description="Long hex/base64 string with credential keyword context",
        priority=10,
    ),
    PatternSpec(
        label=LABEL_API,
        pattern=_CRYPTO_ETH,
        confidence=0.90,
        description="Ethereum wallet address (0x...)",
        priority=9,
    ),
    PatternSpec(
        label=LABEL_API,
        pattern=_CRYPTO_BTC,
        confidence=0.85,
        description="Bitcoin wallet address",
        priority=8,
    ),
]

# ---------------------------------------------------------------------------
# Aggregate label set — all PII categories known to the project
# ---------------------------------------------------------------------------

#: Frozen set of every Russian PII label used in REGISTRY and by the models.
#: Passed to GLiNER as the target-label list.
ALL_LABELS: frozenset[str] = frozenset(spec.label for spec in REGISTRY)
