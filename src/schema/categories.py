"""
PII category taxonomy for Russian-language texts.

Each member of PiiCategory is a string label that appears verbatim in
Entity.category and in BIO tags (B-PERSON_NAME, I-PERSON_NAME, …).

Groups are defined as frozensets to enable fast membership tests:
    if category in DOCUMENT_CATEGORIES: ...
"""

from __future__ import annotations

from enum import StrEnum
from typing import Final


class PiiCategory(StrEnum):
    """Exhaustive list of detectable PII categories."""

    # ── Person ────────────────────────────────────────────────────────────
    PERSON_NAME = "PERSON_NAME"
    PERSON_NAME_INITIALS = "PERSON_NAME_INITIALS"

    # ── Contact ───────────────────────────────────────────────────────────
    PHONE = "PHONE"
    EMAIL = "EMAIL"
    MESSENGER = "MESSENGER"

    # ── Location / Address ────────────────────────────────────────────────
    ADDRESS = "ADDRESS"
    LOCATION = "LOCATION"

    # ── Identity documents ────────────────────────────────────────────────
    PASSPORT = "PASSPORT"
    SNILS = "SNILS"
    INN = "INN"
    OGRN = "OGRN"
    DRIVER_LICENSE = "DRIVER_LICENSE"
    BIRTH_CERTIFICATE = "BIRTH_CERTIFICATE"

    # ── Finance ───────────────────────────────────────────────────────────
    CREDIT_CARD = "CREDIT_CARD"
    BANK_ACCOUNT = "BANK_ACCOUNT"
    CRYPTO_WALLET = "CRYPTO_WALLET"

    # ── Digital identifiers ───────────────────────────────────────────────
    IP_ADDRESS = "IP_ADDRESS"
    URL = "URL"
    COOKIE = "COOKIE"
    DEVICE_ID = "DEVICE_ID"

    # ── Biographic / demographic ──────────────────────────────────────────
    DATE_OF_BIRTH = "DATE_OF_BIRTH"
    AGE = "AGE"
    NATIONALITY = "NATIONALITY"
    MEDICAL_DATA = "MEDICAL_DATA"

    # ── Employment ────────────────────────────────────────────────────────
    EMPLOYER = "EMPLOYER"
    JOB_TITLE = "JOB_TITLE"
    SALARY = "SALARY"

    # ── Generic (often co-occur with PII) ─────────────────────────────────
    DATE = "DATE"
    MONEY = "MONEY"


# ---------------------------------------------------------------------------
# Semantic groupings
# ---------------------------------------------------------------------------

PERSON_CATEGORIES: Final[frozenset[PiiCategory]] = frozenset(
    {PiiCategory.PERSON_NAME, PiiCategory.PERSON_NAME_INITIALS}
)

CONTACT_CATEGORIES: Final[frozenset[PiiCategory]] = frozenset(
    {PiiCategory.PHONE, PiiCategory.EMAIL, PiiCategory.MESSENGER}
)

ADDRESS_CATEGORIES: Final[frozenset[PiiCategory]] = frozenset(
    {PiiCategory.ADDRESS, PiiCategory.LOCATION}
)

DOCUMENT_CATEGORIES: Final[frozenset[PiiCategory]] = frozenset(
    {
        PiiCategory.PASSPORT,
        PiiCategory.SNILS,
        PiiCategory.INN,
        PiiCategory.OGRN,
        PiiCategory.DRIVER_LICENSE,
        PiiCategory.BIRTH_CERTIFICATE,
    }
)

FINANCE_CATEGORIES: Final[frozenset[PiiCategory]] = frozenset(
    {
        PiiCategory.CREDIT_CARD,
        PiiCategory.BANK_ACCOUNT,
        PiiCategory.CRYPTO_WALLET,
    }
)

DIGITAL_CATEGORIES: Final[frozenset[PiiCategory]] = frozenset(
    {
        PiiCategory.IP_ADDRESS,
        PiiCategory.URL,
        PiiCategory.COOKIE,
        PiiCategory.DEVICE_ID,
    }
)

BIO_CATEGORIES: Final[frozenset[PiiCategory]] = frozenset(
    {
        PiiCategory.DATE_OF_BIRTH,
        PiiCategory.AGE,
        PiiCategory.NATIONALITY,
        PiiCategory.MEDICAL_DATA,
    }
)

EMPLOYMENT_CATEGORIES: Final[frozenset[PiiCategory]] = frozenset(
    {PiiCategory.EMPLOYER, PiiCategory.JOB_TITLE, PiiCategory.SALARY}
)

GENERIC_CATEGORIES: Final[frozenset[PiiCategory]] = frozenset(
    {PiiCategory.DATE, PiiCategory.MONEY}
)

ALL_CATEGORIES: Final[frozenset[PiiCategory]] = frozenset(PiiCategory)

# ---------------------------------------------------------------------------
# BIO label helpers
# ---------------------------------------------------------------------------

# Ordered list of categories (stable for label-id mapping in models)
CATEGORY_LIST: Final[list[PiiCategory]] = sorted(ALL_CATEGORIES, key=lambda c: c.value)

# B-/I-/O label set used for token classification
BIO_LABELS: Final[list[str]] = ["O"] + [
    prefix + cat.value for cat in CATEGORY_LIST for prefix in ("B-", "I-")
]

LABEL2ID: Final[dict[str, int]] = {label: idx for idx, label in enumerate(BIO_LABELS)}
ID2LABEL: Final[dict[int, str]] = {idx: label for label, idx in LABEL2ID.items()}
