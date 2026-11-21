"""Feature contract ``invoice-features-v2``.

This module is the single implementation of "invoice + supplier history -> features".
Notebooks, the synthetic generator and the Model API all import it from here.

Raw invoice fields (mirroring the app's ``Invoice``):

* ``supplierName`` (str)
* ``amountPesos`` (int)
* ``issuedOn`` (``date`` or ISO ``YYYY-MM-DD`` string)
* ``dueOn`` (``date`` or ISO string)
* ``createdAt`` (``datetime`` or ISO string; naive values are treated as UTC)
* ``businessStatus`` (``PENDING``, ``APPROVED``, ``REJECTED`` or ``CANCELLED``)
* ``decidedAt`` (optional, prior invoices only; ``datetime`` or ISO string): when the status
  left ``PENDING``. See "Point-in-time decisions" below.

Target: ``rejected`` is 1 when ``businessStatus == "REJECTED"`` and 0 otherwise.
Only resolved invoices (APPROVED or REJECTED) make sense as training rows.

Point-in-time rule
------------------
``prior_invoices`` are the invoices of the same supplier in the same scope (the caller
filters by scope). Priors whose ``supplier_key`` differs from the invoice's are ignored
defensively, so every prior must carry ``supplierName``. Any prior whose ``createdAt`` is greater than or equal to
the ``createdAt`` of the invoice is ignored, so adding later invoices never changes the
features of an earlier one. Equal timestamps are ignored on purpose (conservative).

Point-in-time decisions
-----------------------
``compute_features`` expects the statuses of the prior invoices **as of the ``createdAt`` of
the evaluated invoice** (what was known when it was created). Two ways satisfy that:

* the caller passes the statuses it had at that moment (what the invoiceops-app prediction
  worker does: it scores right after the invoice is created and sends the CURRENT statuses;
  these equal the statuses as of ``createdAt`` only approximately: the skew is a few seconds
  normally, but up to the job's maximum age (24 h by default, ``PREDICTION_MAX_JOB_AGE_MS``, configurable up to 30 days) while the Model
  API is down and the job is retried);
* the caller passes the final statuses plus ``decidedAt`` per prior (used by the synthetic
  generator and by anyone replaying history; NOT supported by the Model API ``/predict``, which
  accepts current statuses only and rejects ``decidedAt`` on prior invoices with 422). A prior whose ``decidedAt`` is greater than or
  equal to the invoice's ``createdAt`` was still undecided then, so it counts as PENDING:
  it remains a prior (``supplier_prior_count``, median amount) but is excluded from
  ``supplier_prior_rejected_ratio``. Equal timestamps count as undecided on purpose
  (conservative, same as the ``createdAt`` rule).

Priors without ``decidedAt`` are taken at their ``businessStatus`` as given. Training data that
ignored this rule would leak the future (a prior rejected AFTER the evaluated invoice was
created would already be visible in the ratio).

Feature definitions
-------------------
* ``amount_pesos``: ``amountPesos`` as float.
* ``payment_term_days``: ``dueOn - issuedOn`` in days (0 when equal, may be negative).
* ``issued_weekday``: ``issuedOn.weekday()``, Monday = 0 ... Sunday = 6.
* ``backdated_days``: ``createdAt`` (UTC date) minus ``issuedOn`` in days.
* ``is_new_supplier``: 1.0 when there are no valid priors, else 0.0.
* ``supplier_prior_count``: number of valid priors, of ANY status.
* ``supplier_amount_vs_median``: amount divided by the median amount of the valid priors
  (any status); 1.0 when there is no history or the median is not positive.
* ``supplier_prior_rejected_ratio``: REJECTED priors divided by RESOLVED priors
  (APPROVED + REJECTED). PENDING and CANCELLED priors are excluded from the denominator
  because they carry no decision about the supplier; 0.0 when there are no resolved priors.
  Priors decided at or after the invoice's ``createdAt`` (``decidedAt``) count as PENDING.

Every ``businessStatus`` must be one of ``BUSINESS_STATUSES``; anything else raises ``ValueError``.

All features are returned as ``float`` so the MLflow signature is a plain 8-column
``double`` schema.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping
from datetime import UTC, date, datetime
from statistics import median
from typing import Any

FEATURE_SCHEMA_VERSION = "invoice-features-v2"

FEATURES: tuple[str, ...] = (
    "amount_pesos",
    "payment_term_days",
    "issued_weekday",
    "backdated_days",
    "is_new_supplier",
    "supplier_prior_count",
    "supplier_amount_vs_median",
    "supplier_prior_rejected_ratio",
)

TARGET = "rejected"

BUSINESS_STATUSES = ("PENDING", "APPROVED", "REJECTED", "CANCELLED")

Invoice = Mapping[str, Any]

_REQUIRED_INVOICE_FIELDS = ("supplierName", "amountPesos", "issuedOn", "dueOn", "createdAt")
_REQUIRED_PRIOR_FIELDS = ("supplierName", "amountPesos", "createdAt", "businessStatus")
_RESOLVED = ("APPROVED", "REJECTED")


# Exactly the characters for which Python's ``str.isspace()`` is true (asserted by
# tests/test_contract.py). Spelled out so the JS twin in invoiceops-app cannot drift
# through ``\s`` / ``split()`` default differences.
_WHITESPACE_CLASS = (
    "\\t-\\r\\x1c-\\x20\\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000"
)
_NON_WHITESPACE_RUN = re.compile(f"[^{_WHITESPACE_CLASS}]+")


def supplier_key(name: str) -> str:
    """Canonical supplier identity (``invoice-features-v2`` normalization).

    1. Unicode NFKC normalization.
    2. Lowercase with ``str.lower()`` (no locale; NOT ``casefold``, so ``ß`` stays ``ß``).
    3. Split on an EXPLICIT whitespace set (see ``_WHITESPACE_CLASS``: U+0009-U+000D,
       U+001C-U+001F, U+0020, U+0085, U+00A0, U+1680, U+2000-U+200A, U+2028, U+2029,
       U+202F, U+205F, U+3000, i.e. Python's ``str.isspace()``) and join with one space.

    ``"  ACME   Ltda "`` and ``"acme ltda"`` map to the same key ``"acme ltda"``.

    The invoiceops-app backend implements the same function in
    ``apps/backend/src/supplier-key.ts``; both are checked against
    ``tests/fixtures/supplier_key_vectors.json``, which must stay byte-identical in
    both repositories. Changing this function changes the stored ``Invoice.supplierKey``
    values of the app (requires a backfill) but not the feature schema version.
    """
    return " ".join(_NON_WHITESPACE_RUN.findall(unicodedata.normalize("NFKC", str(name)).lower()))


def _require(record: Invoice, fields: tuple[str, ...], label: str) -> None:
    missing = [f for f in fields if f not in record or record[f] is None]
    if missing:
        raise ValueError(f"{label}: missing required field(s) {', '.join(missing)}")


def _as_date(value: date | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _as_datetime(value: datetime | str) -> datetime:
    parsed = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _check_status(record: Invoice, label: str) -> None:
    status = record["businessStatus"]
    if status not in BUSINESS_STATUSES:
        raise ValueError(
            f"{label}: businessStatus {status!r} is not one of {', '.join(BUSINESS_STATUSES)}"
        )


def _status_as_of(prior: Invoice, created_at: datetime) -> str:
    """Status of a prior at ``created_at``: undecided priors (``decidedAt`` >= it) are PENDING."""
    decided_at = prior.get("decidedAt")
    if decided_at is not None and _as_datetime(decided_at) >= created_at:
        return "PENDING"
    return prior["businessStatus"]


def is_rejected(invoice: Invoice) -> int:
    """Return the binary target: 1 when the invoice was REJECTED."""
    return int(invoice["businessStatus"] == "REJECTED")


def compute_features(invoice: Invoice, prior_invoices: Iterable[Invoice] = ()) -> dict[str, float]:
    """Compute the eight ``invoice-features-v2`` features for one invoice.

    The statuses of ``prior_invoices`` must be those known at the invoice's ``createdAt``
    (see "Point-in-time decisions" in the module docstring).
    """
    _require(invoice, _REQUIRED_INVOICE_FIELDS, "invoice")
    if invoice.get("businessStatus") is not None:
        _check_status(invoice, "invoice")
    created_at = _as_datetime(invoice["createdAt"])
    issued_on = _as_date(invoice["issuedOn"])
    due_on = _as_date(invoice["dueOn"])
    amount = float(invoice["amountPesos"])

    key = supplier_key(invoice["supplierName"])
    priors = []
    for index, p in enumerate(prior_invoices):
        _require(p, _REQUIRED_PRIOR_FIELDS, f"prior invoice #{index}")
        _check_status(p, f"prior invoice #{index}")
        if supplier_key(p["supplierName"]) == key and _as_datetime(p["createdAt"]) < created_at:
            priors.append(p)
    statuses = [_status_as_of(p, created_at) for p in priors]
    resolved = [s for s in statuses if s in _RESOLVED]
    rejected = sum(1 for s in resolved if s == "REJECTED")

    prior_median = median(float(p["amountPesos"]) for p in priors) if priors else 0.0
    amount_vs_median = amount / prior_median if prior_median > 0 else 1.0

    return {
        "amount_pesos": amount,
        "payment_term_days": float((due_on - issued_on).days),
        "issued_weekday": float(issued_on.weekday()),
        "backdated_days": float((created_at.date() - issued_on).days),
        "is_new_supplier": 0.0 if priors else 1.0,
        "supplier_prior_count": float(len(priors)),
        "supplier_amount_vs_median": float(amount_vs_median),
        "supplier_prior_rejected_ratio": rejected / len(resolved) if resolved else 0.0,
    }
