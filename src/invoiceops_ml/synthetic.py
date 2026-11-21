"""Deterministic synthetic invoices with supplier history.

Invoices are generated in creation order, so the supplier history used by
``contract.compute_features`` only contains earlier invoices (no temporal leakage).
REJECTED is driven by the features plus a hidden per-supplier risk and noise, giving a
learnable but imperfect signal and a class imbalance of roughly 10-25 percent.

Every invoice also gets a ``decidedAt`` (when it left PENDING). Features are computed with
the point-in-time rule of ``contract``: a prior decided after the evaluated invoice was created
counts as PENDING, exactly as it would have been in production at that moment.

The same seed always yields byte-identical CSV output (see ``to_csv_bytes``). The module
takes any integer seed; it does not know about, or ship, any private seed.

Cross-platform determinism (``GENERATOR_VERSION``): the random streams come from numpy's
PCG64, which is bit-exact everywhere. The few libm-dependent values (``exp``/``log`` in the
amounts and the logit) are rounded to ``_DECIMALS`` decimals before they are used, so a 1 ulp
difference between macOS and glibc cannot change a rounded amount or a label except when a value
lands within 1e-9 of a rounding boundary (probability below 1e-6 per dataset). The golden hash
in ``tests/test_synthetic.py`` is checked in CI on Linux and macOS arm64. Any change to this
module's output must bump ``GENERATOR_VERSION`` and the golden hash together.
"""

from __future__ import annotations

import io
import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from invoiceops_ml.contract import FEATURES, TARGET, compute_features, is_rejected, supplier_key

GENERATOR_VERSION = "synthetic-v2"

RAW_COLUMNS = (
    "supplierName",
    "amountPesos",
    "issuedOn",
    "dueOn",
    "createdAt",
    "businessStatus",
    "decidedAt",
)
COLUMNS = (*RAW_COLUMNS, *FEATURES, TARGET)

_START = datetime(2025, 1, 1, tzinfo=UTC)
_TERMS = (0, 15, 30, 45, 60)
_DECIMALS = 9
# Mean days between creation and decision (exponential); a few priors are still undecided
# when the next invoice of the supplier arrives.
_MEAN_DECISION_DAYS = 2.0


def _r(value: float) -> float:
    """Round libm-dependent intermediates so platforms agree (see module docstring)."""
    return round(float(value), _DECIMALS)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def generate_invoices(
    n_invoices: int = 4000,
    seed: int = 0,
    n_suppliers: int = 60,
    include_cancelled: bool = False,
) -> pd.DataFrame:
    """Generate resolved (APPROVED/REJECTED) invoices ordered by ``createdAt``.

    CANCELLED invoices are generated and kept in the supplier history (they count as priors)
    but are not returned as rows, because they have no approve/reject decision.
    ``include_cancelled=True`` also returns them (used to audit the raw history in tests).
    """
    rng = np.random.default_rng(seed)
    base_amount = np.array([_r(v) for v in np.exp(rng.normal(12.5, 0.8, n_suppliers))])
    latent_risk = rng.normal(0.0, 1.0, n_suppliers)
    # Suppliers enter over time; popularity is skewed.
    first_seen = np.sort(rng.uniform(0, 120, n_suppliers))
    popularity = np.round(rng.pareto(1.5, n_suppliers) + 1.0, _DECIMALS)
    horizon_days = 365.0
    created_offsets = np.sort(rng.uniform(0, horizon_days, n_invoices))

    history: dict[str, list[dict]] = {}
    rows: list[dict] = []
    for offset in created_offsets:
        active = first_seen <= offset
        if not active.any():
            active[0] = True
        weights = np.where(active, popularity, 0.0)
        s = int(rng.choice(n_suppliers, p=weights / weights.sum()))
        created_at = (_START + timedelta(days=float(offset))).replace(microsecond=0)

        amount = _r(base_amount[s] * _r(math.exp(rng.normal(0, 0.45))))
        if rng.random() < 0.06:
            amount *= rng.uniform(3, 10)
        amount = round(_r(amount))
        backdated = int(
            rng.choice([0, 1, 2, 3, 5, 10, 30, 90], p=[0.3, 0.2, 0.15, 0.1, 0.1, 0.06, 0.06, 0.03])
        )
        issued_on = created_at.date() - timedelta(days=backdated)
        term = int(rng.choice(_TERMS, p=[0.1, 0.15, 0.4, 0.2, 0.15]))
        due_on = issued_on + timedelta(days=term)
        name = f"Proveedor {s:03d}"
        key = supplier_key(name)
        invoice = {
            "supplierName": name,
            "amountPesos": amount,
            "issuedOn": issued_on.isoformat(),
            "dueOn": due_on.isoformat(),
            "createdAt": created_at.isoformat(),
            "businessStatus": "APPROVED",
        }
        features = compute_features(invoice, history.setdefault(key, []))

        logit = _r(
            -3.25
            + 1.4 * _r(math.log(max(features["supplier_amount_vs_median"], 0.05)))
            + 3.5 * features["supplier_prior_rejected_ratio"]
            + 0.8 * features["is_new_supplier"]
            + 0.04 * min(features["backdated_days"], 60)
            + 0.7 * (features["payment_term_days"] == 0)
            + 0.4 * (features["issued_weekday"] >= 5)
            + 0.7 * latent_risk[s]
            + rng.normal(0, 0.3)
        )
        u = rng.random()
        if u < 0.03:
            invoice["businessStatus"] = "CANCELLED"
        elif rng.random() < _r(_sigmoid(logit)):
            invoice["businessStatus"] = "REJECTED"
        decision_lag = timedelta(seconds=round(float(rng.exponential(_MEAN_DECISION_DAYS)) * 86400))
        invoice["decidedAt"] = (created_at + decision_lag).isoformat()
        history[key].append(invoice)
        if include_cancelled or invoice["businessStatus"] != "CANCELLED":
            rows.append({**invoice, **features, TARGET: is_rejected(invoice)})

    frame = pd.DataFrame(rows, columns=list(COLUMNS))
    return frame.reset_index(drop=True)


def time_split(
    frame: pd.DataFrame, train: float = 0.6, validation: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by ``createdAt`` order: train < validation < test, no temporal overlap."""
    if not (train > 0 and validation > 0 and train + validation < 1):
        raise ValueError("train y validation deben ser positivos y sumar menos de 1")
    ordered = frame.sort_values("createdAt", kind="stable").reset_index(drop=True)
    i = int(len(ordered) * train)
    j = int(len(ordered) * (train + validation))
    return ordered.iloc[:i].copy(), ordered.iloc[i:j].copy(), ordered.iloc[j:].copy()


def to_csv_bytes(frame: pd.DataFrame) -> bytes:
    """Serialize deterministically (fixed float format, LF line endings)."""
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False, float_format="%.10g", lineterminator="\n")
    return buffer.getvalue().encode("utf-8")
