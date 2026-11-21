import hashlib
import json
import os
import statistics
import subprocess
import sys
from datetime import datetime
from itertools import pairwise
from pathlib import Path

import pandas as pd
import pytest

from invoiceops_ml.contract import FEATURES, TARGET, compute_features, supplier_key
from invoiceops_ml.synthetic import (
    COLUMNS,
    GENERATOR_VERSION,
    generate_invoices,
    time_split,
    to_csv_bytes,
)

RAW = [
    "supplierName",
    "amountPesos",
    "issuedOn",
    "dueOn",
    "createdAt",
    "businessStatus",
    "decidedAt",
]
NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"

# Golden hash of ``to_csv_bytes(generate_invoices(400, seed=123))`` for GENERATOR_VERSION.
# Identical on macOS arm64 and Linux (checked in CI on both). If this fails after an intentional
# change to the generator, bump GENERATOR_VERSION and update the hash in the same commit; if it
# fails only on one platform, a libm-dependent value escaped the rounding in synthetic._r.
GOLDEN_VERSION = "synthetic-v2"
GOLDEN_SHA256 = "14cb7c48d6bad81dc6557f379e2577d023361f0e2501ff89c815e0e5636862a2"


@pytest.fixture(scope="module")
def frame():
    return generate_invoices(1500, seed=7)


def test_same_seed_is_byte_identical():
    a = to_csv_bytes(generate_invoices(600, seed=3))
    b = to_csv_bytes(generate_invoices(600, seed=3))
    assert hashlib.sha256(a).digest() == hashlib.sha256(b).digest()
    assert a != to_csv_bytes(generate_invoices(600, seed=4))


def test_columns_and_class_imbalance(frame):
    assert list(frame.columns) == list(COLUMNS)
    assert set(frame["businessStatus"]) <= {"APPROVED", "REJECTED"}
    assert 0.08 <= frame[TARGET].mean() <= 0.30


def test_features_match_contract_without_leak(frame):
    """Recompute all 8 features from the raw history, filtered only by supplier_key.

    Cancelled invoices are not rows, so they are rebuilt by the generator's own history; here
    we only verify equality on suppliers/rows where the dataset history is complete, by
    regenerating the raw history including cancelled invoices through the public generator.
    """
    full = generate_invoices(1500, seed=7, include_cancelled=True)
    assert len(full) >= len(frame)
    for idx in range(0, len(frame), 97):
        row = frame.iloc[idx]
        key = supplier_key(row["supplierName"])
        history = [
            r for r in full[RAW].to_dict("records") if supplier_key(r["supplierName"]) == key
        ]
        expected = compute_features(row[RAW].to_dict(), history)
        for name in FEATURES:
            assert float(row[name]) == pytest.approx(expected[name], rel=1e-9), (idx, name)


def test_byte_identical_across_processes_with_different_hashseed():
    code = (
        "import sys;from invoiceops_ml.synthetic import generate_invoices,to_csv_bytes;"
        "sys.stdout.buffer.write(to_csv_bytes(generate_invoices(500, seed=11)))"
    )
    outputs = []
    for hashseed in ("1", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": hashseed}
        done = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, check=True
        )
        outputs.append(done.stdout)
    assert outputs[0] == outputs[1]
    assert outputs[0] == to_csv_bytes(generate_invoices(500, seed=11))


def test_time_split_has_no_temporal_overlap(frame):
    train, validation, test = time_split(frame)
    assert len(train) + len(validation) + len(test) == len(frame)
    assert train["createdAt"].max() <= validation["createdAt"].min()
    assert validation["createdAt"].max() <= test["createdAt"].min()


def test_time_split_validates_fractions(frame):
    with pytest.raises(ValueError):
        time_split(frame, train=0.9, validation=0.2)


def test_signal_is_learnable(frame):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from threadpoolctl import threadpool_limits

    train, validation, _ = time_split(frame)
    with threadpool_limits(limits=2):
        model = HistGradientBoostingClassifier(random_state=0).fit(
            train[list(FEATURES)], train[TARGET]
        )
        auc = roc_auc_score(
            validation[TARGET], model.predict_proba(validation[list(FEATURES)])[:, 1]
        )
    assert auc > 0.65


def test_csv_roundtrip_has_all_columns(frame):
    import io

    back = pd.read_csv(io.BytesIO(to_csv_bytes(frame)))
    assert list(back.columns) == list(COLUMNS)


def test_golden_hash_for_a_fixed_seed_and_size():
    assert GENERATOR_VERSION == GOLDEN_VERSION, "bump GOLDEN_VERSION and GOLDEN_SHA256 together"
    digest = hashlib.sha256(to_csv_bytes(generate_invoices(400, seed=123))).hexdigest()
    assert digest == GOLDEN_SHA256


def test_decided_at_is_never_before_created_at_and_some_decisions_come_late():
    full = generate_invoices(1500, seed=7, include_cancelled=True)
    created = pd.to_datetime(full["createdAt"], utc=True)
    decided = pd.to_datetime(full["decidedAt"], utc=True)
    assert (decided >= created).all()
    # Some invoice is still undecided when the next one of its supplier arrives, so the
    # point-in-time rule is actually exercised by the generator.
    late = 0
    for _, group in full.groupby("supplierName"):
        stamps = list(
            zip(
                pd.to_datetime(group["createdAt"], utc=True),
                pd.to_datetime(group["decidedAt"], utc=True),
                strict=True,
            )
        )
        late += sum(1 for (_, d), (c_next, _) in pairwise(stamps) if d >= c_next)
    assert late > 0


def _brute_force_features(row, everything):
    """Recompute the 8 features WITHOUT compute_features: plain loops over the raw history."""
    created = datetime.fromisoformat(row["createdAt"])
    issued = datetime.fromisoformat(row["issuedOn"]).date()
    due = datetime.fromisoformat(row["dueOn"]).date()
    name = " ".join(row["supplierName"].lower().split())
    prior_amounts, resolved, rejected = [], 0, 0
    for other in everything:
        if " ".join(other["supplierName"].lower().split()) != name:
            continue
        if not datetime.fromisoformat(other["createdAt"]) < created:
            continue
        prior_amounts.append(float(other["amountPesos"]))
        decided_in_time = datetime.fromisoformat(other["decidedAt"]) < created
        if decided_in_time and other["businessStatus"] in ("APPROVED", "REJECTED"):
            resolved += 1
            rejected += other["businessStatus"] == "REJECTED"
    median = statistics.median(prior_amounts) if prior_amounts else 0.0
    return {
        "amount_pesos": float(row["amountPesos"]),
        "payment_term_days": float((due - issued).days),
        "issued_weekday": float(issued.weekday()),
        "backdated_days": float((created.date() - issued).days),
        "is_new_supplier": 0.0 if prior_amounts else 1.0,
        "supplier_prior_count": float(len(prior_amounts)),
        "supplier_amount_vs_median": float(row["amountPesos"]) / median if median > 0 else 1.0,
        "supplier_prior_rejected_ratio": rejected / resolved if resolved else 0.0,
    }


def test_independent_oracle_matches_the_generated_features_and_never_sees_the_future():
    """Brute-force oracle (no compute_features): every stored feature equals the recomputation,
    and recomputing from ONLY the strictly earlier invoices gives the same answer, i.e. no row
    depends on a later invoice or on a decision taken after its own creation."""
    full = generate_invoices(1200, seed=21, include_cancelled=True)
    records = full[RAW].to_dict("records")
    for idx in range(0, len(full), 7):
        row = full.iloc[idx]
        expected = _brute_force_features(records[idx], records)
        earlier = [r for r in records if r["createdAt"] < records[idx]["createdAt"]]
        assert _brute_force_features(records[idx], earlier) == expected, (
            idx,
            "peeks at the future",
        )
        for name in FEATURES:
            assert float(row[name]) == pytest.approx(expected[name], rel=1e-9), (idx, name)


def _notebook_pipeline_factory():
    """Exec the REAL model-building cells of notebook 02 (make_pipeline + CANDIDATES)."""
    nb = json.loads((NOTEBOOKS / "02_training_pipeline.ipynb").read_text())
    wanted = ("def make_pipeline", "CANDIDATES = {")
    namespace: dict = {}
    for cell in nb["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and any(marker in source for marker in wanted):
            exec(compile(source, "<notebook 02>", "exec"), namespace)  # noqa: S102
    return namespace["make_pipeline"], namespace["CANDIDATES"]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_notebook_02_pipeline_learns_the_signal_on_every_seed(seed):
    from sklearn.metrics import roc_auc_score
    from threadpoolctl import threadpool_limits

    make_pipeline, candidates = _notebook_pipeline_factory()
    frame = generate_invoices(3000, seed=seed)
    train, validation, _ = time_split(frame)
    with threadpool_limits(limits=2):
        pipe = make_pipeline(candidates["hist_gradient_boosting"]).fit(
            train[list(FEATURES)].astype("float64"), train[TARGET]
        )
        proba = pipe.predict_proba(validation[list(FEATURES)].astype("float64"))[:, 1]
    assert roc_auc_score(validation[TARGET], proba) >= 0.72
