"""Fixtures shared byte for byte (or value for value) with the invoiceops-app repository."""

import hashlib
import json
from datetime import datetime
from pathlib import Path

import pytest

from invoiceops_ml.contract import FEATURE_SCHEMA_VERSION, FEATURES, compute_features

FIXTURES = Path(__file__).parent / "fixtures"

# sha256 of tests/fixtures/supplier_key_vectors.json. invoiceops-app keeps a copy at
# apps/backend/test/fixtures/supplier_key_vectors.json that must hash to the SAME value (its test
# pins this constant too). Canonical formatting: json.dumps(data, indent=1, ensure_ascii=True)
# plus one trailing newline, UTF-8 without BOM, LF. Update both repositories together.
SUPPLIER_KEY_VECTORS_SHA256 = "5c8f517c91dc773c29d359ae1e4a86b485be8cc321caab673e6511442d74d843"


# sha256 of tests/fixtures/feature_vectors.json. invoiceops-app keeps a byte-identical copy at
# apps/backend/test/fixtures/feature_vectors.json whose test pins the SAME value. Change the file
# only together with that copy and both pins.
FEATURE_VECTORS_SHA256 = "4b7d8aa3b5ce0fc876a5e6ef9aa0605d82eae1456e9dddf483d0a7ee6fe801a4"


def test_feature_vectors_file_is_pinned_byte_for_byte():
    raw = (FIXTURES / "feature_vectors.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == FEATURE_VECTORS_SHA256


def test_supplier_key_vectors_file_is_pinned_byte_for_byte():
    raw = (FIXTURES / "supplier_key_vectors.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SUPPLIER_KEY_VECTORS_SHA256


def test_supplier_key_vectors_use_the_canonical_formatting():
    raw = (FIXTURES / "supplier_key_vectors.json").read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw
    expected = json.dumps(json.loads(raw), indent=1, ensure_ascii=True) + "\n"
    assert raw.decode("utf-8") == expected


FEATURE_VECTORS = json.loads((FIXTURES / "feature_vectors.json").read_text(encoding="utf-8"))


def test_feature_vectors_cover_the_contract():
    assert FEATURE_VECTORS["schema"] == FEATURE_SCHEMA_VERSION
    assert len(FEATURE_VECTORS["cases"]) >= 3
    for case in FEATURE_VECTORS["cases"]:
        assert list(case["expected"]) == list(FEATURES)


@pytest.mark.parametrize("case", FEATURE_VECTORS["cases"], ids=lambda c: c["name"])
def test_compute_features_matches_the_shared_vectors(case):
    assert compute_features(case["invoice"], case["priors"]) == case["expected"]


def as_of_payload(case):
    """What the app worker sends: each prior's status AS OF the invoice's createdAt, no decidedAt."""
    created_at = datetime.fromisoformat(case["invoice"]["createdAt"])
    priors = []
    for prior in case["priors"]:
        sent = {key: value for key, value in prior.items() if key != "decidedAt"}
        decided_at = prior.get("decidedAt")
        if decided_at is not None and datetime.fromisoformat(decided_at) >= created_at:
            sent["businessStatus"] = "PENDING"
        priors.append(sent)
    return case["invoice"], priors


@pytest.mark.parametrize("case", FEATURE_VECTORS["cases"], ids=lambda c: c["name"])
def test_the_as_of_payload_without_decided_at_gives_the_expected_features(case):
    invoice, priors = as_of_payload(case)
    assert all("decidedAt" not in prior for prior in priors)
    assert compute_features(invoice, priors) == case["expected"]


def test_the_as_of_payload_counts_a_later_decision_as_pending_not_as_rejected():
    case = next(c for c in FEATURE_VECTORS["cases"] if c["name"] == "point in time and filtering")
    invoice, priors = as_of_payload(case)
    assert [p["businessStatus"] for p in priors][:2] == ["REJECTED", "PENDING"]
    features = compute_features(invoice, priors)
    assert features["supplier_prior_count"] == 2.0
    assert features["supplier_prior_rejected_ratio"] == 1.0
