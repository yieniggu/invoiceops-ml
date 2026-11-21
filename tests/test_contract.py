import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from invoiceops_ml.contract import (
    _WHITESPACE_CLASS,
    FEATURE_SCHEMA_VERSION,
    FEATURES,
    TARGET,
    compute_features,
    is_rejected,
    supplier_key,
)


def invoice(
    created="2025-06-10T12:00:00+00:00",
    amount=100_000,
    issued="2025-06-08",
    due="2025-07-08",
    status="PENDING",
    supplier="Acme",
):
    return {
        "supplierName": supplier,
        "amountPesos": amount,
        "issuedOn": issued,
        "dueOn": due,
        "createdAt": created,
        "businessStatus": status,
    }


def prior(day, amount=100_000, status="APPROVED"):
    return invoice(created=f"2025-05-{day:02d}T09:00:00+00:00", amount=amount, status=status)


def test_contract_constants():
    assert FEATURE_SCHEMA_VERSION == "invoice-features-v2"
    assert len(FEATURES) == 8 and TARGET == "rejected"


def test_target_is_rejected_only():
    assert is_rejected(invoice(status="REJECTED")) == 1
    for status in ("APPROVED", "PENDING", "CANCELLED"):
        assert is_rejected(invoice(status=status)) == 0


def test_new_supplier_defaults():
    f = compute_features(invoice(), [])
    assert list(f) == list(FEATURES)
    assert f["is_new_supplier"] == 1.0
    assert f["supplier_prior_count"] == 0.0
    assert f["supplier_amount_vs_median"] == 1.0
    assert f["supplier_prior_rejected_ratio"] == 0.0


def test_basic_features():
    f = compute_features(invoice(), [])
    assert f["amount_pesos"] == 100_000.0
    assert f["payment_term_days"] == 30.0
    assert f["issued_weekday"] == float(date(2025, 6, 8).weekday())  # Sunday = 6
    assert f["backdated_days"] == 2.0


def test_due_equals_issued_and_negative_term():
    assert compute_features(invoice(due="2025-06-08"), [])["payment_term_days"] == 0.0
    assert compute_features(invoice(due="2025-06-01"), [])["payment_term_days"] == -7.0


def test_extreme_amounts():
    huge = compute_features(invoice(amount=10**12), [prior(1, amount=1_000)])
    assert huge["supplier_amount_vs_median"] == 10**9
    zero = compute_features(invoice(amount=0), [prior(1, amount=1_000)])
    assert zero["supplier_amount_vs_median"] == 0.0
    zero_history = compute_features(invoice(amount=5_000), [prior(1, amount=0)])
    assert zero_history["supplier_amount_vs_median"] == 1.0  # non-positive median


def test_history_features_and_resolved_denominator():
    priors = [
        prior(1, 100, "APPROVED"),
        prior(2, 300, "REJECTED"),
        prior(3, 200, "PENDING"),
        prior(4, 400, "CANCELLED"),
    ]
    f = compute_features(invoice(amount=500), priors)
    assert f["is_new_supplier"] == 0.0
    assert f["supplier_prior_count"] == 4.0
    assert f["supplier_amount_vs_median"] == pytest.approx(500 / 250)
    # 1 rejected out of 2 resolved (PENDING and CANCELLED excluded)
    assert f["supplier_prior_rejected_ratio"] == pytest.approx(0.5)


def test_only_unresolved_priors_give_zero_ratio():
    f = compute_features(invoice(), [prior(1, status="PENDING"), prior(2, status="CANCELLED")])
    assert f["supplier_prior_rejected_ratio"] == 0.0
    assert f["supplier_prior_count"] == 2.0


def test_no_leak_future_invoices_do_not_change_features():
    base = invoice()
    past = [prior(1), prior(2, status="REJECTED")]
    future = [
        invoice(created="2025-06-11T00:00:00+00:00", amount=10**9, status="REJECTED"),
        invoice(created="2026-01-01T00:00:00+00:00", amount=1, status="REJECTED"),
    ]
    assert compute_features(base, past) == compute_features(base, past + future)


def test_prior_with_same_created_at_is_ignored():
    same = invoice(amount=999, status="REJECTED")
    assert compute_features(invoice(), [same]) == compute_features(invoice(), [])


def test_invoice_itself_in_history_is_ignored():
    me = invoice()
    assert compute_features(me, [me]) == compute_features(me, [])


def test_input_order_of_priors_does_not_matter():
    priors = [prior(1, 10), prior(2, 90, "REJECTED"), prior(3, 50)]
    assert compute_features(invoice(), priors) == compute_features(invoice(), priors[::-1])


def test_accepts_native_python_types_and_timezones():
    tz = timezone(timedelta(hours=-4))
    native = {
        "supplierName": "Acme",
        "amountPesos": 1,
        "issuedOn": date(2025, 6, 8),
        "dueOn": date(2025, 6, 9),
        "createdAt": datetime(2025, 6, 10, 8, 0, tzinfo=tz),  # 12:00 UTC
        "businessStatus": "PENDING",
    }
    earlier = invoice(created="2025-06-10T11:59:59+00:00")
    later = invoice(created="2025-06-10T12:00:01+00:00")
    assert compute_features(native, [earlier])["supplier_prior_count"] == 1.0
    assert compute_features(native, [later])["supplier_prior_count"] == 0.0
    naive = dict(native, createdAt=datetime(2025, 6, 10, 12, 0))  # noqa: DTZ001
    assert compute_features(naive, [])["backdated_days"] == 2.0


def test_supplier_key_normalizes_case_and_whitespace():
    assert supplier_key("  ACME   Ltda ") == supplier_key("acme ltda") == "acme ltda"
    assert supplier_key("Acme") != supplier_key("Acme SpA")


# Keep in sync with invoiceops-app/apps/backend/test/fixtures/supplier_key_vectors.json
# (byte-identical copy; the JS implementation is asserted against the same file).
VECTORS = json.loads((Path(__file__).parent / "fixtures" / "supplier_key_vectors.json").read_text())


def test_supplier_key_vectors_are_wide_enough():
    assert len(VECTORS) >= 30
    assert len({v["name"] for v in VECTORS}) == len(VECTORS)


@pytest.mark.parametrize("vector", VECTORS, ids=[v["name"] for v in VECTORS])
def test_supplier_key_matches_shared_vectors(vector):
    assert supplier_key(vector["input"]) == vector["expected"]


def test_whitespace_class_is_exactly_python_isspace():
    import re

    klass = re.compile(f"[{_WHITESPACE_CLASS}]")
    for code in range(sys.maxunicode + 1):
        char = chr(code)
        if 0xD800 <= code <= 0xDFFF:
            continue
        assert bool(klass.fullmatch(char)) == char.isspace(), hex(code)


def test_supplier_key_is_idempotent():
    for vector in VECTORS:
        assert supplier_key(vector["expected"]) == vector["expected"]


def test_priors_of_other_suppliers_are_ignored():
    mixed = [prior(1), invoice(created="2025-05-02T09:00:00+00:00", supplier="Other", amount=1)]
    assert compute_features(invoice(), mixed) == compute_features(invoice(), [prior(1)])
    assert compute_features(invoice(), mixed)["supplier_prior_count"] == 1.0


def test_supplier_name_case_and_whitespace_variants_match():
    variant = dict(prior(1), supplierName="  ACME ")
    assert compute_features(invoice(), [variant])["supplier_prior_count"] == 1.0


@pytest.mark.parametrize("field", ["supplierName", "amountPesos", "issuedOn", "dueOn", "createdAt"])
def test_missing_invoice_field_raises_value_error(field):
    broken = {k: v for k, v in invoice().items() if k != field}
    with pytest.raises(ValueError, match=field):
        compute_features(broken, [])


@pytest.mark.parametrize("field", ["supplierName", "amountPesos", "createdAt", "businessStatus"])
def test_missing_prior_field_raises_value_error(field):
    broken = {k: v for k, v in prior(1).items() if k != field}
    with pytest.raises(ValueError, match=field):
        compute_features(invoice(), [broken])


# -- point-in-time decisions (decidedAt) -------------------------------------------------------
def decided(prior_invoice, decided_at, status=None):
    return {
        **prior_invoice,
        "decidedAt": decided_at,
        **({"businessStatus": status} if status else {}),
    }


def test_prior_decided_after_created_at_counts_as_pending():
    evaluated = invoice(created="2025-06-10T12:00:00+00:00")
    early = prior(1, status="APPROVED")
    late = decided(prior(2, status="REJECTED"), "2025-06-12T09:00:00+00:00")
    f = compute_features(evaluated, [early, late])
    # The rejection happened two days AFTER the invoice was created: it was PENDING then.
    assert f["supplier_prior_rejected_ratio"] == 0.0
    # It is still a prior (count and median) and still a known supplier.
    assert f["supplier_prior_count"] == 2.0
    assert f["is_new_supplier"] == 0.0


def test_changing_a_prior_status_after_created_at_does_not_change_the_ratio():
    evaluated = invoice(created="2025-06-10T12:00:00+00:00")
    resolved_before = decided(prior(1, status="REJECTED"), "2025-05-02T09:00:00+00:00")
    undecided_then = prior(3, status="APPROVED")
    results = set()
    for final_status in ("APPROVED", "REJECTED", "CANCELLED", "PENDING"):
        flipped = decided(undecided_then, "2025-06-11T00:00:00+00:00", status=final_status)
        results.add(
            compute_features(evaluated, [resolved_before, flipped])["supplier_prior_rejected_ratio"]
        )
    assert results == {1.0}  # only the decision known at createdAt counts


def test_prior_decided_before_created_at_keeps_its_status_and_equal_instant_is_pending():
    evaluated = invoice(created="2025-06-10T12:00:00+00:00")
    before = decided(prior(1, status="REJECTED"), "2025-06-10T11:59:59+00:00")
    same = decided(prior(2, status="APPROVED"), "2025-06-10T12:00:00+00:00")
    f = compute_features(evaluated, [before, same])
    assert f["supplier_prior_rejected_ratio"] == 1.0  # the equal-instant APPROVED is undecided


def test_prior_without_decided_at_is_taken_as_given():
    f = compute_features(invoice(), [prior(1, status="REJECTED"), prior(2, status="APPROVED")])
    assert f["supplier_prior_rejected_ratio"] == 0.5


# -- status validation -------------------------------------------------------------------------
def test_unknown_prior_status_raises_value_error():
    with pytest.raises(ValueError, match="businessStatus"):
        compute_features(invoice(), [prior(1, status="approved")])
    with pytest.raises(ValueError, match="prior invoice #1"):
        compute_features(invoice(), [prior(1), prior(2, status="DONE")])


def test_unknown_invoice_status_raises_value_error():
    with pytest.raises(ValueError, match="invoice: businessStatus"):
        compute_features(invoice(status="SHIPPED"), [])


def test_unknown_status_of_a_prior_of_another_supplier_is_still_rejected():
    other = {**prior(1, status="BOGUS"), "supplierName": "Other Co"}
    with pytest.raises(ValueError):
        compute_features(invoice(), [other])
