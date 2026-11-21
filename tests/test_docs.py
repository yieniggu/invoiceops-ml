"""The README and the ``connect`` docstring list every environment variable the code reads."""

import json
import re
from pathlib import Path

from invoiceops_ml import connect

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
READ_PATTERN = re.compile(
    r"""(?:environ\.get|getenv|environ\[|env\.get|_VAR\s*=|_FLAG\s*=)\s*\(?\s*["']([A-Z][A-Z0-9_]{3,})["']"""
)


def variables_read() -> set[str]:
    names: set[str] = set()
    for path in (ROOT / "src").rglob("*.py"):
        names |= set(READ_PATTERN.findall(path.read_text(encoding="utf-8")))
    for path in (ROOT / "notebooks").glob("*.ipynb"):
        for cell in json.loads(path.read_text())["cells"]:
            if cell["cell_type"] == "code":
                names |= set(READ_PATTERN.findall("".join(cell["source"])))
    return names


def test_the_scan_finds_the_known_variables():
    assert {
        "MLFLOW_TRACKING_URI",
        "MLFLOW_TRACKING_TOKEN",
        "INVOICEOPS_ML_ALLOW_LOCAL_STORE",
        "INVOICEOPS_ML_SPEC",
        "INVOICEOPS_WORKDIR",
    } <= variables_read()


def test_readme_lists_every_variable_read_by_the_code_and_the_notebooks():
    missing = sorted(name for name in variables_read() if f"`{name}`" not in README)
    assert not missing, f"README does not list: {missing}"


def test_connect_docstring_lists_every_variable_it_reads():
    doc = connect.__doc__
    for name in (connect.URI_VAR, connect.TOKEN_VAR, connect.LOCAL_STORE_FLAG):
        assert name in doc, name
    for name in ("INVOICEOPS_ML_SPEC", "INVOICEOPS_WORKDIR", "userdata"):
        assert name in doc, name


def test_readme_documents_the_release_procedure():
    for needle in ("git tag vX.Y.Z", "git push origin vX.Y.Z", "release-check.yml", "-m notebooks"):
        assert needle in README, needle


def test_the_decided_at_rejection_is_scoped_to_prior_invoices():
    from invoiceops_ml import contract

    assert "cualquier `decidedAt`" not in README
    assert "`decidedAt` en las facturas previas" in README
    assert "rejects any ``decidedAt``" not in contract.__doc__
    assert "``decidedAt`` on prior invoices" in contract.__doc__


def test_the_skew_bound_states_the_default_and_the_configurable_maximum():
    from invoiceops_ml import contract

    assert "24 h por defecto (`PREDICTION_MAX_JOB_AGE_MS`, configurable hasta 30 días)" in README
    assert (
        "24 h by default, ``PREDICTION_MAX_JOB_AGE_MS``, configurable up to 30 days"
        in contract.__doc__
    )
