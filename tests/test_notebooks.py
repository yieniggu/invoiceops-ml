"""Notebooks 00..05: static checks (fast) and end-to-end execution (marker ``notebooks``).

Fast suite:      uv run pytest -q
Notebooks e2e:   uv run pytest -q -m notebooks     (starts a throwaway local MLflow server)
"""

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import tomllib
import urllib.request
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
NAMES = [
    "00_setup",
    "01_dataset",
    "02_training_pipeline",
    "03_quality_gates",
    "04_mlflow",
    "05_deploy",
]
SPEC_MARKER = "DEFAULT_PACKAGE_SPEC = "


def read(name: str) -> dict:
    return json.loads((NOTEBOOKS / f"{name}.ipynb").read_text())


def spec_line(name: str) -> str:
    lines = [
        line
        for cell in read(name)["cells"]
        if cell["cell_type"] == "code"
        for line in "".join(cell["source"]).splitlines()
        if line.startswith(SPEC_MARKER)
    ]
    assert len(lines) == 1, f"{name}: expected exactly one {SPEC_MARKER.strip()} line"
    return lines[0]


def code_of(name: str) -> str:
    return "\n".join("".join(c["source"]) for c in read(name)["cells"] if c["cell_type"] == "code")


def project_version() -> str:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]


def test_install_spec_is_pinned_and_identical_in_every_notebook():
    reference = spec_line("00_setup")
    # A release-tag archive over plain https (no git needed), never a branch or a git URL.
    assert re.search(
        r"@ https://github\.com/[^/]+/invoiceops-ml/archive/refs/tags/v[^/\"']+\.zip", reference
    )
    assert "git+" not in reference, reference
    assert all(spec_line(name) == reference for name in NAMES)


def test_install_spec_tag_is_v_plus_the_pyproject_version():
    match = re.search(r"/archive/refs/tags/(v[^/\"']+)\.zip[\"']", spec_line("00_setup"))
    assert match, "the default spec must pin a release-tag archive"
    assert match.group(1) == f"v{project_version()}"


def test_workdir_notebooks_share_the_same_colab_drive_branch():
    marker = 'elif "google.colab" in sys.modules:'
    branches = {
        code_of(name).split(marker)[1].split("else:")[0]
        for name in NAMES[1:5]
        if marker in code_of(name)
    }
    assert len(branches) == 1 and "drive.mount" in branches.pop()
    assert all(marker in code_of(name) for name in NAMES[1:5])


def test_notebooks_are_complete_and_clean():
    for name in NAMES:
        text = (NOTEBOOKS / f"{name}.ipynb").read_text()
        # The install spec is the one place allowed to contain a URL.
        text = "\n".join(line for line in text.splitlines() if SPEC_MARKER not in line)
        nb = json.loads(text)
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                assert cell["outputs"] == [], f"{name}: outputs not stripped (run nbstripout)"
                assert cell["execution_count"] is None, f"{name}: execution_count not stripped"
        assert "TODO" not in text and "http://" not in text and "https://" not in text
        assert "MLFLOW_TRACKING_TOKEN" not in text or name == "00_setup"


def test_notebooks_hold_no_local_paths_or_stack_ports():
    for name in NAMES:
        text = (NOTEBOOKS / f"{name}.ipynb").read_text()
        assert "/Users/" not in text and "/home/" not in text, name
        assert "127.0.0.1:8101" not in text and "localhost:8101" not in text, name


def test_nbstripout_is_enforced_by_pre_commit_and_ci():
    hooks = (ROOT / ".pre-commit-config.yaml").read_text()
    assert "nbstripout" in hooks
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert "nbstripout --verify" in ci


def test_setup_notebook_checks_the_contract_version_and_python_and_prints_the_restart_notice():
    code = code_of("00_setup")
    assert 'EXPECTED_SCHEMA = "invoice-features-v2"' in code
    assert "FEATURE_SCHEMA_VERSION == EXPECTED_SCHEMA" in code
    assert "Reiniciar sesión" in code and "INSTALLED_NOW" in code
    assert "sys.version_info[:2] not in ((3, 12), (3, 13))" in code


def test_deploy_notebook_has_an_editable_version_defaulting_to_the_best_val_auc():
    code = code_of("05_deploy")
    assert re.search(r"^VERSION = None", code, re.MULTILINE)
    assert 'tags["val_auc"]' in code and "max(versions" in code


def test_deploy_notebook_states_that_3_active_deployments_is_a_configurable_default():
    text = "".join("".join(c["source"]) for c in read("05_deploy")["cells"])
    assert "3 deployments activos por defecto" in text
    assert "`MODEL_DEPLOYMENT_MAX_ACTIVE_PER_SCOPE`" in text
    assert "máximo 3 deployments activos por grupo" not in text


def test_mlflow_notebook_logs_a_neutral_dataset_source_not_an_absolute_path():
    code = code_of("04_mlflow")
    assert 'source="data/train.csv"' in code
    assert (
        "source=str(" not in code
        and "DATA_DIR / " not in code.split("from_pandas(")[1].split(")")[0]
    )


def test_deploy_notebook_says_the_server_allowlist_is_stricter_and_names_the_permission_in_ui_terms():
    nb = read("05_deploy")
    text = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    assert "El servidor es más estricto" in text and "lista permitida explícita" in text
    assert "models:deploy" not in json.dumps(nb)
    assert "Escribir y desplegar modelos" in text and "`deployModels`" in text


def test_python_requirement_matches_what_colab_ships():
    # Colab's default runtime moved to Python 3.13 (December 2026); the server and the local
    # setup stay on 3.12. Every pinned dependency of uv.lock has cp312 and cp313 wheels and CI
    # runs the suite on both (README, "Colab"). Notebook 00 accepts the same two versions.
    requires = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["requires-python"]
    assert requires == ">=3.12,<3.14"


# --------------------------------------------------------------------------------------------
# End to end (opt-in: pytest -m notebooks)
# --------------------------------------------------------------------------------------------
def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def mlflow_server(tmp_path_factory):
    """A throwaway MLflow server process (sqlite + served artifacts), like the CI one."""
    base = tmp_path_factory.mktemp("mlflow-server")
    port = free_port()
    log = (base / "server.log").open("w")
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "mlflow", "server",
            "--host", "127.0.0.1", "--port", str(port),
            "--backend-store-uri", f"sqlite:///{base / 'mlflow.db'}",
            "--artifacts-destination", str(base / "artifacts"),
            "--serve-artifacts",
        ],
        stdout=log, stderr=subprocess.STDOUT,
        env={**os.environ, "MLFLOW_DISABLE_AGENT_HINT": "1"},
    )  # fmt: skip
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(90):
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=2):
                    break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("MLflow server did not become healthy")
        if proc.poll() is not None:
            raise RuntimeError((base / "server.log").read_text()[-2000:])
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


def execute_all(workdir: Path) -> None:
    for name in NAMES:
        nb = nbformat.read(NOTEBOOKS / f"{name}.ipynb", as_version=4)
        NotebookClient(
            nb,
            kernel_name="python3",
            timeout=600,
            resources={"metadata": {"path": str(workdir)}},
        ).execute()
    assert (workdir / "invoiceops_work" / "gate_results.json").exists()


@pytest.mark.notebooks
def test_notebooks_run_end_to_end_against_a_local_mlflow_server(
    tmp_path, monkeypatch, mlflow_server
):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", mlflow_server)
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "ci-dummy-token")  # same code path as a real token
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    monkeypatch.delenv("INVOICEOPS_ML_ALLOW_LOCAL_STORE", raising=False)
    # Someone deleted the course experiment (for example from the MLflow UI): notebook 04 must
    # free the reserved name and start a clean experiment instead of failing or restoring runs.
    import mlflow

    client = mlflow.MlflowClient(tracking_uri=mlflow_server)
    old = client.create_experiment("invoiceops-rejected")
    stale_run = client.create_run(old).info.run_id
    client.delete_experiment(old)
    execute_all(tmp_path)
    renamed = client.get_experiment(old)
    assert renamed.lifecycle_stage == "deleted"
    assert renamed.name == f"invoiceops-rejected-borrado-{old}"
    fresh = client.get_experiment_by_name("invoiceops-rejected")
    assert fresh.lifecycle_stage == "active" and fresh.experiment_id != old
    assert client.get_run(stale_run).info.lifecycle_stage == "deleted"
    shutil.rmtree(tmp_path, ignore_errors=True)


@pytest.mark.notebooks
def test_notebooks_run_end_to_end_against_a_local_sqlite_store(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("INVOICEOPS_ML_ALLOW_LOCAL_STORE", "1")
    monkeypatch.delenv("MLFLOW_TRACKING_TOKEN", raising=False)
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    execute_all(tmp_path)
    shutil.rmtree(tmp_path, ignore_errors=True)


@pytest.mark.notebooks
def test_setup_notebook_fails_without_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_TOKEN", raising=False)
    nb = nbformat.read(NOTEBOOKS / "00_setup.ipynb", as_version=4)
    client = NotebookClient(
        nb, kernel_name="python3", timeout=120, resources={"metadata": {"path": str(tmp_path)}}
    )
    with pytest.raises(Exception, match="MLFLOW_TRACKING_URI"):
        client.execute()
