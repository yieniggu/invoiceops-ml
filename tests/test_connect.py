import http.server
import json
import sys
import threading
import types
from typing import ClassVar

import pytest

from invoiceops_ml import connect
from invoiceops_ml.connect import ConnectionConfigError, load_settings


def test_missing_uri_fails_with_spanish_message():
    with pytest.raises(ConnectionConfigError, match="MLFLOW_TRACKING_URI"):
        load_settings({})


def test_missing_token_fails():
    with pytest.raises(ConnectionConfigError, match="MLFLOW_TRACKING_TOKEN"):
        load_settings({"MLFLOW_TRACKING_URI": "https://mlflow.example.org"})


def test_valid_settings_never_expose_token():
    s = load_settings(
        {"MLFLOW_TRACKING_URI": "https://mlflow.example.org", "MLFLOW_TRACKING_TOKEN": "s3cr3t-tok"}
    )
    assert s.tracking_uri == "https://mlflow.example.org"
    assert "s3cr3t-tok" not in repr(s) and "s3cr3t-tok" not in str(s)


def test_error_messages_do_not_contain_token():
    with pytest.raises(ConnectionConfigError) as info:
        load_settings({"MLFLOW_TRACKING_URI": "sqlite:///x.db", "MLFLOW_TRACKING_TOKEN": "s3cr3t"})
    assert "s3cr3t" not in str(info.value)


def test_local_store_requires_explicit_flag():
    with pytest.raises(ConnectionConfigError, match="INVOICEOPS_ML_ALLOW_LOCAL_STORE"):
        load_settings({"MLFLOW_TRACKING_URI": "sqlite:///x.db"})
    s = load_settings(
        {"MLFLOW_TRACKING_URI": "sqlite:///x.db", "INVOICEOPS_ML_ALLOW_LOCAL_STORE": "1"}
    )
    assert s.is_local_store and s.token is None


def test_stack_style_use_can_waive_token():
    s = load_settings({"MLFLOW_TRACKING_URI": "http://127.0.0.1:5000"}, require_token=False)
    assert s.token is None


def test_check_connection_against_local_store(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'm.db'}")
    monkeypatch.setenv("INVOICEOPS_ML_ALLOW_LOCAL_STORE", "1")
    monkeypatch.delenv("MLFLOW_TRACKING_TOKEN", raising=False)
    assert connect.check_connection() >= 0


def test_check_connection_failure_is_friendly(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:1")
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "tok-secret")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "2")
    with pytest.raises(ConnectionConfigError) as info:
        connect.check_connection()
    assert "tok-secret" not in str(info.value)


def test_token_over_plain_http_is_rejected_for_remote_hosts():
    with pytest.raises(ConnectionConfigError, match="https://") as info:
        load_settings(
            {"MLFLOW_TRACKING_URI": "http://mlflow.example.org", "MLFLOW_TRACKING_TOKEN": "tok"}
        )
    assert "tok" not in str(info.value).replace("token", "")


@pytest.mark.parametrize(
    "uri", ["http://localhost:5000", "http://127.0.0.1:5000", "http://[::1]:5000"]
)
def test_token_over_plain_http_is_allowed_for_loopback(uri):
    s = load_settings({"MLFLOW_TRACKING_URI": uri, "MLFLOW_TRACKING_TOKEN": "tok"})
    assert s.token == "tok"


def test_plain_http_without_token_is_still_allowed_when_token_waived():
    s = load_settings({"MLFLOW_TRACKING_URI": "http://mlflow.example.org"}, require_token=False)
    assert s.token is None


# -- Colab Secrets -----------------------------------------------------------------------------
@pytest.fixture
def fake_colab(monkeypatch):
    secrets: dict[str, str] = {}

    class Userdata:
        @staticmethod
        def get(name):
            if name not in secrets:
                raise KeyError(f"Secret {name} does not exist")
            return secrets[name]

    google = types.ModuleType("google")
    colab = types.ModuleType("google.colab")
    colab.userdata = Userdata
    google.colab = colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    return secrets


def test_colab_secrets_fill_missing_variables_and_are_exported(fake_colab, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_TOKEN", raising=False)
    fake_colab["MLFLOW_TRACKING_URI"] = "https://mlflow.example.org"
    fake_colab["MLFLOW_TRACKING_TOKEN"] = "colab-secret-token"
    settings = load_settings()
    assert settings.tracking_uri == "https://mlflow.example.org"
    assert settings.token == "colab-secret-token"
    # MLflow reads the token from the environment, so it must have been exported.
    import os

    assert os.environ["MLFLOW_TRACKING_TOKEN"] == "colab-secret-token"
    assert "colab-secret-token" not in repr(settings)
    monkeypatch.delenv("MLFLOW_TRACKING_URI")
    monkeypatch.delenv("MLFLOW_TRACKING_TOKEN")


def test_environment_wins_over_colab_secrets(fake_colab, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://from-env.example.org")
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "env-token")
    fake_colab["MLFLOW_TRACKING_URI"] = "https://from-colab.example.org"
    fake_colab["MLFLOW_TRACKING_TOKEN"] = "colab-token"
    settings = load_settings()
    assert settings.tracking_uri == "https://from-env.example.org" and settings.token == "env-token"


def test_missing_colab_secret_still_fails_with_the_clear_message(fake_colab, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_TOKEN", raising=False)
    with pytest.raises(ConnectionConfigError, match="Secret"):
        load_settings()


def test_explicit_mapping_never_consults_colab(fake_colab):
    fake_colab["MLFLOW_TRACKING_URI"] = "https://mlflow.example.org"
    with pytest.raises(ConnectionConfigError, match="MLFLOW_TRACKING_URI"):
        load_settings({})


def test_without_colab_nothing_changes(monkeypatch):
    monkeypatch.setitem(sys.modules, "google.colab", None)  # import raises ImportError
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    with pytest.raises(ConnectionConfigError, match="MLFLOW_TRACKING_URI"):
        load_settings()


# -- assigned workspace ------------------------------------------------------------------------
class _Gateway(http.server.BaseHTTPRequestHandler):
    seen_auth: ClassVar[list[str]] = []

    def do_GET(self):
        _Gateway.seen_auth.append(self.headers.get("Authorization", ""))
        if self.path != "/api/3.0/mlflow/workspaces":
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps({"workspaces": [{"name": "org-abc"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def gateway_url():
    server = http.server.HTTPServer(("127.0.0.1", 0), _Gateway)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_assigned_workspace_is_read_from_the_gateway_with_the_bearer_token(gateway_url):
    settings = connect.Settings(tracking_uri=gateway_url, token="tok-123")
    assert connect.assigned_workspace(settings) == "org-abc"
    assert _Gateway.seen_auth[-1] == "Bearer tok-123"


def test_assigned_workspace_is_none_when_the_server_does_not_say(gateway_url):
    assert connect.assigned_workspace(connect.Settings(tracking_uri=gateway_url + "/nope")) is None
    assert connect.assigned_workspace(connect.Settings(tracking_uri="http://127.0.0.1:1")) is None
    assert connect.assigned_workspace(connect.Settings(tracking_uri="sqlite:///x.db")) is None


def _redirector(location_for):
    class Redirect(http.server.BaseHTTPRequestHandler):
        hits: ClassVar[list[str]] = []

        def do_GET(self):
            Redirect.hits.append(self.headers.get("Authorization", ""))
            self.send_response(302)
            self.send_header("Location", location_for())
            self.end_headers()

        def log_message(self, *args):
            pass

    return Redirect


@pytest.mark.parametrize("target_host", ["localhost", "127.0.0.1"])
def test_assigned_workspace_never_follows_a_redirect_nor_forwards_the_token(target_host):
    target = http.server.HTTPServer(("127.0.0.1", 0), _Gateway)
    ports = {}
    redirect = _redirector(
        lambda: f"http://{target_host}:{ports['target']}/api/3.0/mlflow/workspaces"
    )
    source = http.server.HTTPServer(("127.0.0.1", 0), redirect)
    ports["target"] = target.server_port
    for server in (target, source):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    seen_before = len(_Gateway.seen_auth)
    try:
        settings = connect.Settings(
            tracking_uri=f"http://127.0.0.1:{source.server_port}", token="secret-token"
        )
        assert connect.assigned_workspace(settings) is None
        assert redirect.hits == ["Bearer secret-token"]
        assert len(_Gateway.seen_auth) == seen_before
        assert "secret-token" not in "".join(_Gateway.seen_auth)
    finally:
        target.shutdown()
        source.shutdown()
