import http.server
import json
import sys
import threading
import types
import urllib.request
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


def _failing_search(monkeypatch, error):
    import mlflow

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.test")
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "tok-secret")

    def boom(self, *args, **kwargs):
        raise error

    monkeypatch.setattr(mlflow.MlflowClient, "search_experiments", boom)


def test_check_connection_reports_server_error_code_and_message(monkeypatch):
    from mlflow.exceptions import RestException

    _failing_search(
        monkeypatch,
        RestException(
            {"error_code": "RESOURCE_DOES_NOT_EXIST", "message": "Workspace 'grp-1' not found"}
        ),
    )
    with pytest.raises(ConnectionConfigError) as info:
        connect.check_connection()
    message = str(info.value)
    assert "No se pudo conectar con el servidor MLflow" in message
    assert "(RESOURCE_DOES_NOT_EXIST: Workspace 'grp-1' not found)" in message


def test_check_connection_generic_error_includes_class_and_text(monkeypatch):
    _failing_search(monkeypatch, ValueError("bad\nthing"))
    with pytest.raises(ConnectionConfigError) as info:
        connect.check_connection()
    assert "(ValueError: bad thing)" in str(info.value)


def test_check_connection_truncates_long_messages(monkeypatch):
    _failing_search(monkeypatch, RuntimeError("x" * 5000))
    with pytest.raises(ConnectionConfigError) as info:
        connect.check_connection()
    assert len(str(info.value)) < 700
    assert "..." in str(info.value)


def test_check_connection_redacts_token_value_and_iop_pattern(monkeypatch):
    _failing_search(monkeypatch, RuntimeError("denied for tok-secret and iop_AbC123-xyz_9"))
    with pytest.raises(ConnectionConfigError) as info:
        connect.check_connection()
    message = str(info.value)
    assert "tok-secret" not in message
    assert "iop_AbC123" not in message
    assert "[REDACTED]" in message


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
    seen_agent: ClassVar[list[str]] = []

    def do_GET(self):
        _Gateway.seen_auth.append(self.headers.get("Authorization", ""))
        _Gateway.seen_agent.append(self.headers.get("User-Agent", ""))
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


def test_assigned_workspace_does_not_send_the_urllib_signature_blocked_by_the_edge(gateway_url):
    connect.assigned_workspace(connect.Settings(tracking_uri=gateway_url, token="tok-123"))
    assert not _Gateway.seen_agent[-1].startswith("Python-urllib")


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


# -- saved credentials (local use, notebook 00) ---------------------------------------------------
import os
import stat

URI = "https://mlflow.example.org"


@pytest.fixture
def clean_env(monkeypatch):
    for name in ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_TOKEN", "INVOICEOPS_ML_ALLOW_LOCAL_STORE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(sys.modules, "google.colab", None)  # not in Colab


def test_saved_file_is_used_when_nothing_else_is_set(clean_env):
    connect.save_credentials(URI, "saved-token")
    settings = load_settings()
    assert settings.tracking_uri == URI and settings.token == "saved-token"
    assert os.environ["MLFLOW_TRACKING_TOKEN"] == "saved-token"  # exported for the MLflow client


def test_resolution_order_env_then_colab_then_file(fake_colab, monkeypatch):
    connect.save_credentials("https://file.example.org", "file-token")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_TOKEN", raising=False)
    fake_colab["MLFLOW_TRACKING_URI"] = "https://colab.example.org"
    fake_colab["MLFLOW_TRACKING_TOKEN"] = "colab-token"
    assert load_settings().token == "colab-token"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://env.example.org")
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "env-token")
    s = load_settings()
    assert (s.tracking_uri, s.token) == ("https://env.example.org", "env-token")


def test_saved_token_is_never_paired_with_a_uri_from_another_source(clean_env, monkeypatch):
    connect.save_credentials("https://file.example.org", "file-token")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://env.example.org")
    with pytest.raises(ConnectionConfigError, match="MLFLOW_TRACKING_TOKEN"):
        load_settings()


def test_explicit_mapping_ignores_the_saved_file(clean_env):
    connect.save_credentials(URI, "saved-token")
    with pytest.raises(ConnectionConfigError, match="MLFLOW_TRACKING_URI"):
        load_settings({})


def test_malformed_saved_file_is_ignored(clean_env):
    path = connect.saved_credentials_path()
    path.parent.mkdir(parents=True)
    path.write_text("{not json")
    with pytest.raises(ConnectionConfigError, match="MLFLOW_TRACKING_URI"):
        load_settings()


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_saved_file_is_private():
    path = connect.save_credentials(URI, "saved-token")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    path.chmod(0o644)
    connect.save_credentials(URI, "other")  # an existing loose file is tightened
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_forget_deletes_the_file_and_the_exported_copy(clean_env):
    connect.save_credentials(URI, "saved-token")
    load_settings()
    assert connect.forget_credentials() is True
    assert not connect.saved_credentials_path().exists()
    assert "MLFLOW_TRACKING_TOKEN" not in os.environ
    assert connect.forget_credentials() is False


def _answers(*values):
    it = iter(values)
    return lambda prompt: next(it)


def test_prompt_validates_saves_and_never_prints_the_token(clean_env, monkeypatch, capsys):
    monkeypatch.setattr(connect, "check_connection", lambda settings=None: 0)
    settings = connect.ensure_credentials(
        ask=_answers(""), ask_secret=_answers("typed-secret"), interactive=True
    )
    assert settings.tracking_uri == connect.DEFAULT_URI and settings.token == "typed-secret"
    saved = json.loads(connect.saved_credentials_path().read_text())
    assert saved == {
        "MLFLOW_TRACKING_URI": connect.DEFAULT_URI,
        "MLFLOW_TRACKING_TOKEN": "typed-secret",
    }
    out = capsys.readouterr()
    assert "typed-secret" not in out.out + out.err
    assert "typed-secret" not in repr(settings) and "typed-secret" not in str(settings)


def test_next_session_finds_the_saved_credentials_without_asking(clean_env, monkeypatch):
    monkeypatch.setattr(connect, "check_connection", lambda settings=None: 0)
    connect.ensure_credentials(ask=_answers(URI), ask_secret=_answers("tok"), interactive=True)
    monkeypatch.delenv("MLFLOW_TRACKING_URI")
    monkeypatch.delenv("MLFLOW_TRACKING_TOKEN")

    def boom(prompt):
        raise AssertionError("must not prompt")

    s = connect.ensure_credentials(ask=boom, ask_secret=boom, interactive=True)
    assert s.token == "tok"


def test_rejected_token_is_not_saved_and_is_asked_again(clean_env, monkeypatch, capsys):
    def check(settings=None):
        if settings.token != "good":
            raise ConnectionConfigError("No se pudo conectar (HTTPError)")
        return 0

    monkeypatch.setattr(connect, "check_connection", check)
    s = connect.ensure_credentials(
        ask=_answers(URI, URI), ask_secret=_answers("bad-secret", "good"), interactive=True
    )
    assert s.token == "good"
    assert (
        json.loads(connect.saved_credentials_path().read_text())["MLFLOW_TRACKING_TOKEN"] == "good"
    )
    assert "bad-secret" not in capsys.readouterr().out


def test_all_attempts_rejected_raises_and_saves_nothing(clean_env, monkeypatch):
    def reject(settings=None):
        raise ConnectionConfigError("rechazado")

    monkeypatch.setattr(connect, "check_connection", reject)
    with pytest.raises(ConnectionConfigError, match="rechazado"):
        connect.ensure_credentials(
            ask=_answers(URI, URI), ask_secret=_answers("a", "b"), interactive=True, attempts=2
        )
    assert not connect.saved_credentials_path().exists()
    assert "MLFLOW_TRACKING_TOKEN" not in os.environ


def test_expired_saved_token_is_replaced_by_prompting_again(clean_env, monkeypatch):
    connect.save_credentials(URI, "expired")

    def check(settings=None):
        if settings.token == "expired":
            raise ConnectionConfigError("expirado")
        return 0

    monkeypatch.setattr(connect, "check_connection", check)
    s = connect.ensure_credentials(
        ask=_answers(URI), ask_secret=_answers("fresh"), interactive=True
    )
    assert s.token == "fresh"
    assert (
        json.loads(connect.saved_credentials_path().read_text())["MLFLOW_TRACKING_TOKEN"] == "fresh"
    )


def test_expired_saved_token_without_interactive_input_raises(clean_env, monkeypatch):
    connect.save_credentials(URI, "expired")

    def reject(settings=None):
        raise ConnectionConfigError("expirado")

    monkeypatch.setattr(connect, "check_connection", reject)
    with pytest.raises(ConnectionConfigError, match="expirado"):
        connect.ensure_credentials(interactive=False)
    assert connect.saved_credentials_path().exists()  # not deleted behind the user's back


def test_never_prompts_when_the_environment_is_set(clean_env, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", URI)
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "env-token")
    monkeypatch.setattr(connect, "check_connection", lambda settings=None: 1 / 0)  # not called

    def boom(prompt):
        raise AssertionError("must not prompt")

    s = connect.ensure_credentials(ask=boom, ask_secret=boom, interactive=True)
    assert s.token == "env-token"
    assert not connect.saved_credentials_path().exists()


def test_no_interactive_input_raises_the_usual_error(clean_env):
    with pytest.raises(ConnectionConfigError, match="MLFLOW_TRACKING_URI"):
        connect.ensure_credentials(interactive=False)


def test_unavailable_stdin_raises_the_usual_error(clean_env):
    def no_stdin(prompt):
        raise RuntimeError("raw_input was called, but this frontend does not support input")

    with pytest.raises(ConnectionConfigError, match="MLFLOW_TRACKING_URI"):
        connect.ensure_credentials(ask=no_stdin, ask_secret=no_stdin, interactive=True)


def test_prompt_rejects_plain_http_to_a_remote_host_before_contacting_it(clean_env, monkeypatch):
    monkeypatch.setattr(connect, "check_connection", lambda settings=None: 1 / 0)
    with pytest.raises(ConnectionConfigError, match="http://"):
        connect.ensure_credentials(
            ask=_answers("http://mlflow.example.org"),
            ask_secret=_answers("tok"),
            interactive=True,
            attempts=1,
        )


def test_assigned_workspace_trusts_certifi_even_without_system_certificates(monkeypatch):
    monkeypatch.setenv("SSL_CERT_FILE", "/nonexistent/cert.pem")
    monkeypatch.setenv("SSL_CERT_DIR", "/nonexistent/certs")
    assert connect._tls_context().cert_store_stats()["x509_ca"] > 0
    https = [
        h
        for h in connect._NO_REDIRECT_OPENER.handlers
        if isinstance(h, urllib.request.HTTPSHandler)
    ]
    assert len(https) == 1
    assert https[0]._context.cert_store_stats()["x509_ca"] > 0


def test_configure_forces_proxied_artifact_transfers_the_gateway_allows(monkeypatch):
    from mlflow.store.artifact.mlflow_artifacts_repo import MlflowArtifactsRepository

    for name in connect._PROXIED_TRANSFER_VARS:
        monkeypatch.setenv(name, "unset-by-test")  # records the original state for undo
        monkeypatch.delenv(name)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.test")
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "tok")
    connect.configure()
    repo = MlflowArtifactsRepository("mlflow-artifacts://mlflow.example.test/workspaces/w/1")

    def no_probe():
        raise AssertionError("must not ask /server-info for presigned support")

    monkeypatch.setattr(repo, "_fetch_server_capabilities", no_probe)
    assert repo._is_multipart_download_enabled() is False
    assert repo._is_multipart_upload_enabled() is False


def test_missing_credentials_message_never_shows_the_users_home(monkeypatch, isolated_home):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_TOKEN", raising=False)
    with pytest.raises(connect.ConnectionConfigError) as error:
        connect.load_settings()
    assert "~/.invoiceops/mlflow.json" in str(error.value)
    assert str(isolated_home) not in str(error.value)
    assert "notebook 00" in str(error.value)


def test_missing_credentials_in_colab_point_to_this_notebooks_secrets(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_TOKEN", raising=False)
    monkeypatch.setitem(sys.modules, "google.colab", types.ModuleType("google.colab"))
    with pytest.raises(connect.ConnectionConfigError) as error:
        connect.load_settings()
    message = str(error.value)
    assert "Secrets" in message and "ESTE" in message and "MLFLOW_TRACKING_TOKEN" in message
    assert "notebook 00 no basta" in message


def test_colab_does_not_promise_the_credentials_reach_other_notebooks(monkeypatch, capsys):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_TOKEN", raising=False)
    monkeypatch.setitem(sys.modules, "google.colab", types.ModuleType("google.colab"))
    monkeypatch.setattr(connect, "check_connection", lambda settings: 0)
    connect.ensure_credentials(
        ask=_answers("https://mlflow.example.test"), ask_secret=_answers("tok"), interactive=True
    )
    out = capsys.readouterr().out
    assert "para este notebook" in out
    assert "siguientes notebooks" not in out
