"""MLflow connection settings read from the environment (never hard-coded).

Every environment variable this package reads (``load_settings`` / ``configure`` /
``check_connection`` / ``assigned_workspace``):

* ``MLFLOW_TRACKING_URI`` (required): tracking server URL (``https://...``). With a token set,
  plain ``http://`` is only accepted for localhost, 127.0.0.1 and ::1.
* ``MLFLOW_TRACKING_TOKEN`` (required unless ``require_token=False`` or a local store is
  allowed): personal token issued in InvoiceOps. MLflow itself reads this variable and sends it
  as a Bearer token. It is never printed or stored in the settings repr.
* ``INVOICEOPS_ML_ALLOW_LOCAL_STORE`` (tests only): ``1`` explicitly allows a local ``file:`` /
  ``sqlite:`` store (or a plain path) as tracking URI and waives the token. Without that flag,
  a non-HTTP URI is rejected.

Google Colab: when ``load_settings`` reads the real environment (no ``environ`` argument), a
missing ``MLFLOW_TRACKING_URI`` / ``MLFLOW_TRACKING_TOKEN`` is looked up in Colab *Secrets*
(``google.colab.userdata``, secrets of the same names with notebook access enabled) if
``google.colab`` is importable; the values found are exported to ``os.environ`` so the MLflow
client sends the token. Outside Colab nothing changes.

Local use (no Colab): when neither the environment nor Colab Secrets provide the variables,
``load_settings`` reads the credentials file saved by notebook 00 (``saved_credentials_path()``,
``~/.invoiceops/mlflow.json``, written with mode 0600 where the OS supports it) and exports the
values to ``os.environ`` like the Colab path. The file is used only when *neither* variable is set,
so a saved token is never sent to a URL taken from somewhere else. ``ensure_credentials`` (used by
notebook 00) asks once for the URL and the token when nothing is configured and the session is
interactive, validates them against the server and saves them; it never prompts when a variable is
set or when no interactive input is available. ``forget_credentials`` deletes the file.

The notebooks additionally read ``INVOICEOPS_ML_SPEC`` (install source override) and
``INVOICEOPS_WORKDIR`` (work folder, default ``invoiceops_work``); ``MLFLOW_DISABLE_AGENT_HINT``
is an MLflow client switch, not read by this package.
"""

from __future__ import annotations

import getpass
import json
import os
import re
import ssl
import sys
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

URI_VAR = "MLFLOW_TRACKING_URI"
TOKEN_VAR = "MLFLOW_TRACKING_TOKEN"
LOCAL_STORE_FLAG = "INVOICEOPS_ML_ALLOW_LOCAL_STORE"
_LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")
_COLAB_VARS = (URI_VAR, TOKEN_VAR)
DEFAULT_URI = "https://mlflow-invoiceops.aglai.dev"


class ConnectionConfigError(RuntimeError):
    """Raised early, with a Spanish message, when the environment is not configured."""


@dataclass(frozen=True)
class Settings:
    tracking_uri: str
    token: str | None = field(default=None, repr=False)

    @property
    def is_local_store(self) -> bool:
        return not self.tracking_uri.lower().startswith(("http://", "https://"))


def _colab_secret(name: str) -> str | None:
    """Return a Colab Secret by name, or None (not in Colab, no such secret, no access)."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        value = userdata.get(name)
    except Exception:  # noqa: BLE001 - missing secret or notebook access not granted
        return None
    return value if isinstance(value, str) and value.strip() else None


def _export_colab_secrets() -> None:
    """Fill missing variables of ``os.environ`` from Colab Secrets (no-op outside Colab)."""
    for name in _COLAB_VARS:
        if not (os.environ.get(name) or "").strip():
            value = _colab_secret(name)
            if value is not None:
                os.environ[name] = value.strip()


def saved_credentials_path() -> Path:
    """Location of the credentials file saved by notebook 00 (in the user's home)."""
    return Path.home() / ".invoiceops" / "mlflow.json"


def _read_saved_credentials() -> tuple[str, str] | None:
    """Return ``(uri, token)`` from the credentials file, or None if missing or malformed."""
    try:
        data = json.loads(saved_credentials_path().read_text(encoding="utf-8"))
        uri, token = data[URI_VAR], data[TOKEN_VAR]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if isinstance(uri, str) and isinstance(token, str) and uri.strip() and token.strip():
        return uri.strip(), token.strip()
    return None


def _export_saved_credentials() -> bool:
    """Export the saved credentials when neither variable is set; True if they were used."""
    if any((os.environ.get(name) or "").strip() for name in _COLAB_VARS):
        return False
    saved = _read_saved_credentials()
    if saved is None:
        return False
    os.environ[URI_VAR], os.environ[TOKEN_VAR] = saved
    return True


def save_credentials(uri: str, token: str) -> Path:
    """Save the credentials for the next notebooks (file mode 0600 where the OS supports it)."""
    path = saved_credentials_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    payload = json.dumps({URI_VAR: uri.strip(), TOKEN_VAR: token.strip()}).encode("utf-8")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)
    try:
        os.chmod(path, 0o600)  # also tightens a file that already existed
    except OSError:
        pass
    return path


def forget_credentials() -> bool:
    """Delete the saved credentials (and the copies exported to this process); True if deleted."""
    saved = _read_saved_credentials()
    if saved is not None:
        for name, value in zip((URI_VAR, TOKEN_VAR), saved, strict=True):
            if os.environ.get(name) == value:
                del os.environ[name]
    try:
        saved_credentials_path().unlink()
    except FileNotFoundError:
        return False
    return True


def _can_prompt() -> bool:
    """True when the session can ask the user something (Jupyter kernel with stdin, or a tty)."""
    try:
        from IPython import get_ipython

        shell = get_ipython()
    except ImportError:
        shell = None
    if shell is not None:
        return bool(getattr(getattr(shell, "kernel", None), "_allow_stdin", False))
    return sys.stdin is not None and sys.stdin.isatty()


def ensure_credentials(
    *,
    ask: Callable[[str], str] = input,
    ask_secret: Callable[[str], str] = getpass.getpass,
    interactive: bool | None = None,
    attempts: int = 3,
) -> Settings:
    """Return validated settings, asking for the URL and token once if nothing is configured.

    * Variables in the environment or Colab Secrets win and are never prompted over (an invalid
      value is reported by ``check_connection``, not replaced).
    * Otherwise the saved credentials file is used and verified against the server.
    * If there is none, or the server rejects the saved ones, and the session is interactive, ask
      for the URL (default ``DEFAULT_URI``) and the token (not echoed), verify them and save them.
    * Without interactive input the usual ``ConnectionConfigError`` is raised.
    """
    _export_colab_secrets()
    from_file = _export_saved_credentials()
    failure: ConnectionConfigError | None = None
    try:
        settings = load_settings()
    except ConnectionConfigError as error:
        failure = error
    else:
        if not from_file:
            return settings
        try:
            check_connection(settings)
            return settings
        except ConnectionConfigError as error:
            failure = error
            for name in _COLAB_VARS:
                os.environ.pop(name, None)
    if not (_can_prompt() if interactive is None else interactive):
        raise failure
    if from_file:
        print("El servidor rechazó las credenciales guardadas: ingréselas de nuevo.")
    for attempt in range(attempts):
        try:
            uri = ask(f"URL del servidor MLflow [{DEFAULT_URI}]: ").strip() or DEFAULT_URI
            token = ask_secret("Token personal de InvoiceOps (no se muestra al escribirlo): ")
        except (EOFError, RuntimeError):  # no stdin (e.g. StdinNotImplementedError)
            raise failure from None
        try:
            os.environ[URI_VAR], os.environ[TOKEN_VAR] = uri, token.strip()
            settings = load_settings()
            check_connection(settings)
        except ConnectionConfigError as error:
            for name in _COLAB_VARS:
                os.environ.pop(name, None)
            print(f"{error} (intento {attempt + 1} de {attempts})")
            failure = error
            continue
        save_credentials(settings.tracking_uri, settings.token or "")
        if "google.colab" in sys.modules:
            # Each Colab notebook runs on its own machine: the saved file does not reach the others.
            print("Credenciales verificadas para este notebook.")
        else:
            print("Credenciales verificadas y guardadas para los siguientes notebooks.")
        return settings
    raise failure


def load_settings(
    environ: Mapping[str, str] | None = None, *, require_token: bool = True
) -> Settings:
    """Validate the environment and return the settings, or fail with a clear message.

    With ``environ=None`` (the real environment) missing variables are first looked up in
    Colab Secrets when running in Colab, then in the saved credentials file; an explicit mapping
    is used as given.
    """
    if environ is None:
        _export_colab_secrets()
        _export_saved_credentials()
    env = os.environ if environ is None else environ
    uri = (env.get(URI_VAR) or "").strip()
    token = (env.get(TOKEN_VAR) or "").strip() or None
    allow_local = env.get(LOCAL_STORE_FLAG) == "1"

    if not uri and "google.colab" in sys.modules:
        raise ConnectionConfigError(
            "No hay credenciales de MLflow en este notebook. En Colab cada notebook corre en su "
            "propia máquina y lee la URL y el token desde los Secrets: abra el panel Secrets (ícono "
            f"de llave), compruebe que existen {URI_VAR} y {TOKEN_VAR} y active el acceso de ESTE "
            "notebook a los dos. Volver a ejecutar el notebook 00 no basta."
        )
    if not uri:
        raise ConnectionConfigError(
            f"No hay credenciales de MLflow: falta {URI_VAR} y no hay credenciales guardadas "
            "en ~/.invoiceops/mlflow.json. Ejecute el notebook 00 completo: le pedirá la URL "
            "y el token y los guardará para los demás notebooks. Si el notebook 00 no los pide, "
            "reinicie su kernel y vuelva a ejecutarlo. En Colab, defina la URL como Secret "
            f"{URI_VAR} con acceso al notebook activado."
        )
    settings = Settings(tracking_uri=uri, token=token)
    if settings.is_local_store:
        if not allow_local:
            raise ConnectionConfigError(
                f"{URI_VAR} debe comenzar con http:// o https://. Los almacenes locales "
                f"solo se permiten en pruebas con {LOCAL_STORE_FLAG}=1."
            )
        return settings
    if token is not None:
        parts = urlsplit(uri)
        if parts.scheme.lower() == "http" and (parts.hostname or "") not in _LOOPBACK_HOSTS:
            raise ConnectionConfigError(
                f"{URI_VAR} usa http:// y hay un token definido: el token viajaría sin cifrar. "
                "Use https://, o http:// solo para localhost, 127.0.0.1 o ::1."
            )
    if require_token and token is None:
        raise ConnectionConfigError(
            f"Falta la variable de entorno {TOKEN_VAR}. Genere un token en InvoiceOps "
            "con permiso mlflow:write y defínalo en su entorno (en Colab, como Secret del mismo "
            "nombre; no lo escriba en el notebook)."
        )
    return settings


# The InvoiceOps gateway blocks presigned and multipart artifact URLs (they would bypass the
# per-group workspace check). MLflow >= 3.16 tries presigned downloads whenever /server-info says
# the artifact store supports them, and does not fall back on 403, so force the proxied path.
_PROXIED_TRANSFER_VARS = (
    "MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD",
    "MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD",
)


def configure(settings: Settings | None = None) -> Settings:
    """Point the MLflow client at the validated tracking URI and return the settings.

    Also sets ``MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD`` and ``..._UPLOAD`` to ``false`` in
    ``os.environ`` (process-wide, only when not already set) so artifacts always travel through
    the tracking server: the InvoiceOps gateway rejects presigned and multipart artifact URLs.
    """
    import mlflow

    settings = settings or load_settings()
    for name in _PROXIED_TRANSFER_VARS:
        os.environ.setdefault(name, "false")
    mlflow.set_tracking_uri(settings.tracking_uri)
    return settings


def check_connection(settings: Settings | None = None) -> int:
    """Verify connectivity with ``search_experiments(max_results=1)``; return rows seen."""
    from mlflow import MlflowClient

    settings = configure(settings)
    try:
        found = MlflowClient(tracking_uri=settings.tracking_uri).search_experiments(max_results=1)
    except Exception as error:  # noqa: BLE001 - re-raised with a friendlier message
        raise ConnectionConfigError(
            "No se pudo conectar con el servidor MLflow. Revise la URL, que el token no "
            f"haya expirado ni sido revocado y su conexión a internet ({_describe_error(error, settings.token)})."
        ) from None
    return len(found)


_ERROR_EXCERPT_MAX = 300
_TOKEN_PATTERN = re.compile(r"iop_[A-Za-z0-9_-]+")


def _describe_error(error: Exception, token: str | None) -> str:
    """Return a bounded, token-free description of a connection error for the user."""
    from mlflow.exceptions import MlflowException

    if isinstance(error, MlflowException):
        code = getattr(error, "error_code", None) or type(error).__name__
        message = str(error.message)
        # RestException already prefixes its message with the error code.
        message = message.removeprefix(f"{code}:").strip()
        detail = f"{code}: {message}"
    else:
        detail = f"{type(error).__name__}: {error}"
    if token:
        detail = detail.replace(token, "[REDACTED]")
    detail = _TOKEN_PATTERN.sub("[REDACTED]", " ".join(detail.split()))
    if len(detail) > _ERROR_EXCERPT_MAX:
        detail = detail[: _ERROR_EXCERPT_MAX - 3] + "..."
    return detail


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow a redirect: the Bearer token must only ever go to the configured server."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


# The site's edge (Cloudflare) rejects urllib's default "Python-urllib/x.y" signature with
# 403 error 1010, so identify the client explicitly.
_USER_AGENT = "invoiceops-ml"


def _tls_context() -> ssl.SSLContext:
    """TLS context that trusts certifi's CA bundle, the same one MLflow's HTTP client uses.

    Some Python installs ship without system CA certificates (python.org builds on macOS until
    "Install Certificates.command" is run), so urllib alone fails verification there while MLflow
    works. Falls back to the system defaults when certifi is unavailable.
    """
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


_NO_REDIRECT_OPENER = urllib.request.build_opener(
    _NoRedirect, urllib.request.HTTPSHandler(context=_tls_context())
)


def assigned_workspace(settings: Settings | None = None, *, timeout: float = 10.0) -> str | None:
    """Name of the MLflow workspace the server assigned to the token, or None if unknown.

    The InvoiceOps gateway answers ``GET /api/3.0/mlflow/workspaces`` for a ``mlflow:read``
    token with ONLY the caller's workspace (``{"workspaces": [{"name": "org-..."}]}``). A plain
    MLflow server (no gateway, local stores) has no such answer, so None is returned. The token is
    sent as a Bearer header and never printed. Redirects are never followed (a 3xx counts as
    unavailable), so the token cannot be forwarded to another host.
    """
    settings = settings or load_settings()
    if settings.is_local_store:
        return None
    request = urllib.request.Request(
        settings.tracking_uri.rstrip("/") + "/api/3.0/mlflow/workspaces",
        headers={"Accept": "application/json", "User-Agent": _USER_AGENT},
    )
    if settings.token:
        request.add_header("Authorization", f"Bearer {settings.token}")
    try:
        with _NO_REDIRECT_OPENER.open(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        names = [w["name"] for w in payload["workspaces"] if isinstance(w.get("name"), str)]
    except Exception:  # noqa: BLE001 - informational only
        return None
    return names[0] if len(names) == 1 else None
