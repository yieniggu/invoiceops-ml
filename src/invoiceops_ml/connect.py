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

The notebooks additionally read ``INVOICEOPS_ML_SPEC`` (install source override) and
``INVOICEOPS_WORKDIR`` (work folder, default ``invoiceops_work``); ``MLFLOW_DISABLE_AGENT_HINT``
is an MLflow client switch, not read by this package.
"""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

URI_VAR = "MLFLOW_TRACKING_URI"
TOKEN_VAR = "MLFLOW_TRACKING_TOKEN"
LOCAL_STORE_FLAG = "INVOICEOPS_ML_ALLOW_LOCAL_STORE"
_LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")
_COLAB_VARS = (URI_VAR, TOKEN_VAR)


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


def load_settings(
    environ: Mapping[str, str] | None = None, *, require_token: bool = True
) -> Settings:
    """Validate the environment and return the settings, or fail with a clear message.

    With ``environ=None`` (the real environment) missing variables are first looked up in
    Colab Secrets when running in Colab; an explicit mapping is used as given.
    """
    if environ is None:
        _export_colab_secrets()
    env = os.environ if environ is None else environ
    uri = (env.get(URI_VAR) or "").strip()
    token = (env.get(TOKEN_VAR) or "").strip() or None
    allow_local = env.get(LOCAL_STORE_FLAG) == "1"

    if not uri:
        raise ConnectionConfigError(
            f"Falta la variable de entorno {URI_VAR}. Defínala con la URL del servidor "
            "MLflow que le indicó la aplicación InvoiceOps (en Colab, como Secret del mismo "
            "nombre con acceso al notebook activado)."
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


def configure(settings: Settings | None = None) -> Settings:
    """Point the MLflow client at the validated tracking URI and return the settings."""
    import mlflow

    settings = settings or load_settings()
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
            f"haya expirado ni sido revocado y su conexión a internet ({type(error).__name__})."
        ) from None
    return len(found)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow a redirect: the Bearer token must only ever go to the configured server."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirect)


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
        headers={"Accept": "application/json"},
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
