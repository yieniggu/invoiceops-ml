"""Smoke test: JupyterLab (``teaching`` dependency group) serves its page and static assets.

A broken jupyter-server/tornado combination once answered HTTP 500 for every static file, which
left students with a blank JupyterLab. Run it with:

    uv run --group teaching python scripts/smoke_jupyterlab.py
"""

from __future__ import annotations

import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

TOKEN = "smoke-test-token"
STARTUP_TIMEOUT_S = 90
REQUEST_TIMEOUT_S = 15


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def get(url: str) -> tuple[int, bytes]:
    request = urllib.request.Request(url, headers={"Authorization": f"token {TOKEN}"})
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, b""


def wait_for_status(base: str, server: subprocess.Popen) -> None:
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"jupyter lab exited early with code {server.returncode}")
        try:
            if get(f"{base}/api/status")[0] == 200:
                return
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError(f"/api/status not ready after {STARTUP_TIMEOUT_S}s")


def check(base: str) -> list[str]:
    failures: list[str] = []
    status, body = get(f"{base}/lab")
    if status != 200:
        return [f"/lab returned {status}"]
    page = body.decode("utf-8", "replace")
    match = re.search(r'src="([^"]*static/lab/main\.[^"]+\.js[^"]*)"', page)
    asset = match.group(1) if match else None
    if asset is None:
        failures.append("no static/lab/main.*.js reference found in /lab")
    else:
        asset_url = asset if asset.startswith("http") else f"{base}{asset}"
        code = get(asset_url)[0]
        print(f"static asset {asset}: {code}")
        if code != 200:
            failures.append(f"static asset {asset} returned {code}")
    favicon = get(f"{base}/static/favicons/favicon.ico")[0]
    print(f"favicon: {favicon}")
    if favicon != 200:
        failures.append(f"favicon returned {favicon}")
    return failures


def main() -> int:
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryFile() as log:
        server = subprocess.Popen(
            [
                sys.executable, "-m", "jupyterlab", "--no-browser", "--ip=127.0.0.1",
                f"--port={port}", "--port-retries=0", f"--ServerApp.token={TOKEN}",
                f"--ServerApp.root_dir={root}",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )  # fmt: skip
        try:
            wait_for_status(base, server)
            failures = check(base)
        except Exception as error:  # noqa: BLE001 - reported below with the server log
            failures = [str(error)]
        finally:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
        if failures:
            log.seek(0)
            print(log.read().decode("utf-8", "replace")[-3000:], file=sys.stderr)
            print("FAIL: " + "; ".join(failures), file=sys.stderr)
            return 1
    print("OK: JupyterLab page and static assets served")
    return 0


if __name__ == "__main__":
    sys.exit(main())
