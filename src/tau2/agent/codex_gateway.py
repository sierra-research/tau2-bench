"""Run a local ChatGPT-subscription Responses gateway."""

import json
import os
import secrets
import socket
import sys
import tempfile
import threading
import time
from importlib import import_module
from pathlib import Path

import httpx


class CodexGatewayError(RuntimeError):
    pass


def _load_create_app():
    source = os.environ.get("AGENTGATEWAY_SOURCE")
    if source and source not in sys.path:
        sys.path.insert(0, source)
    try:
        return import_module("portal.gateway.app").create_app
    except ModuleNotFoundError as error:
        raise CodexGatewayError(
            "Install experiment-portal or set AGENTGATEWAY_SOURCE to its src directory"
        ) from error


class CodexSubscriptionGateway:
    """Hold subscription configuration in process memory and a 0600 temporary file."""

    def __init__(
        self,
        auth_file: Path = Path.home() / ".codex" / "auth.json",
        upstream: str = "https://chatgpt.com/backend-api",
    ):
        create_app = _load_create_app()
        auth = json.loads(auth_file.read_text(encoding="utf-8"))
        tokens = auth.get("tokens") or {}
        access_token = tokens.get("access_token")
        account_id = tokens.get("account_id")
        if not access_token or not account_id:
            raise CodexGatewayError("Codex subscription login is incomplete")
        self.admin_token = secrets.token_urlsafe(32)
        self.api_key = secrets.token_urlsafe(32)
        self.run_id = f"tau2-{secrets.token_hex(12)}"
        config = {
            "admin_token": self.admin_token,
            "keepalive_seconds": 15,
            "max_stall_seconds": 21600,
            "providers": {
                "openai": {
                    "wire": "chatgpt-responses",
                    "upstream": upstream,
                    "accounts": [
                        {
                            "label": "local-codex-subscription",
                            "key": json.dumps(
                                {"access_token": access_token, "account_id": account_id}
                            ),
                        }
                    ],
                }
            },
        }
        self._config_file = tempfile.NamedTemporaryFile(
            mode="w", prefix="tau2-codex-gateway-", suffix=".json", delete=False
        )
        self._config_path = Path(self._config_file.name)
        try:
            json.dump(config, self._config_file)
            self._config_file.close()
            self._config_path.chmod(0o600)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                self.port = sock.getsockname()[1]
            import uvicorn

            self.server = uvicorn.Server(
                uvicorn.Config(
                    create_app(self._config_path),
                    host="127.0.0.1",
                    port=self.port,
                    log_level="error",
                    access_log=False,
                )
            )
            self.thread = threading.Thread(target=self.server.run, daemon=True)
            self.thread.start()
            self.base_url = f"http://127.0.0.1:{self.port}"
            self._wait_ready()
            self._admin("PUT")
        except Exception:
            self.close()
            raise

    def _wait_ready(self) -> None:
        for _ in range(100):
            try:
                response = httpx.get(f"{self.base_url}/healthz", timeout=0.2)
                if response.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            if not self.thread.is_alive():
                break
            time.sleep(0.1)
        raise CodexGatewayError("Local Codex gateway did not become ready")

    def _admin(self, method: str) -> None:
        response = httpx.request(
            method,
            f"{self.base_url}/admin/runs/{self.run_id}",
            headers={"Authorization": f"Bearer {self.admin_token}"},
            json={"token": self.api_key, "providers": ["openai"]}
            if method == "PUT"
            else None,
            timeout=10,
        )
        if response.status_code != 200:
            raise CodexGatewayError(
                f"Gateway run administration failed: HTTP {response.status_code}"
            )

    @property
    def api_base(self) -> str:
        return f"{self.base_url}/runs/{self.run_id}/openai"

    def close(self) -> None:
        try:
            if hasattr(self, "base_url") and hasattr(self, "api_key"):
                self._admin("DELETE")
        except Exception:
            pass
        if hasattr(self, "server"):
            self.server.should_exit = True
        if hasattr(self, "thread"):
            self.thread.join(timeout=10)
        if hasattr(self, "_config_path"):
            self._config_path.unlink(missing_ok=True)
