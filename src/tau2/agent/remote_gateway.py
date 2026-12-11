"""Register tau2 runs with an already deployed remote agentgateway."""

import json
import os
import re
import secrets
import shlex
import socket
import subprocess
from collections.abc import Collection
from pathlib import Path
from urllib.parse import quote, urlsplit

import httpx

DEFAULT_ADMIN_TOKEN_FILE = Path.home() / "portal-data" / "gateway-admin.token"
SUPPORTED_PROVIDERS = frozenset({"openai", "anthropic"})


class RemoteGatewayError(RuntimeError):
    """Report remote gateway configuration or administration failures."""


def _base_url(value: str | None, ssh_host: str | None = None) -> str:
    configured = value or os.environ.get("AGENTGATEWAY_URL", "")
    if not configured and ssh_host:
        configured = "http://127.0.0.1:18780"
    if not configured:
        raise RemoteGatewayError(
            "Set AGENTGATEWAY_URL to a reachable remote agentgateway base URL"
        )
    parsed = urlsplit(configured)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.query
        or parsed.fragment
        or parsed.username
        or parsed.password
    ):
        raise RemoteGatewayError("Remote gateway base URL is invalid")
    return configured.rstrip("/")


class GatewayAdminClient:
    """Call the remote admin API without exposing provider credentials locally."""

    def __init__(
        self,
        base_url: str,
        providers: Collection[str],
        *,
        admin_token_file: str | Path | None = None,
        timeout: float = 30,
        transport: httpx.BaseTransport | None = None,
        ssh_host: str | None = None,
    ):
        self.ssh_host = ssh_host or os.environ.get("AGENTGATEWAY_SSH")
        self.base_url = _base_url(base_url, self.ssh_host)
        self.providers = tuple(providers)
        self.ssh_user = os.environ.get("AGENTGATEWAY_SSH_USER", "resharma")
        self.ssh_project = os.environ.get(
            "AGENTGATEWAY_SSH_PROJECT", "/home/resharma/experiment-portal"
        )
        if self.ssh_host:
            self._admin_token = None
        else:
            configured_file = admin_token_file or os.environ.get(
                "AGENTGATEWAY_ADMIN_TOKEN_FILE"
            )
            self.token_file = (
                Path(configured_file).expanduser()
                if configured_file
                else DEFAULT_ADMIN_TOKEN_FILE
            )
            try:
                self._admin_token = self.token_file.read_text(encoding="utf-8").strip()
            except OSError as error:
                raise RemoteGatewayError(
                    f"Remote gateway admin token file is unavailable: {self.token_file}"
                ) from error
            if not self._admin_token:
                raise RemoteGatewayError(
                    f"Remote gateway admin token file is empty: {self.token_file}"
                )
        self.timeout = timeout
        self._transport = transport

    def _call(self, method: str, run_id: str, body: dict | None = None) -> None:
        if self.ssh_host:
            script = (
                "import json, sys\n"
                "from portal.config import Config\n"
                "from portal.gatewayctl import Gateway\n"
                "request = json.loads(sys.stdin.read())\n"
                "gateway = Gateway(Config.load())\n"
                "method, run_id, body = request\n"
                "if method == 'PUT':\n"
                "    gateway.register(run_id, body['token'], body['providers'])\n"
                "elif method == 'DELETE':\n"
                "    gateway.unregister(run_id)\n"
                "else:\n"
                "    raise ValueError(method)\n"
            )
            command = [
                "ssh",
                "-o",
                "BatchMode=yes",
                self.ssh_host,
                "sudo",
                "-n",
                "-u",
                self.ssh_user,
                "bash",
                "-lc",
                shlex.quote(
                    shlex.join(
                        [
                            "uv",
                            "run",
                            "--directory",
                            self.ssh_project,
                            "python",
                            "-c",
                            script,
                        ]
                    )
                ),
            ]
            result = subprocess.run(
                command,
                input=json.dumps([method, run_id, body]),
                text=True,
                capture_output=True,
                timeout=self.timeout,
                check=False,
            )
            if result.returncode:
                raise RemoteGatewayError(
                    f"Remote gateway administration failed over SSH: {result.returncode}"
                )
            return
        try:
            with httpx.Client(
                follow_redirects=False,
                timeout=self.timeout,
                transport=self._transport,
                trust_env=False,
            ) as client:
                response = client.request(
                    method,
                    f"{self.base_url}/admin/runs/{quote(run_id, safe='')}",
                    headers={"Authorization": f"Bearer {self._admin_token}"},
                    json=body,
                )
        except httpx.HTTPError as error:
            raise RemoteGatewayError(
                f"Remote gateway administration failed: {type(error).__name__}"
            ) from error
        if response.status_code != 200:
            raise RemoteGatewayError(
                f"Remote gateway administration failed: HTTP {response.status_code}"
            )

    def register(self, run_id: str, token: str, providers: list[str]) -> None:
        self._call("PUT", run_id, {"token": token, "providers": providers})

    def unregister(self, run_id: str) -> None:
        self._call("DELETE", run_id)


class RemoteGateway:
    """Hold one ephemeral run token for a directly reachable remote gateway."""

    def __init__(
        self,
        providers: Collection[str] = ("openai",),
        *,
        gateway_client=None,
        base_url: str | None = None,
        admin_token_file: str | Path | None = None,
        run_id: str | None = None,
        ssh_host: str | None = None,
    ):
        self.provider_names = tuple(dict.fromkeys(providers))
        if (
            not self.provider_names
            or not set(self.provider_names) <= SUPPORTED_PROVIDERS
        ):
            raise RemoteGatewayError(
                "Gateway providers must be openai and/or anthropic"
            )
        self.base_url = _base_url(base_url)
        self.gateway_client = gateway_client or GatewayAdminClient(
            self.base_url,
            self.provider_names,
            admin_token_file=admin_token_file,
            ssh_host=ssh_host,
        )
        configured = set(getattr(self.gateway_client, "providers", ()))
        if configured and not set(self.provider_names) <= configured:
            raise RemoteGatewayError(
                "Configured remote gateway does not configure providers: "
                + ", ".join(self.provider_names)
            )
        self.run_id = run_id or f"tau2-{secrets.token_hex(12)}"
        if not re.fullmatch(r"[A-Za-z0-9._-]+", self.run_id):
            raise RemoteGatewayError(
                "Gateway run ID must contain only letters, digits, dots, "
                "underscores, and hyphens"
            )
        self.api_key = secrets.token_urlsafe(32)
        self._closed = False
        self._forward = None
        self.gateway_client.register(
            self.run_id, self.api_key, list(self.provider_names)
        )
        self._ensure_forward()

    def _ensure_forward(self) -> None:
        if not getattr(self.gateway_client, "ssh_host", None):
            return
        parsed = urlsplit(self.base_url)
        if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            return
        port = parsed.port or 18780
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            pass
        self._forward = subprocess.Popen(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-f",
                "-N",
                "-L",
                f"{port}:127.0.0.1:18780",
                self.gateway_client.ssh_host,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def provider_api_base(self, provider: str) -> str:
        if provider not in self.provider_names:
            raise RemoteGatewayError(f"Provider {provider!r} is not registered")
        return f"{self.base_url}/runs/{quote(self.run_id, safe='')}/{provider}"

    @property
    def api_base(self) -> str:
        """Return the OpenAI base URL for the original single-provider caller."""
        return self.provider_api_base("openai")

    def close(self) -> None:
        if not self._closed:
            self.gateway_client.unregister(self.run_id)
            if self._forward is not None:
                self._forward.terminate()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


__all__ = [
    "DEFAULT_ADMIN_TOKEN_FILE",
    "GatewayAdminClient",
    "RemoteGateway",
    "RemoteGatewayError",
]
