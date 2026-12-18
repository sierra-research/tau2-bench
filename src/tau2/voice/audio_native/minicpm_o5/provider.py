"""MiniCPM-o 5.0 (ModelBest) realtime WebSocket client.

Implements the O5 Realtime wire protocol: `session.init` wrapped as
`{type, payload}`, 16 kHz float32 uplink units through `input.append`,
24 kHz float32 model audio in `response.spoken.delta`, tool results through
`input.tool_result`. Supports protocol versions 4 and 5 (v5 adds
`input_mode` and the omni video contract; audio event shapes are identical).

This is a transport adapter — it connects to any O5-compatible realtime
voice agent endpoint. The endpoint is expected to handle its own ASR,
TTS, and internal orchestration.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
from typing import Any, List, Optional

from loguru import logger

from tau2.environment.tool import Tool
from tau2.utils.retry import websocket_retry

try:
    from websockets.asyncio.client import ClientConnection, connect
except ImportError:  # pragma: no cover - older websockets
    from websockets import connect  # type: ignore

    ClientConnection = Any  # type: ignore

INPUT_RATE = 16000
OUTPUT_RATE = 24000
DEFAULT_MODEL = "MiniCPM-o-5.0"
# Environment variables (TAU2_O5_URL, TAU2_O5_REF_AUDIO, TAU2_O5_QUEUE_TIMEOUT_S,
# TAU2_O5_PROTOCOL) are resolved at runtime — never at import time — so values
# loaded later (dotenv, test fixtures) take effect.
DEFAULT_QUEUE_TIMEOUT_S = 600.0
# session.closed reasons that point at the deployment, not at what we sent
INFRA_CLOSE = {
    "backend_error",
    "worker_lost",
    "server_shutdown",
    "timeout",
    "idle_timeout",
    "upstream_unavailable",
}


class O5ProtocolError(RuntimeError):
    pass


class O5RealtimeProvider:
    def __init__(
        self,
        api_key: Optional[str] = None,
        url: Optional[str] = None,
        model: Optional[str] = None,
        protocol_version: Optional[str] = None,
    ):
        self.api_key = api_key or os.environ.get("TAU2_O5_GATEWAY_TOKEN")
        if not self.api_key:
            raise ValueError(
                "O5 gateway token not provided. Set TAU2_O5_GATEWAY_TOKEN."
            )
        resolved_url = url if url is not None else os.environ.get("TAU2_O5_URL", "")
        if not resolved_url.strip():
            raise ValueError(
                "O5 URL not provided. Set TAU2_O5_URL or pass url explicitly."
            )
        self.url = resolved_url
        self.model = model or DEFAULT_MODEL
        self.protocol_version = protocol_version or os.environ.get(
            "TAU2_O5_PROTOCOL", "5"
        )
        self.ws: Optional[ClientConnection] = None
        self.session_id: Optional[str] = None
        self.server_model: dict[str, Any] = {}
        self.rendered_tools: list[str] = []

    @property
    def is_connected(self) -> bool:
        if self.ws is None:
            return False
        try:
            from websockets.protocol import State

            return self.ws.state == State.OPEN
        except Exception:
            return not getattr(self.ws, "closed", False)

    def _url(self) -> str:
        sep = "&" if "?" in self.url else "?"
        return f"{self.url}{sep}mode=audio&token={self.api_key}"

    @websocket_retry
    async def connect(self) -> None:
        if self.is_connected:
            return
        logger.info(f"O5: connecting to {self.url} (model={self.model})")
        self.ws = await connect(
            self._url(),
            additional_headers={"Authorization": f"Bearer {self.api_key}"},
            open_timeout=30,
            max_size=None,
            ping_interval=20,
            ping_timeout=60,
        )

    def _tools_wire(self, tools: List[Tool]) -> list[dict[str, Any]]:
        wire = []
        for tool in tools:
            schema = tool.openai_schema
            wire.append(schema)
        return wire

    async def configure_session(
        self,
        system_prompt: str,
        tools: List[Tool],
        vad_config: Any = None,
        modality: str = "audio",
    ) -> None:
        if not self.is_connected:
            raise RuntimeError("O5: not connected")
        payload = {
            "mode": "full_duplex",
            "fc_duplex": True,
            "protocol_version": self.protocol_version,
            "generate_audio": True,
            "system": {
                "segments": [{"kind": "text", "text": system_prompt}],
                "tools": self._tools_wire(tools),
            },
            "config": {
                "decoding_policy": "constrained_decoding",
                "unit_policy": {"unit_sec": float(os.environ.get("TAU2_O5_UNIT_SEC", "1.0"))},
            },
        }
        # generate_audio=true requires an explicit reference voice; path to a
        # 16 kHz mono WAV file, set via env var when needed
        ref_audio = os.environ.get("TAU2_O5_REF_AUDIO", "")
        if ref_audio and os.path.exists(ref_audio):
            with open(ref_audio, "rb") as handle:
                payload["tts_prompt_audio"] = {
                    "source": "base64",
                    "format": "wav",
                    "data": base64.b64encode(handle.read()).decode(),
                }
        else:
            logger.warning(
                "O5: reference voice file missing (TAU2_O5_REF_AUDIO); "
                "generate_audio=true needs tts_prompt_audio"
            )
        await self.ws.send(json.dumps({"type": "session.init", "payload": payload}))
        queue_timeout_s = float(
            os.environ.get("TAU2_O5_QUEUE_TIMEOUT_S", str(DEFAULT_QUEUE_TIMEOUT_S))
        )
        deadline = asyncio.get_running_loop().time() + queue_timeout_s
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise O5ProtocolError("O5: timed out waiting for session.created")
            try:
                raw = await asyncio.wait_for(self.ws.recv(), min(remaining, 30.0))
            except asyncio.TimeoutError:
                continue
            message = json.loads(raw)
            kind = message.get("type")
            if kind == "session.created":
                self.session_id = message.get("session_id")
                self.server_model = dict(message.get("model") or {})
                prefill = message.get("system_prefill") or {}
                render = prefill.get("render") if isinstance(prefill, dict) else None
                if isinstance(render, str):
                    self.rendered_tools = _tool_names_in_render(render)
                logger.info(
                    f"O5: session created id={self.session_id} model={self.server_model} "
                    f"rendered_tools={self.rendered_tools or 'unknown'}"
                )
                return
            if kind == "session.closed":
                reason = str(message.get("reason") or "")
                detail = message.get("diagnostic") or message.get("message") or ""
                raise O5ProtocolError(
                    f"O5 closed the session before creation: {reason} {detail}"
                )
            if kind == "error":
                raise O5ProtocolError(
                    f"O5 rejected session.init: {json.dumps(message.get('error') or message, ensure_ascii=False)[:400]}"
                )
            if kind == "session.queue_done":
                logger.info("O5: queue done")

    async def send_audio_unit(self, pcm_f32: bytes, unit_index: int) -> None:
        if not self.is_connected:
            raise RuntimeError("O5: not connected")
        await self.ws.send(
            json.dumps(
                {
                    "type": "input.append",
                    "input": {
                        "input_id": f"unit_{unit_index:06d}",
                        "sample_rate": INPUT_RATE,
                        "audio_base64": base64.b64encode(pcm_f32).decode(),
                    },
                }
            )
        )

    async def send_tool_result(self, call_id: str, content: str) -> None:
        if not self.is_connected:
            raise RuntimeError("O5: not connected")
        await self.ws.send(
            json.dumps(
                {"type": "input.tool_result", "tool_call_id": call_id, "content": content}
            )
        )

    async def receive_events_for_duration(self, duration_seconds: float) -> List[dict]:
        events: List[dict] = []
        loop = asyncio.get_running_loop()
        end = loop.time() + duration_seconds
        while self.is_connected:
            remaining = end - loop.time()
            if remaining <= 0:
                break
            try:
                raw = await asyncio.wait_for(self.ws.recv(), timeout=remaining)
            except asyncio.TimeoutError:
                break
            try:
                message = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                logger.warning("O5: non-JSON frame dropped")
                continue
            audio = message.get("audio")
            if isinstance(audio, str):
                message["_audio"] = base64.b64decode(audio)
            events.append(message)
        return events

    async def disconnect(self) -> None:
        if self.ws is None:
            return
        try:
            if self.is_connected:
                await self.ws.send(json.dumps({"type": "session.close"}))
                try:
                    await asyncio.wait_for(self.ws.recv(), 5.0)
                except (asyncio.TimeoutError, Exception):
                    pass
        finally:
            try:
                await self.ws.close()
            except Exception:
                pass
            self.ws = None
            logger.info("O5: disconnected")


def _tool_names_in_render(render: str) -> list[str]:
    """Tool names the endpoint's prefill actually shows the model (`<tools>` block)."""
    start = render.find("<tools>")
    if start < 0:
        return []
    block = render[start : render.find("</tools>", start) if "</tools>" in render else len(render)]
    names = []
    for line in block.splitlines():
        stripped = line.strip()
        if stripped.startswith("- ") or stripped.startswith("* "):
            names.append(stripped[2:].split("(")[0].strip())
    return names
