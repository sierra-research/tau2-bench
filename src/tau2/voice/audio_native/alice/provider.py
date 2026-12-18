"""WebSocket realtime provider for the A.L.I.C.E. (Project Alicization) voice agent.

Connects to an A.L.I.C.E. realtime endpoint over WebSocket using the standard
OpenAI Realtime GA wire protocol with 8 kHz G.711 mu-law telephony audio.

Environment variables:
    ALICE_WS_URL: WebSocket endpoint URL (``ws://...`` or ``wss://...``).
    ALICE_API_KEY: Optional Bearer token sent in the ``Authorization`` header.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
from typing import AsyncGenerator, Dict, List, Optional
from urllib.parse import urlsplit, urlunsplit

import websockets
from dotenv import load_dotenv
from loguru import logger

from tau2.data_model.audio import TELEPHONY_AUDIO_FORMAT, AudioFormat
from tau2.environment.tool import Tool
from tau2.utils.retry import websocket_retry
from tau2.voice.audio_native.openai.events import (
    BaseRealtimeEvent,
    TimeoutEvent,
    UnknownEvent,
    parse_realtime_event,
)
from tau2.voice.utils.openai_utils import audio_format_to_openai

load_dotenv()

ALICE_WS_URL_ENV = "ALICE_WS_URL"
ALICE_API_KEY_ENV = "ALICE_API_KEY"
DEFAULT_ALICE_MODEL = "alice"


def sanitize_endpoint_url(url: Optional[str]) -> Optional[str]:
    """Return scheme://host[:port]/path with credentials and query stripped."""
    if not url:
        return None
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


class AliceRealtimeProvider:
    """WebSocket client for an A.L.I.C.E. realtime telephony endpoint."""

    DEFAULT_MODEL = DEFAULT_ALICE_MODEL

    def __init__(
        self,
        *,
        ws_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.base_url = (
            ws_url if ws_url is not None else os.environ.get(ALICE_WS_URL_ENV)
        )
        if not self.base_url:
            raise ValueError(
                f"A.L.I.C.E. WebSocket URL not provided. Set {ALICE_WS_URL_ENV}."
            )
        if not self.base_url.startswith(("ws://", "wss://")):
            raise ValueError(f"{ALICE_WS_URL_ENV} must be a ws:// or wss:// URL")

        self.api_key = (
            api_key if api_key is not None else os.environ.get(ALICE_API_KEY_ENV)
        )
        self.model = model or self.DEFAULT_MODEL
        self.ws: Optional[websockets.WebSocketClientProtocol] = None
        self._audio_format: AudioFormat = TELEPHONY_AUDIO_FORMAT
        self.session_id: Optional[str] = None

    @property
    def is_connected(self) -> bool:
        if self.ws is None:
            return False
        from websockets.protocol import State

        return self.ws.state == State.OPEN

    @property
    def audio_format(self) -> AudioFormat:
        return self._audio_format

    def _build_connect_url(self) -> str:
        parts = urlsplit(self.base_url)
        if parts.query:
            return self.base_url
        return f"{self.base_url}?model={self.model}"

    @websocket_retry
    async def connect(self) -> None:
        """Open the WebSocket connection and wait for ``session.created``."""
        if self.is_connected:
            return

        url = self._build_connect_url()
        headers: Dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        self.ws = await websockets.connect(
            url,
            additional_headers=headers or None,
            max_size=None,
        )

        raw = await self.ws.recv()
        data = json.loads(raw)
        if data.get("type") != "session.created":
            await self.ws.close()
            self.ws = None
            raise RuntimeError(f"Expected session.created, got {data.get('type')}")

        session_data = data.get("session", {})
        self.session_id = session_data.get("id")
        logger.info(
            f"A.L.I.C.E. Realtime API: session created (session_id={self.session_id})"
        )

    async def disconnect(self) -> None:
        """Close the WebSocket connection gracefully."""
        if self.ws is not None:
            logger.info("A.L.I.C.E. Realtime API: disconnecting WebSocket connection")
            await self.ws.close()
            self.ws = None

    def _format_tools_for_api(self, tools: List[Tool]) -> List[Dict]:
        formatted = []
        for tool in tools:
            schema = tool.openai_schema
            formatted.append(
                {
                    "type": "function",
                    "name": schema["function"]["name"],
                    "description": schema["function"]["description"],
                    "parameters": schema["function"]["parameters"],
                }
            )
        return formatted

    async def configure_session(
        self,
        system_prompt: str,
        tools: List[Tool],
        modality: str = "audio",
        audio_format: Optional[AudioFormat] = None,
    ) -> None:
        """Configure the realtime session with benchmark instructions, tools, and audio format."""
        if not self.is_connected or self.ws is None:
            raise RuntimeError(
                "Not connected to A.L.I.C.E. endpoint. Call connect() first."
            )

        if modality != "audio":
            raise ValueError(f"alice supports audio modality only, got {modality!r}")

        if audio_format is None:
            audio_format = TELEPHONY_AUDIO_FORMAT
        self._audio_format = audio_format

        audio_fmt = audio_format_to_openai(audio_format)
        session = {
            "type": "realtime",
            "instructions": system_prompt,
            "output_modalities": ["audio"],
            "tools": self._format_tools_for_api(tools),
            "tool_choice": "auto",
            "audio": {
                "input": {
                    "format": audio_fmt,
                    "turn_detection": {"type": "server_vad"},
                },
                "output": {
                    "format": audio_fmt,
                },
            },
        }
        await self.ws.send(json.dumps({"type": "session.update", "session": session}))

        while True:
            raw = await self.ws.recv()
            data = json.loads(raw)
            event_type = data.get("type", "")
            if event_type == "session.updated":
                break
            if event_type == "error":
                error_msg = data.get("error", {}).get("message", "Unknown error")
                raise RuntimeError(
                    f"A.L.I.C.E. session configuration failed: {error_msg}"
                )

    async def send_audio(self, audio_data: bytes) -> None:
        """Append encoded telephony audio bytes to the input audio buffer."""
        if not self.is_connected or self.ws is None:
            raise RuntimeError("Not connected to A.L.I.C.E. endpoint")
        audio_b64 = base64.b64encode(audio_data).decode("ascii")
        await self.ws.send(
            json.dumps({"type": "input_audio_buffer.append", "audio": audio_b64})
        )

    async def send_tool_result(
        self, call_id: str, result: str, request_response: bool = True
    ) -> None:
        """Send a tool call output item back to the agent."""
        if not self.is_connected or self.ws is None:
            raise RuntimeError("Not connected to A.L.I.C.E. endpoint")

        await self.ws.send(
            json.dumps(
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": result,
                    },
                }
            )
        )
        if request_response:
            await self.ws.send(json.dumps({"type": "response.create"}))

    async def truncate_item(
        self,
        item_id: str,
        content_index: int,
        audio_end_ms: int,
    ) -> None:
        """Report exact cumulative played milliseconds on barge-in."""
        if not self.is_connected or self.ws is None:
            raise RuntimeError("Not connected to A.L.I.C.E. endpoint")
        await self.ws.send(
            json.dumps(
                {
                    "type": "conversation.item.truncate",
                    "item_id": item_id,
                    "content_index": content_index,
                    "audio_end_ms": max(0, int(audio_end_ms)),
                }
            )
        )

    async def receive_events(self) -> AsyncGenerator[BaseRealtimeEvent, None]:
        """Yield parsed realtime events, emitting TimeoutEvent every 10ms when idle."""
        if not self.is_connected or self.ws is None:
            raise RuntimeError("Not connected to A.L.I.C.E. endpoint")

        while self.is_connected:
            try:
                raw_message = await asyncio.wait_for(self.ws.recv(), timeout=0.01)
                data = json.loads(raw_message)
                yield parse_realtime_event(data)
            except asyncio.TimeoutError:
                yield TimeoutEvent(type="timeout")
            except websockets.ConnectionClosed as exc:
                logger.error(
                    f"A.L.I.C.E. Realtime API: WebSocket closed "
                    f"(code={exc.code}, reason='{exc.reason or 'no reason provided'}')"
                )
                raise RuntimeError(
                    f"WebSocket connection closed unexpectedly "
                    f"(code={exc.code}, reason='{exc.reason or 'no reason provided'}')"
                ) from exc
            except Exception as exc:
                logger.error(
                    f"A.L.I.C.E. Realtime API: Error receiving event: "
                    f"{type(exc).__name__}: {exc}"
                )
                yield UnknownEvent(type="error", raw={"error": str(exc)})

    async def receive_events_for_duration(
        self, duration_seconds: float
    ) -> List[BaseRealtimeEvent]:
        """Collect all non-timeout events within the tick's remaining time budget."""
        events: List[BaseRealtimeEvent] = []
        loop = asyncio.get_running_loop()
        end_time = loop.time() + max(0.0, duration_seconds)

        async for event in self.receive_events():
            if not isinstance(event, TimeoutEvent):
                events.append(event)
            if loop.time() >= end_time:
                break

        return events
