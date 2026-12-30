"""WebSocket client for DigiSelf's Speech to Speech API (digiself).

One full-duplex call per WebSocket, in a subset of OpenAI's Realtime events
(GA names). Client to server: one ``session.update`` (the benchmark's system
prompt as ``instructions``, its tool schemas, the call's language and the
voice), then the caller's audio as binary frames of PCM16 mono 16 kHz, and for
each batch of tool results a ``conversation.item.create``
(``function_call_output``) per result followed by one ``response.create``.
Server to client: see ``events.py``. DigiSelf runs the conversation itself
(voice detection, turn-taking, barge-in) on the wall clock
and executes no tools: every tool call comes back to τ-bench.

The session turns off what the benchmark's caller does not expect: the
agent's own backchannels and its speaking up after a silence. It is never told
to speak first; τ-voice gives the caller the agent's greeting as text, so the
caller opens the call.

``connect`` waits for ``session.updated``, which the server sends once the
conversation is ready; an error or a timeout fails the connection instead of
letting the call run unconfigured. The API key is sent only in the
``Authorization`` header and is never logged.
"""

import asyncio
import json
import os
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import websockets
from loguru import logger
from websockets.protocol import State

from tau2.config import (
    DEFAULT_DIGISELF_HANDSHAKE_TIMEOUT_SECONDS,
    DEFAULT_DIGISELF_INPUT_SAMPLE_RATE,
    DEFAULT_DIGISELF_OUTPUT_SAMPLE_RATE,
    DEFAULT_DIGISELF_REALTIME_URL,
    DEFAULT_LANGUAGE,
)
from tau2.environment.tool import Tool
from tau2.voice.audio_native.digiself import events as ev

URL_ENV = "DIGISELF_REALTIME_URL"
API_KEY_ENV = "DIGISELF_API_KEY"
VOICE_ENV = "DIGISELF_VOICE"
SESSION_EXTRA_ENV = "DIGISELF_SESSION_EXTRA"
_LOOPBACK = {"localhost", "127.0.0.1", "::1"}


def session_extra() -> Dict[str, Any]:
    """Further session settings from ``DIGISELF_SESSION_EXTRA`` (a JSON object).

    For experiments against a server that accepts settings this adapter does
    not send by itself; a released run sets none.
    """
    raw = os.environ.get(SESSION_EXTRA_ENV, "").strip()
    if not raw:
        return {}
    extra = json.loads(raw)
    if not isinstance(extra, dict):
        raise ValueError(f"{SESSION_EXTRA_ENV} must be a JSON object")
    return extra


class _NoRedirectConnect(websockets.connect):
    """Never forward the API key to a redirect destination."""

    def process_redirect(self, exc: Exception) -> Exception:
        return exc


def redact_url(url: str) -> str:
    """The URL without credentials, query or fragment, for logs."""
    parts = urlsplit(url)
    port = f":{parts.port}" if parts.port else ""
    return f"{parts.scheme}://{parts.hostname or ''}{port}{parts.path}"


def validate_url(url: str) -> str:
    """Check the API URL; the key travels in plaintext only to a local server."""
    parts = urlsplit(url)
    try:
        parts.port  # raises on a malformed port; the message must not echo the URL
    except ValueError:
        raise ValueError(f"{URL_ENV} has an invalid port") from None
    if parts.scheme not in ("ws", "wss") or not parts.hostname:
        raise ValueError(f"{URL_ENV} must be a ws:// or wss:// URL with a host")
    if parts.username or parts.password:
        raise ValueError(f"Do not put credentials in {URL_ENV}; use {API_KEY_ENV}")
    if parts.scheme == "ws" and parts.hostname not in _LOOPBACK:
        raise ValueError("Use wss:// to send the API key to a non-local server")
    return url


def url_with_model(url: str, model: Optional[str]) -> str:
    """The URL with ``?model=``, unless it names a model already."""
    parts = urlsplit(url)
    query = parse_qsl(parts.query, keep_blank_values=True)
    if not model or any(key == "model" for key, _ in query):
        return url
    query.append(("model", model))
    return urlunsplit(parts._replace(query=urlencode(query)))


def format_tools(tools: List[Tool]) -> List[Dict[str, Any]]:
    """τ-bench tools as ``{"type":"function", name, description, parameters}``."""
    out: List[Dict[str, Any]] = []
    for tool in tools:
        schema = tool.openai_schema
        fn = schema.get("function", schema)
        out.append(
            {
                "type": "function",
                "name": fn.get("name"),
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {"type": "object"}),
            }
        )
    return out


def session_language(language: Optional[str]) -> str:
    """The call's language as DigiSelf's base code (``pt-BR`` -> ``pt``)."""
    return (language or DEFAULT_LANGUAGE).split("-")[0].lower()


def _close_reason(e: websockets.ConnectionClosed) -> str:
    frame = e.rcvd or e.sent
    return f"code={frame.code}, reason={frame.reason!r}" if frame else "no close frame"


class DigiSelfProvider:
    """One DigiSelf session: ``connect`` -> send/receive -> ``disconnect``."""

    def __init__(
        self,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        voice: Optional[str] = None,
        model: Optional[str] = None,
        intelligence_level: Optional[str] = None,
        language: Optional[str] = None,
        handshake_timeout_s: float = DEFAULT_DIGISELF_HANDSHAKE_TIMEOUT_SECONDS,
    ):
        """Settings default to ``DIGISELF_REALTIME_URL`` / ``DIGISELF_API_KEY`` /
        ``DIGISELF_VOICE``; nothing is checked until ``connect``.

        Args:
            url: The API's WebSocket URL.
            api_key: Sent as ``Authorization: Bearer`` (required).
            voice: The agent's voice, a DigiSelf voice ID (required).
            model: Sent as ``model`` in the URL; None leaves the choice to the
                server.
            intelligence_level: Sent as the session's ``intelligence_level``
                ("standard" or "high"); None leaves the choice to the server.
            language: The call's language (``en`` when None).
        """
        if url is None:
            url = os.environ.get(URL_ENV) or DEFAULT_DIGISELF_REALTIME_URL
        if api_key is None:
            api_key = os.environ.get(API_KEY_ENV, "")
        if voice is None:
            voice = os.environ.get(VOICE_ENV, "")
        self.url = url.strip()
        self.api_key = api_key.strip()
        self.voice = voice.strip()
        self.model = model
        self.intelligence_level = intelligence_level
        self.language = session_language(language)
        self.handshake_timeout_s = handshake_timeout_s
        self.ws: Optional[Any] = None
        # DigiSelf's session id (session.created), saved on the simulation run.
        self.session_id: Optional[str] = None
        # The last error event of this session, to explain a dropped call.
        self.last_error: Optional[ev.DigiSelfError] = None
        self._pending: List[ev.DigiSelfEvent] = []
        # Serializes writes: the caller's audio streams continuously while tool
        # results are sent from the tick loop.
        self._send_lock: Optional[asyncio.Lock] = None

    @property
    def is_connected(self) -> bool:
        return self.ws is not None and self.ws.state == State.OPEN

    def session_update(self, system_prompt: str, tools: List[Tool]) -> Dict[str, Any]:
        """The one ``session.update`` of a call."""
        session: Dict[str, Any] = {
            "type": "realtime",
            "instructions": system_prompt,
            "tools": format_tools(tools),
            "tool_choice": "auto",
            "language": self.language,
            "backchannel": False,
            "proactive_speech": "off",
            "audio": {
                "input": {
                    "format": {
                        "type": "audio/pcm",
                        "rate": DEFAULT_DIGISELF_INPUT_SAMPLE_RATE,
                    }
                },
                "output": {
                    "format": {
                        "type": "audio/pcm",
                        "rate": DEFAULT_DIGISELF_OUTPUT_SAMPLE_RATE,
                    },
                    "voice": self.voice,
                },
            },
        }
        if self.intelligence_level:
            session["intelligence_level"] = self.intelligence_level
        session.update(session_extra())
        return {"type": "session.update", "session": session}

    async def connect(self, system_prompt: str, tools: List[Tool]) -> None:
        """Open the socket, send ``session.update``, await ``session.updated``."""
        if not self.api_key:
            raise ValueError(f"{API_KEY_ENV} is not set")
        if not all(33 <= ord(c) <= 126 for c in self.api_key):
            raise ValueError(f"{API_KEY_ENV} must be an ASCII token without spaces")
        if not self.voice:
            raise ValueError(
                f"{VOICE_ENV} is not set: set it to the DigiSelf voice ID of the "
                "agent's voice"
            )
        url = validate_url(self.url)
        if self.ws is not None:
            await self.disconnect()
        logger.info(f"DigiSelf: connecting to {redact_url(url)}")
        self.session_id, self.last_error, self._pending = None, None, []
        self._send_lock = asyncio.Lock()
        self.ws = await _NoRedirectConnect(
            url_with_model(url, self.model),
            additional_headers={"Authorization": f"Bearer {self.api_key}"},
            max_size=None,
        )
        try:
            await self._send(json.dumps(self.session_update(system_prompt, tools)))
            await asyncio.wait_for(self._await_ready(), self.handshake_timeout_s)
        except asyncio.TimeoutError as e:
            await self.disconnect()
            raise RuntimeError(
                f"DigiSelf did not confirm session.update within "
                f"{self.handshake_timeout_s:g}s"
            ) from e
        except Exception:
            await self.disconnect()
            raise
        logger.info(
            f"DigiSelf: session {self.session_id} ready "
            f"(model={self.model or 'server default'}, tools={len(tools)}, "
            f"language={self.language}, "
            f"level={self.intelligence_level or 'server default'})"
        )

    async def _await_ready(self) -> None:
        while True:
            event = self._parse(await self._recv())
            if isinstance(event, ev.DigiSelfSession):
                if event.type == ev.SESSION_UPDATED:
                    return
            elif isinstance(event, ev.DigiSelfError):
                raise RuntimeError(f"DigiSelf rejected the session: {event.describe()}")
            elif event is not None:
                self._pending.append(event)

    async def disconnect(self) -> None:
        ws, self.ws = self.ws, None
        if ws is None:
            return
        try:
            await ws.close()
        except Exception as e:
            logger.debug(f"DigiSelf: error closing the socket: {e}")
        logger.info("DigiSelf: disconnected")

    async def send_audio(self, audio_pcm16: bytes) -> None:
        """Send one frame of the caller's audio (PCM16 mono 16 kHz)."""
        if audio_pcm16:
            await self._send(audio_pcm16)

    async def send_tool_results(
        self, results: List[tuple[str, str]], request_response: bool = True
    ) -> None:
        """Return one batch of tool outputs as ``(call_id, output)`` pairs.

        The server continues by itself once every call of the batch has its
        output; the ``response.create`` after the batch is the documented way
        to ask for it and is harmless.
        """
        for call_id, output in results:
            await self._send(
                json.dumps(
                    {
                        "type": "conversation.item.create",
                        "item": {
                            "type": "function_call_output",
                            "call_id": call_id,
                            "output": output,
                        },
                    }
                )
            )
        if results and request_response:
            await self._send(json.dumps({"type": "response.create"}))

    async def recv_event(self) -> Optional[ev.DigiSelfEvent]:
        """The next server event; None for a frame that is not an event.

        Raises RuntimeError once the connection has closed.
        """
        if self._pending:
            return self._pending.pop(0)
        return self._parse(await self._recv())

    async def _send(self, message: Any) -> None:
        if self.ws is None or self._send_lock is None:
            raise RuntimeError("Not connected to DigiSelf. Call connect() first.")
        try:
            async with self._send_lock:
                await self.ws.send(message)
        except websockets.ConnectionClosed as e:
            raise RuntimeError(
                f"DigiSelf connection closed ({_close_reason(e)})"
            ) from e

    async def _recv(self) -> Any:
        if self.ws is None:
            raise RuntimeError("Not connected to DigiSelf. Call connect() first.")
        try:
            return await self.ws.recv()
        except websockets.ConnectionClosed as e:
            raise RuntimeError(
                f"DigiSelf connection closed ({_close_reason(e)})"
            ) from e

    def _parse(self, raw: Any) -> Optional[ev.DigiSelfEvent]:
        if isinstance(raw, (bytes, bytearray)):
            logger.warning(f"DigiSelf: ignoring a binary frame ({len(raw)} bytes)")
            return None
        try:
            data = json.loads(raw)
        except ValueError:
            logger.warning("DigiSelf: ignoring a frame that is not JSON")
            return None
        if not isinstance(data, dict):
            return None
        event = ev.parse_digiself_event(data)
        if isinstance(event, ev.DigiSelfSession):
            self.session_id = event.session_id or self.session_id
        elif isinstance(event, ev.DigiSelfError):
            self.last_error = event
        return event
