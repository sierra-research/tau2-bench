"""Gemini API Live Interactions session for tau2's GeminiLiveProvider.

`InteractionsLiveSession` speaks the public Live Interactions WebSocket
(`wss://<host>/v1beta/interactions/live`) and exposes the subset of the
google-genai `AsyncSession` interface that `GeminiLiveProvider` uses
(`send_realtime_input`, `send_tool_response`, `receive`, async context
manager). Because the google-genai SDK does not yet expose a Live Interactions
client, this uses `websockets` directly.

Session behavior handled here:
- When the server closes the WebSocket unexpectedly (for example on a stream
  deadline), the session reattaches with `interaction.connect`. Output events
  replayed by the server are deduplicated by `seq_num`; `function_result`
  frames that failed to send or were sent shortly before the close are re-sent
  unless the model has already moved on (started a new step or invoked a new
  function).
- A model turn normally ends with `step.stop` on the step that carried its
  audio. When the server emits an explicit `playback_interruption` event, the
  session surfaces an interrupted turn boundary immediately and deduplicates
  the trailing `step.stop` for that step. Otherwise, barge-in is inferred when
  the audio step stops shortly after `SPEECH_STARTED`.
"""

import array
import asyncio
import collections
import copy
import json
import time
from typing import Any, AsyncIterator, Awaitable, Callable, Mapping, Optional

import websockets
from loguru import logger
from websockets.asyncio.client import connect as ws_connect

from tau2.voice.audio_native.gemini.interactions_live import messages, wire

# A model step that stops within this window after SPEECH_STARTED counts as
# interrupted.
DEFAULT_INTERRUPT_WINDOW_SECONDS = 1.5
# Function results sent this long before a close, with no new model activity
# since, are re-sent after reattaching.
_RESEND_WINDOW_SECONDS = 3.0
_HANDSHAKE_TIMEOUT_SECONDS = 30.0
_MAX_RECONNECT_ATTEMPTS = 8

# tau2's Gemini adapter expects 24 kHz output audio; resample if the server
# streams at a different sample rate (e.g. 16 kHz).
OUTPUT_SAMPLE_RATE = 24000

_TURN_END = object()
_CLOSED = object()

ConnectFn = Callable[..., Awaitable[Any]]
PrepareConnectionFn = Callable[
    [str, Optional[dict[str, Any]], Optional[str]],
    Awaitable[tuple[str, dict[str, str], Optional[str]]],
]


def _strip_start_of_speech_sensitivity(
    frame: dict[str, Any],
) -> Optional[dict[str, Any]]:
    """Returns a copy of `frame` without `audio_config.start_of_speech_sensitivity`."""
    gen_cfg = frame.get("generation_config")
    if not isinstance(gen_cfg, Mapping):
        return None
    audio_cfg = gen_cfg.get("audio_config")
    if not isinstance(audio_cfg, Mapping) or (
        "start_of_speech_sensitivity" not in audio_cfg
    ):
        return None
    stripped = copy.deepcopy(frame)
    stripped["generation_config"]["audio_config"].pop(
        "start_of_speech_sensitivity", None
    )
    return stripped


def _is_rejected_start_of_speech_sensitivity_error(exc: BaseException) -> bool:
    """Returns True if `exc` indicates the server does not accept start_of_speech_sensitivity.

    Covers servers that predate the field (`parameter_unknown`) and models
    without server VAD (e.g. continuous full-duplex models), which reject it
    with "start_of_speech_sensitivity is not supported for this model".
    """
    msg = str(exc).lower()
    return "start_of_speech_sensitivity" in msg and any(
        token in msg
        for token in (
            "parameter_unknown",
            "unknown parameter",
            "unknown field",
            "unknown name",
            "not supported for this model",
        )
    )


def _usage_message(usage: Mapping[str, Any]) -> messages.LiveServerMessage:
    """Converts a normalized `wire.parse_usage` dict to a `LiveServerMessage`."""

    def _details(key: str) -> Optional[list[messages.ModalityTokenCount]]:
        raw = usage.get(key)
        if not raw:
            return None
        return [
            messages.ModalityTokenCount(
                modality=entry.get("modality"),
                token_count=entry.get("token_count"),
            )
            for entry in raw
        ]

    return messages.LiveServerMessage(
        usage_metadata=messages.UsageMetadata(
            prompt_token_count=usage.get("prompt_token_count"),
            response_token_count=usage.get("response_token_count"),
            cached_content_token_count=usage.get("cached_content_token_count"),
            thoughts_token_count=usage.get("thoughts_token_count"),
            total_token_count=usage.get("total_token_count"),
            prompt_tokens_details=_details("prompt_tokens_details"),
            response_tokens_details=_details("response_tokens_details"),
        )
    )


def _with_store_false(frame: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Returns a copy of `frame` with explicit `store: False`, or None if already False."""
    if frame.get("store") is False:
        return None
    updated = copy.deepcopy(frame)
    updated["store"] = False
    return updated


def _is_store_not_supported_error(exc: BaseException) -> bool:
    """Returns True if `exc` indicates the server rejected `store=true`/unset."""
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "store=true",
            "store = true",
            "store=false",
            "store = false",
        )
    ) and any(
        token in msg
        for token in (
            "invalid_argument",
            "invalid_request",
            "do not support",
            "not supported",
            "must be false",
        )
    )


class InteractionsLiveError(RuntimeError):
    """Raised when the Live Interactions session fails."""


async def _default_connect(url: str, headers: dict[str, str]) -> Any:
    return await ws_connect(
        url,
        additional_headers=headers,
        open_timeout=_HANDSHAKE_TIMEOUT_SECONDS,
        max_size=None,
    )


class LinearResampler:
    """Streaming linear-interpolation resampler for mono PCM16 (little-endian)."""

    def __init__(self, src_rate: int, dst_rate: int) -> None:
        self._step = src_rate / dst_rate
        self._pos = 0.0
        self._prev: Optional[int] = None

    def process(self, data: bytes) -> bytes:
        samples = array.array("h")
        samples.frombytes(data[: len(data) // 2 * 2])
        x = ([self._prev] if self._prev is not None else []) + samples.tolist()
        if len(x) < 2:
            if x:
                self._prev = x[-1]
            return b""
        out = array.array("h")
        pos = self._pos
        last = len(x) - 1
        while pos < last:
            i = int(pos)
            out.append(int(x[i] + (x[i + 1] - x[i]) * (pos - i)))
            pos += self._step
        self._pos = pos - last
        self._prev = x[-1]
        return out.tobytes()


class InteractionsLiveSession:
    """A Live Interactions session that looks like a google-genai AsyncSession.

    Use as an async context manager: entering opens the WebSocket and creates
    the interaction; exiting completes it.
    """

    def __init__(
        self,
        *,
        model: Optional[str],
        config: Any,
        api_key: str,
        base_url: Optional[str] = None,
        input_mime_type: str = "audio/pcm;rate=8000",
        thinking_level: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        store: Optional[bool] = None,
        interrupt_window_seconds: float = DEFAULT_INTERRUPT_WINDOW_SECONDS,
        connect_fn: Optional[ConnectFn] = None,
        prepare_connection: Optional[PrepareConnectionFn] = None,
    ) -> None:
        """Initializes the session (does not connect).

        Args:
            model: Model name, e.g. "models/gemini-3.8-live-extended-thinking".
            config: The `LiveConnectConfig` built by `GeminiLiveProvider`; its
                system instruction, tools, thinking level, speech config,
                VAD / activity detection settings, and input transcription
                hints are forwarded.
            api_key: Gemini API key.
            base_url: Optional endpoint override, see `wire.resolve_ws_url`
                (defaults to `generativelanguage.googleapis.com`).
            input_mime_type: Mime type of the audio sent with
                `send_realtime_input`.
            thinking_level: Overrides the config's thinking level.
            extra_headers: Optional additional HTTP headers included on
                WebSocket handshakes.
            store: Optional explicit `store` flag on `interaction.create` (e.g.
                `False` for stateless continuous-audio live sessions).
            interrupt_window_seconds: See the module docstring.
            connect_fn: Test or transport hook replacing `websockets` connect;
                called as `await connect_fn(url, headers)`.
            prepare_connection: Optional async hook returning
                `(ws_url, headers, interaction_id)` before each handshake;
                called as `await prepare_connection(url, create_frame, interaction_id)`.
                When an `interaction_id` is returned on initial connect, the
                session attaches via `interaction.connect`.
        """
        if not api_key:
            raise ValueError("The Live Interactions API needs a Gemini API key.")
        self._url = wire.resolve_ws_url(base_url)
        self._api_key = api_key
        self._extra_headers = dict(extra_headers) if extra_headers else {}
        self._interrupt_window_seconds = interrupt_window_seconds
        self._connect_fn = connect_fn or _default_connect
        self._prepare_connection = prepare_connection
        self._input_mime_type = (input_mime_type or "").strip()

        config_thinking = _thinking_level_from_config(config)
        voice, speech_language = _speech_from_config(config)
        vad_mode, sos_sensitivity = _vad_from_config(config)
        enable_transcription, transcription_codes = _transcription_from_config(config)
        self._create_frame = wire.build_create(
            model=model,
            system_instruction=wire.system_instruction_text(
                wire.get_field(config, "system_instruction", "systemInstruction")
            ),
            tools=wire.tools_from_declarations(wire.get_field(config, "tools")),
            thinking_level=thinking_level or config_thinking,
            input_mime_type=input_mime_type,
            voice=voice,
            speech_language=speech_language,
            vad_mode=vad_mode,
            start_of_speech_sensitivity=sos_sensitivity,
            enable_input_transcription=enable_transcription,
            transcription_language_codes=transcription_codes,
            store=store,
        )

        self.interaction_id: Optional[str] = None
        self.reconnect_count = 0
        self.last_response_headers: Optional[dict[str, str]] = None
        self._ws: Any = None
        self._stream_started_at = 0.0
        self._last_seq = 0
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        self._reader_task: Optional[asyncio.Task[None]] = None
        self._lock = asyncio.Lock()
        self._ws_ready = asyncio.Event()
        self._closing = False
        self._fatal_error: Optional[InteractionsLiveError] = None
        self._reconnecting = False
        self._audio_stream_started = False
        self._emitted_usage = False
        # (sent_at, model activity count when sent, frame) of recently sent
        # function results.
        self._recent_results: collections.deque[tuple[float, int, dict[str, Any]]] = (
            collections.deque()
        )
        # Counts new model steps and function invocations. A function result
        # followed by either has most likely reached the server, so it isn't
        # re-sent after a reattach.
        self._model_activity = 0
        # Function results whose send hit a closed WebSocket; always re-sent.
        self._unsent_results: list[dict[str, Any]] = []
        # Steps that carried model output, and when the user last started
        # speaking.
        self._output_steps: set[Any] = set()
        # Steps that carry the user's side (e.g. echoed caller audio with
        # role "user").
        self._user_steps: set[Any] = set()
        # Top-level continuous output audio streams: stream_id -> sample_rate.
        self._active_output_streams: dict[str, Optional[int]] = {}
        self._output_streams_with_audio: set[str] = set()
        self._last_output_stream_id: Optional[str] = None
        self._is_continuous_audio = False
        # Top-level continuous live speech transcripts: transcript_id -> source.
        self._transcript_sources: dict[str, str] = {}
        self._model_transcript_buffers: dict[str, list[str]] = {}
        self._recent_model_transcripts: collections.deque[str] = collections.deque(
            maxlen=8
        )
        # Tracks whether model output was emitted since the last _TURN_END so
        # `interaction.status_update(idle)` closes continuous-audio turns once
        # without duplicating `step.stop` / `output.audio.end` / interruption turns.
        self._turn_has_unflushed_output = False
        self._reconnect_requested = False
        self._speech_started_at: Optional[float] = None
        # One resampler per output step/stream, so overlapping outputs don't
        # share state.
        self._resamplers: dict[Any, LinearResampler] = {}
        self._logged_resample_rate: Optional[int] = None

        # -------------------------------------------------------------------------
        # Context manager.
        # -------------------------------------------------------------------------

    async def _open_initial(
        self, create_frame: dict[str, Any]
    ) -> tuple[Any, list[wire.WireEvent], Optional[str]]:
        if self._prepare_connection is not None:
            try:
                url, headers, precreated_id = await self._prepare_connection(
                    self._url, create_frame, None
                )
            except InteractionsLiveError:
                raise
            except Exception as e:
                raise InteractionsLiveError(str(e)) from e
            if precreated_id:
                ws, events = await self._open(
                    wire.build_connect(precreated_id),
                    expect="connected",
                    url=url,
                    headers=headers,
                )
                return ws, events, precreated_id
            ws, events = await self._open(
                create_frame, expect="created", url=url, headers=headers
            )
        else:
            ws, events = await self._open(create_frame, expect="created")
        interaction_id = None
        for event in events:
            if event.kind == "created":
                interaction_id = event.interaction_id
        return ws, events, interaction_id

    async def __aenter__(self) -> "InteractionsLiveSession":
        ws = None
        interaction_id = None
        for _ in range(3):
            try:
                ws, _, interaction_id = await self._open_initial(self._create_frame)
                break
            except InteractionsLiveError as e:
                if _is_rejected_start_of_speech_sensitivity_error(e):
                    fallback = _strip_start_of_speech_sensitivity(self._create_frame)
                    if fallback is not None:
                        logger.warning(
                            "Live Interactions server rejected"
                            " audio_config.start_of_speech_sensitivity ({});"
                            " retrying without it",
                            e,
                        )
                        self._create_frame = fallback
                        continue
                if _is_store_not_supported_error(e):
                    fallback = _with_store_false(self._create_frame)
                    if fallback is not None:
                        logger.warning(
                            "Live Interactions server rejected"
                            " interaction.create without store=false ({});"
                            " retrying with store=false",
                            e,
                        )
                        self._create_frame = fallback
                        continue
                raise
        if not interaction_id:
            await _close_quietly(ws)
            raise InteractionsLiveError("interaction.created had no interaction_id")
        self.interaction_id = interaction_id
        self._install(ws)
        logger.info(
            "Live Interactions session {} created on {} (model={})",
            self.interaction_id,
            self._url,
            self._create_frame["model"],
        )
        self._reader_task = asyncio.create_task(self._read_loop())
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.close()

    async def close(self) -> None:
        """Completes the interaction and closes the WebSocket."""
        if self._closing:
            return
        self._closing = True
        # Wake senders blocked on a reattach; they see _closing and return.
        self._ws_ready.set()
        ws = self._ws
        if ws is not None:
            try:
                if self._audio_stream_started:
                    self._audio_stream_started = False
                    await asyncio.wait_for(
                        ws.send(json.dumps(wire.build_audio_stop())),
                        timeout=2.0,
                    )
                await asyncio.wait_for(
                    ws.send(json.dumps(wire.build_complete())), timeout=2.0
                )
            except Exception:
                pass
            await _close_quietly(ws)
        self._audio_stream_started = False
        if self._reader_task is not None:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except (asyncio.CancelledError, Exception):
                pass
        self._queue.put_nowait(_CLOSED)
        logger.info("Live Interactions session {} closed", self.interaction_id)

        # -------------------------------------------------------------------------
        # AsyncSession interface used by GeminiLiveProvider.
        # -------------------------------------------------------------------------

    @property
    def is_continuous_audio(self) -> bool:
        """Whether the server has opened a continuous output audio stream."""
        return self._is_continuous_audio

    async def send_realtime_input(self, *, audio: Any = None, **unused: Any) -> None:
        """Sends an audio chunk (`types.Blob` or dict with `data`)."""
        del unused
        data = wire.get_field(audio, "data") if audio is not None else None
        if not data:
            return
        raw_mime = wire.get_field(audio, "mime_type", "mimeType")
        mime_type = (str(raw_mime).strip() if raw_mime else "") or self._input_mime_type
        await self._send_audio(bytes(data), mime_type)

    async def send_tool_response(
        self, *, function_responses: Any = (), **unused: Any
    ) -> None:
        """Sends one `function_result` per google-genai `FunctionResponse`."""
        del unused
        if not isinstance(function_responses, (list, tuple)):
            function_responses = [function_responses]
        for response in function_responses:
            frame = wire.build_function_result(
                call_id=wire.get_field(response, "id") or "",
                name=wire.get_field(response, "name") or "",
                response=wire.get_field(response, "response"),
            )
            await self._send(frame)

    async def receive(self) -> AsyncIterator[messages.LiveServerMessage]:
        """Yields server messages for one model turn, like AsyncSession.receive."""
        while True:
            item = await self._queue.get()
            if item is _TURN_END:
                return
            if item is _CLOSED:
                self._queue.put_nowait(_CLOSED)
                raise ConnectionError("Live Interactions session closed")
            if isinstance(item, BaseException):
                self._queue.put_nowait(item)
                raise item
            yield item

        # -------------------------------------------------------------------------
        # Connection management.
        # -------------------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        headers = {"x-goog-api-key": self._api_key}
        if self._extra_headers:
            headers.update(self._extra_headers)
        return headers

    async def _open(
        self,
        first_frame: dict[str, Any],
        expect: str,
        *,
        url: Optional[str] = None,
        headers: Optional[Mapping[str, str]] = None,
    ) -> tuple[Any, list[wire.WireEvent]]:
        """Opens a WebSocket, sends `first_frame`, waits for the `expect` event.

        Returns:
            The WebSocket and the events read up to and including `expect`.
        """
        target_url = url or self._url
        connect_headers = dict(headers) if headers is not None else self._headers()
        try:
            ws = await self._connect_fn(target_url, connect_headers)
        except Exception as e:
            raise InteractionsLiveError(f"Failed to open {self._url}: {e}") from e
        read: list[wire.WireEvent] = []
        try:
            await ws.send(json.dumps(first_frame))
            deadline = time.monotonic() + _HANDSHAKE_TIMEOUT_SECONDS
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise InteractionsLiveError(
                        f"No {first_frame['event_type']} reply within"
                        f" {_HANDSHAKE_TIMEOUT_SECONDS:.0f}s"
                    )
                raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
                events = wire.parse_frame(json.loads(raw))
                read.extend(events)
                for event in events:
                    if event.kind in ("error", "cancelled") or (
                        event.kind == "completed" and event.status_code
                    ):
                        raise InteractionsLiveError(
                            f"{first_frame['event_type']} failed:"
                            f" {event.status_code or event.kind}"
                            f" {event.text or ''}".rstrip()
                        )
                if any(e.kind == expect for e in events):
                    return ws, read
        except websockets.ConnectionClosed as e:
            await _close_quietly(ws)
            raise InteractionsLiveError(
                f"{first_frame['event_type']} rejected: WebSocket closed with"
                f" {_describe_close(e)}. A NOT_FOUND close usually means the"
                " API key's project does not have access to the Live"
                " Interactions API."
            ) from e
        except BaseException:
            await _close_quietly(ws)
            raise

    def _install(self, ws: Any) -> None:
        self._ws = ws
        self._stream_started_at = time.monotonic()
        headers = getattr(getattr(ws, "response", None), "headers", None)
        if headers is not None:
            items = (
                headers.raw_items()
                if hasattr(headers, "raw_items")
                else headers.items()
            )
            self.last_response_headers = {str(k).lower(): str(v) for k, v in items}
        else:
            self.last_response_headers = None
        self._ws_ready.set()

    async def _reconnect(self, reason: str) -> None:
        """Reattaches to the interaction on a new WebSocket."""
        assert self.interaction_id is not None
        disconnected_at = time.monotonic()
        async with self._lock:
            if self._closing:
                return
            self._reconnecting = True
            self._ws_ready.clear()
            old = self._ws
            try:
                await _close_quietly(old)
                last_error: Optional[BaseException] = None
                for attempt in range(1, _MAX_RECONNECT_ATTEMPTS + 1):
                    try:
                        # Alternate omitting and supplying next_output_seq_num;
                        # replayed events are deduplicated by seq_num either way.
                        url = None
                        headers = None
                        if self._prepare_connection is not None:
                            try:
                                url, headers, _ = await self._prepare_connection(
                                    self._url, None, self.interaction_id
                                )
                            except InteractionsLiveError:
                                raise
                            except Exception as e:
                                raise InteractionsLiveError(str(e)) from e
                        next_seq = None if attempt % 2 else self._last_seq + 1
                        frame = wire.build_connect(self.interaction_id, next_seq)
                        ws, events = await self._open(
                            frame, expect="connected", url=url, headers=headers
                        )
                        break
                    except InteractionsLiveError as e:
                        last_error = e
                        logger.warning(
                            "Live Interactions reconnect attempt {}/{} failed: {}",
                            attempt,
                            _MAX_RECONNECT_ATTEMPTS,
                            e,
                        )
                        await asyncio.sleep(min(1.0 * attempt, 3.0))
                else:
                    raise InteractionsLiveError(
                        f"Could not reattach to {self.interaction_id}: {last_error}"
                    )
                self._install(ws)
                self.reconnect_count += 1
                logger.info(
                    "Live Interactions session {} reattached ({}, #{})",
                    self.interaction_id,
                    reason,
                    self.reconnect_count,
                )
                self._dispatch_all(events)
                # The server does not replay input: re-send function results
                # that were dropped, or sent just before the close (they may
                # not have arrived) unless the model has started something new.
                cutoff = disconnected_at - _RESEND_WINDOW_SECONDS
                resend = list(self._unsent_results)
                resend += [
                    frame
                    for sent_at, activity, frame in self._recent_results
                    if sent_at >= cutoff
                    and activity == self._model_activity
                    and not any(frame is f for f in resend)
                ]
                for frame in resend:
                    await ws.send(json.dumps(frame))
                sent_at = time.monotonic()
                for frame in self._unsent_results:
                    self._recent_results.append((sent_at, self._model_activity, frame))
                self._unsent_results.clear()
            finally:
                self._reconnecting = False

    async def _send_audio(self, data: bytes, mime_type: str) -> None:
        """Starts the input audio stream once, then sends an audio chunk."""
        if self._closing:
            return
        if self._fatal_error is not None:
            raise self._fatal_error
        await self._ws_ready.wait()
        async with self._lock:
            if self._closing:
                return
            if self._fatal_error is not None:
                raise self._fatal_error
            if not self._audio_stream_started and mime_type:
                try:
                    await self._ws.send(json.dumps(wire.build_audio_start(mime_type)))
                except websockets.ConnectionClosed:
                    logger.debug("Dropped input.audio.start on a closed WebSocket")
                    return
                self._audio_stream_started = True
            try:
                await self._ws.send(json.dumps(wire.build_audio_append(data)))
            except websockets.ConnectionClosed:
                logger.debug("Dropped input.audio.append on a closed WebSocket")
        if not self._reconnecting:
            self._prune_recent_results()

    async def _send(self, frame: dict[str, Any]) -> None:
        if self._closing:
            return
        if self._fatal_error is not None:
            raise self._fatal_error
        await self._ws_ready.wait()
        async with self._lock:
            if self._closing:
                return
            if self._fatal_error is not None:
                raise self._fatal_error
            is_result = frame.get("event_type") == "function_result"
            try:
                await self._ws.send(json.dumps(frame))
            except websockets.ConnectionClosed:
                # The reader reattaches. Function results are re-sent then;
                # audio is dropped.
                if is_result:
                    self._unsent_results.append(frame)
                logger.debug(
                    "Dropped {} on a closed WebSocket", frame.get("event_type")
                )
            else:
                # Recorded only after the send, under the lock, so a reattach
                # never re-sends a result that is still waiting to be sent.
                if is_result:
                    self._recent_results.append(
                        (time.monotonic(), self._model_activity, frame)
                    )
        if not self._reconnecting:
            self._prune_recent_results()

    def _prune_recent_results(self) -> None:
        cutoff = time.monotonic() - _RESEND_WINDOW_SECONDS
        while self._recent_results and self._recent_results[0][0] < cutoff:
            self._recent_results.popleft()

    async def _read_loop(self) -> None:
        try:
            while not self._closing:
                await self._ws_ready.wait()
                ws = self._ws
                try:
                    raw = await ws.recv()
                except websockets.ConnectionClosed as e:
                    if self._closing:
                        return
                    if ws is not self._ws:
                        continue  # Already replaced.
                    logger.warning(
                        "Live Interactions WebSocket closed unexpectedly ({});"
                        " reattaching",
                        _describe_close(e),
                    )
                    await self._reconnect(_describe_close(e))
                    continue
                try:
                    frame = json.loads(raw)
                except (TypeError, ValueError):
                    logger.warning("Ignoring non-JSON Live Interactions frame")
                    continue
                self._dispatch_all(wire.parse_frame(frame))
                if self._reconnect_requested:
                    self._reconnect_requested = False
                    logger.info(
                        "Live Interactions server requested reconnection; reattaching"
                    )
                    await self._reconnect("interaction.requires_reconnection")
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error("Live Interactions reader failed: {}", e)
            err = (
                e
                if isinstance(e, InteractionsLiveError)
                else InteractionsLiveError(str(e))
            )
            self._fatal_error = err
            self._queue.put_nowait(err)
        finally:
            # Nothing reattaches anymore: wake any sender parked on `_ws_ready`
            # so it observes `_fatal_error` or `_closing` instead of deadlocking.
            self._ws_ready.set()

        # -------------------------------------------------------------------------
        # Server event -> LiveServerMessage translation.
        # -------------------------------------------------------------------------

    def _to_output_rate(
        self, index: Any, data: bytes, sample_rate: Optional[int]
    ) -> bytes:
        """Resamples step `index`'s audio to OUTPUT_SAMPLE_RATE when needed."""
        if not sample_rate or sample_rate == OUTPUT_SAMPLE_RATE:
            return data
        if self._logged_resample_rate != sample_rate:
            self._logged_resample_rate = sample_rate
            logger.info(
                "Resampling Live Interactions output audio {} Hz -> {} Hz",
                sample_rate,
                OUTPUT_SAMPLE_RATE,
            )
        resampler = self._resamplers.get(index)
        if resampler is None:
            resampler = LinearResampler(sample_rate, OUTPUT_SAMPLE_RATE)
            self._resamplers[index] = resampler
        return resampler.process(data)

    def _dispatch_all(self, events: list[wire.WireEvent]) -> None:
        """Dispatches one frame's events, dropping ones replayed after reattach.

        Events parsed from one server event (e.g. audio plus its transcript)
        share a `seq_num`.
        """
        accepted_seq = None
        for event in events:
            if event.seq_num is not None and event.seq_num != accepted_seq:
                if event.seq_num <= self._last_seq:
                    continue
                self._last_seq = event.seq_num
                accepted_seq = event.seq_num
            self._dispatch(event)

    def _resolve_output_stream_id(self, stream_id: Optional[str]) -> str:
        if stream_id:
            return stream_id
        if (
            self._last_output_stream_id
            and self._last_output_stream_id in self._active_output_streams
        ):
            return self._last_output_stream_id
        if len(self._active_output_streams) == 1:
            return next(iter(self._active_output_streams))
        return "default"

    def _consume_echoed_model_transcript(self, text: Optional[str]) -> bool:
        normalized = (text or "").strip()
        if not normalized:
            return False
        try:
            self._recent_model_transcripts.remove(normalized)
            return True
        except ValueError:
            return False

    def _emit_turn_end_if_barge_in(self) -> None:
        put = self._queue.put_nowait
        if (
            self._speech_started_at is not None
            and time.monotonic() - self._speech_started_at
            <= self._interrupt_window_seconds
        ):
            self._speech_started_at = None
            put(
                messages.LiveServerMessage(
                    server_content=messages.ServerContent(interrupted=True)
                )
            )
        put(_TURN_END)

    def _dispatch(self, event: wire.WireEvent) -> None:
        kind = event.kind
        put = self._queue.put_nowait
        if kind == "step_start":
            if event.role == "user" or event.step_type in (
                "user_input",
                "transcription",
            ):
                self._user_steps.add(event.index)
            else:
                self._model_activity += 1
                self._speech_started_at = None
            return
        if kind in ("audio", "output_transcript") and event.index in self._user_steps:
            return  # Echoed caller audio/transcript; not model output.
        if kind == "output_transcript" and self._consume_echoed_model_transcript(
            event.text
        ):
            return  # Finalized step echo of an already-streamed model transcript.
        if kind in ("audio", "output_transcript") and (
            event.index not in self._output_steps
        ):
            self._model_activity += 1  # Output on a step without a step.start.
            self._speech_started_at = None
        if kind == "audio":
            self._output_steps.add(event.index)
            self._turn_has_unflushed_output = True
            data = self._to_output_rate(
                event.index, event.data or b"", event.sample_rate
            )
            if data:
                put(messages.LiveServerMessage(data=data))
        elif kind == "output_transcript":
            self._output_steps.add(event.index)
            self._turn_has_unflushed_output = True
            put(
                messages.LiveServerMessage(
                    server_content=messages.ServerContent(
                        output_transcription=messages.Transcription(text=event.text)
                    )
                )
            )
        elif kind == "output_audio_start":
            self._is_continuous_audio = True
            stream_key = event.stream_id or "default"
            self._active_output_streams[stream_key] = event.sample_rate
            self._last_output_stream_id = stream_key
            self._model_activity += 1
            self._speech_started_at = None
        elif kind == "output_audio_append":
            self._is_continuous_audio = True
            stream_key = self._resolve_output_stream_id(event.stream_id)
            if stream_key not in self._active_output_streams:
                self._active_output_streams[stream_key] = event.sample_rate
                self._model_activity += 1
                self._speech_started_at = None
            self._last_output_stream_id = stream_key
            self._output_streams_with_audio.add(stream_key)
            self._turn_has_unflushed_output = True
            sample_rate = (
                event.sample_rate
                if event.sample_rate is not None
                else self._active_output_streams.get(stream_key)
            )
            data = self._to_output_rate(
                ("stream", stream_key), event.data or b"", sample_rate
            )
            if data:
                put(messages.LiveServerMessage(data=data))
        elif kind == "output_audio_end":
            stream_key = self._resolve_output_stream_id(event.stream_id)
            self._active_output_streams.pop(stream_key, None)
            self._resamplers.pop(("stream", stream_key), None)
            if self._last_output_stream_id == stream_key:
                self._last_output_stream_id = None
            if stream_key in self._output_streams_with_audio:
                self._output_streams_with_audio.discard(stream_key)
                self._turn_has_unflushed_output = False
                self._emit_turn_end_if_barge_in()
        elif kind == "transcript_start":
            if event.transcript_id and event.source:
                self._transcript_sources[event.transcript_id] = event.source
                if event.source == "model":
                    self._model_transcript_buffers[event.transcript_id] = []
        elif kind == "transcript_delta":
            tid = event.transcript_id or ""
            source = self._transcript_sources.get(tid)
            if source == "user":
                put(
                    messages.LiveServerMessage(
                        server_content=messages.ServerContent(
                            input_transcription=messages.Transcription(text=event.text)
                        )
                    )
                )
            elif source == "model":
                self._model_transcript_buffers.setdefault(tid, []).append(
                    event.text or ""
                )
                self._turn_has_unflushed_output = True
                put(
                    messages.LiveServerMessage(
                        server_content=messages.ServerContent(
                            output_transcription=messages.Transcription(text=event.text)
                        )
                    )
                )
        elif kind == "transcript_stop":
            tid = event.transcript_id or ""
            source = self._transcript_sources.pop(tid, None)
            chunks = self._model_transcript_buffers.pop(tid, None)
            if source == "model" and chunks:
                joined = "".join(chunks).strip()
                if joined:
                    self._recent_model_transcripts.append(joined)
        elif kind == "status_update":
            if event.status == "idle" and self._turn_has_unflushed_output:
                self._turn_has_unflushed_output = False
                self._output_streams_with_audio.clear()
                self._emit_turn_end_if_barge_in()
        elif kind == "reconnection_required":
            self._reconnect_requested = True
        elif kind == "input_transcript":
            put(
                messages.LiveServerMessage(
                    server_content=messages.ServerContent(
                        input_transcription=messages.Transcription(text=event.text)
                    )
                )
            )
        elif kind == "speech_started":
            self._speech_started_at = time.monotonic()
            put(
                messages.LiveServerMessage(
                    voice_activity=messages.VoiceActivity(
                        voice_activity_type="SPEECH_STARTED"
                    )
                )
            )
        elif kind == "function_invocation":
            self._model_activity += 1
            put(
                messages.LiveServerMessage(
                    tool_call=messages.ToolCall(
                        function_calls=[
                            messages.FunctionCall(
                                id=event.call_id or "",
                                name=event.name or "",
                                args=event.arguments or {},
                            )
                        ]
                    )
                )
            )
        elif kind == "usage":
            if event.usage:
                put(_usage_message(event.usage))
                self._emitted_usage = True
        elif kind == "playback_interruption":
            step_idx = event.index
            if step_idx is None:
                if len(self._output_steps) == 1:
                    step_idx = next(iter(self._output_steps))
                elif 0 in self._output_steps:
                    step_idx = 0
            if step_idx is not None:
                self._output_steps.discard(step_idx)
                self._resamplers.pop(step_idx, None)
            if event.stream_id:
                self._output_streams_with_audio.discard(event.stream_id)
                self._resamplers.pop(("stream", event.stream_id), None)
            else:
                for sid in list(self._output_streams_with_audio):
                    self._resamplers.pop(("stream", sid), None)
                self._output_streams_with_audio.clear()
            self._turn_has_unflushed_output = False
            self._speech_started_at = None
            put(
                messages.LiveServerMessage(
                    server_content=messages.ServerContent(interrupted=True)
                )
            )
            put(_TURN_END)
        elif kind == "step_stop":
            self._user_steps.discard(event.index)
            if event.usage:
                put(_usage_message(event.usage))
                self._emitted_usage = True
            if event.index in self._output_steps:
                self._output_steps.discard(event.index)
                self._resamplers.pop(event.index, None)
                self._turn_has_unflushed_output = False
                self._emit_turn_end_if_barge_in()
        elif kind == "cancelled":
            put(InteractionsLiveError("Interaction cancelled"))
        elif kind == "completed":
            if event.usage and not self._emitted_usage:
                put(_usage_message(event.usage))
                self._emitted_usage = True
            if event.status_code:
                put(
                    InteractionsLiveError(
                        f"Interaction completed with {event.status_code}: {event.text}"
                    )
                )
            else:
                put(_CLOSED)
        elif kind == "error":
            put(
                InteractionsLiveError(
                    f"Live Interactions error {event.status_code}: {event.text}"
                )
            )


def _thinking_level_from_config(config: Any) -> Optional[str]:
    thinking = wire.get_field(config, "thinking_config", "thinkingConfig")
    level = (
        wire.get_field(thinking, "thinking_level", "thinkingLevel")
        if thinking
        else None
    )
    if level is None:
        return None
    return str(getattr(level, "value", level)).lower()


def _speech_from_config(config: Any) -> tuple[Optional[str], Optional[str]]:
    speech = wire.get_field(config, "speech_config", "speechConfig")
    if not speech:
        return None, None
    voice_config = wire.get_field(speech, "voice_config", "voiceConfig")
    prebuilt = (
        wire.get_field(voice_config, "prebuilt_voice_config", "prebuiltVoiceConfig")
        if voice_config
        else None
    )
    voice = wire.get_field(prebuilt, "voice_name", "voiceName") if prebuilt else None
    language = wire.get_field(speech, "language_code", "languageCode")
    return voice, language


def _vad_from_config(config: Any) -> tuple[Optional[str], Optional[str]]:
    realtime = wire.get_field(config, "realtime_input_config", "realtimeInputConfig")
    if not realtime:
        return None, None
    aad = wire.get_field(
        realtime, "automatic_activity_detection", "automaticActivityDetection"
    )
    if not aad:
        return None, None
    if wire.get_field(aad, "disabled"):
        return "manual", None
    sensitivity = wire.get_field(
        aad, "start_of_speech_sensitivity", "startOfSpeechSensitivity"
    )
    return None, wire.normalize_start_of_speech_sensitivity(sensitivity)


def _transcription_from_config(
    config: Any,
) -> tuple[bool, Optional[list[str]]]:
    transcription = wire.get_field(
        config, "input_audio_transcription", "inputAudioTranscription"
    )
    if transcription is None:
        return False, None
    codes = wire.get_field(transcription, "language_codes", "languageCodes")
    if codes is None:
        return True, None
    return True, [str(code) for code in codes]


def _describe_close(error: Any) -> str:
    frame = getattr(error, "rcvd", None)
    if frame is not None:
        return f"code {frame.code} '{frame.reason}'"
    return str(error)


async def _close_quietly(ws: Any) -> None:
    if ws is None:
        return
    try:
        await asyncio.wait_for(ws.close(), timeout=2.0)
    except Exception:
        pass
