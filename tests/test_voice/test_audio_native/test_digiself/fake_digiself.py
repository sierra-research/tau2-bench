"""Test doubles for the digiself adapter: a fake DigiSelf server and event builders.

``FakeDigiSelf`` serves the Speech to Speech API on 127.0.0.1 from its own
thread (no network): it sends ``session.created`` on connect, answers
``session.update``, records every client message and every binary audio frame
with its arrival time, pushes whatever server events a test hands it, and can
speak a reply the way the real server does: the text first, then the audio in
real time, a little ahead of playback, with nothing sent in a pause.

``ScriptedAdapter`` runs the adapter's tick lifecycle on scripted events with
scripted arrival offsets, for exact, timing-independent tick tests.
"""

import asyncio
import base64
import json
import math
import struct
import threading
import time
from collections import deque
from typing import Callable, Optional

import websockets

from tau2.config import TELEPHONY_ULAW_SILENCE
from tau2.voice.audio_native.audio_converter import StreamingTelephonyConverter
from tau2.voice.audio_native.digiself import DiscreteTimeDigiSelfAdapter
from tau2.voice.audio_native.digiself.events import parse_digiself_event

TICK_MS = 200
TICK_BYTES = 1600  # 200 ms of 8 kHz u-law
SILENCE_TICK = TELEPHONY_ULAW_SILENCE * TICK_BYTES
FRAME_BYTES = 640  # 20 ms of 16 kHz PCM16
OUTPUT_RATE = 24000
SESSION_ID = "sess_fake"
API_KEY = "test-key"
VOICE = "00000000-0000-4000-8000-000000000001"


# -- Audio --------------------------------------------------------------------


def pcm(ms: int, amplitude: int = 1000, rate: int = OUTPUT_RATE) -> bytes:
    """``ms`` of a constant PCM16 level (speech as far as the adapter can tell)."""
    return int(amplitude).to_bytes(2, "little", signed=True) * (rate * ms // 1000)


def tone(ms: int, hz: int = 440, amplitude: int = 8000, rate: int = OUTPUT_RATE):
    """``ms`` of a PCM16 sine: any cut, gap or reordering changes the bytes."""
    return b"".join(
        struct.pack("<h", int(amplitude * math.sin(2 * math.pi * hz * i / rate)))
        for i in range(rate * ms // 1000)
    )


def telephony(agent_pcm: bytes) -> bytes:
    """Agent PCM16 24 kHz as the 8 kHz u-law the adapter plays."""
    return StreamingTelephonyConverter(output_sample_rate=OUTPUT_RATE).convert_output(
        agent_pcm
    )


def played_audio(ticks) -> bytes:
    """The agent audio played over ``ticks``, without the silence around it."""
    return b"".join(data for t in ticks for data, key in t.agent_audio_chunks if key)


# -- DigiSelf server events ---------------------------------------------------


def created(rid: str) -> dict:
    return {
        "type": "response.created",
        "response": {"id": rid, "status": "in_progress"},
    }


def text(rid: str, delta: str) -> dict:
    return {
        "type": "response.output_audio_transcript.delta",
        "response_id": rid,
        "item_id": f"item_{rid}",
        "delta": delta,
    }


def audio(rid: str, ms_or_pcm) -> dict:
    data = pcm(ms_or_pcm) if isinstance(ms_or_pcm, int) else ms_or_pcm
    return {
        "type": "response.output_audio.delta",
        "response_id": rid,
        "item_id": f"item_{rid}",
        "delta": base64.b64encode(data).decode("ascii"),
    }


def text_done(rid: str, transcript: str) -> dict:
    return {
        "type": "response.output_audio_transcript.done",
        "response_id": rid,
        "item_id": f"item_{rid}",
        "transcript": transcript,
    }


def audio_done(rid: str) -> dict:
    return {
        "type": "response.output_audio.done",
        "response_id": rid,
        "item_id": f"item_{rid}",
    }


def done(rid: str, status: str = "completed", said: Optional[str] = None) -> dict:
    """``said``: the transcript of the reply's message item, as the server sends it."""
    response: dict = {"id": rid, "status": status}
    if said is not None:
        item = {
            "id": f"item_{rid}",
            "type": "message",
            "role": "assistant",
            "status": "completed" if status == "completed" else "incomplete",
            "content": [{"type": "output_audio", "transcript": said}],
        }
        response["output"] = [item]
    return {"type": "response.done", "response": response}


def finished(rid: str, transcript: str, status: str = "completed") -> list[dict]:
    """The events that end a spoken reply, in the server's order."""
    return [text_done(rid, transcript), audio_done(rid), done(rid, status)]


def speech_started(audio_start_ms: int = 0) -> dict:
    return {
        "type": "input_audio_buffer.speech_started",
        "audio_start_ms": audio_start_ms,
        "item_id": "item_user",
    }


def speech_stopped(audio_end_ms: int = 0) -> dict:
    return {
        "type": "input_audio_buffer.speech_stopped",
        "audio_end_ms": audio_end_ms,
        "item_id": "item_user",
    }


def heard(transcript: str) -> dict:
    return {
        "type": "conversation.item.input_audio_transcription.completed",
        "item_id": "item_user",
        "transcript": transcript,
    }


def tool_call(rid: str, call_id: str, name: str, arguments: str) -> list[dict]:
    """A function call as the server reports it: item added, arguments done,
    item done."""
    item = {"id": f"item_{call_id}", "type": "function_call", "call_id": call_id}
    return [
        {
            "type": "response.output_item.added",
            "response_id": rid,
            "output_index": 0,
            "item": {**item, "name": name, "arguments": ""},
        },
        {
            "type": "response.function_call_arguments.done",
            "response_id": rid,
            "item_id": item["id"],
            "output_index": 0,
            "call_id": call_id,
            "name": name,
            "arguments": arguments,
        },
        {
            "type": "response.output_item.done",
            "response_id": rid,
            "output_index": 0,
            "item": {
                **item,
                "name": name,
                "arguments": arguments,
                "status": "completed",
            },
        },
    ]


def error(code: str, message: str) -> dict:
    return {
        "type": "error",
        "error": {"type": "invalid_request_error", "code": code, "message": message},
    }


# -- Scripted adapter (tick tests) ---------------------------------------------


class RecordingProvider:
    """Stands in for the provider where no socket is needed."""

    def __init__(self):
        self.sent: list[tuple] = []
        self.session_id = "sess_scripted"
        self.last_error = None

    async def send_tool_results(self, results, request_response=True):
        self.sent.append((list(results), request_response))


class ScriptedAdapter(DiscreteTimeDigiSelfAdapter):
    """The adapter fed one scripted batch of events per tick.

    A batch is a list of events or ``(offset_ms, event)`` pairs; an event
    without an offset arrived before its tick began (offset 0).
    """

    def __init__(self, batches=(), **kwargs):
        super().__init__(
            tick_duration_ms=TICK_MS, provider=RecordingProvider(), **kwargs
        )
        self.batches = deque(batches)

    def _arrivals(self, tick_start: float):
        batch = self.batches.popleft() if self.batches else []
        arrivals = []
        for entry in batch:
            offset_ms, event = entry if isinstance(entry, tuple) else (0, entry)
            arrivals.append((offset_ms * 8, parse_digiself_event(event)))
        return arrivals


def run_ticks(adapter, count: int, user_audio: bytes = SILENCE_TICK) -> list:
    """Run ``count`` ticks through the adapter's tick lifecycle."""

    async def go():
        return [
            await adapter._run_tick_on_grid(user_audio, n) for n in range(1, count + 1)
        ]

    return asyncio.run(go())


def texts(ticks) -> list[str]:
    return [t.proportional_transcript for t in ticks]


# -- Fake DigiSelf server (wire tests) -----------------------------------------


class FakeDigiSelf:
    """A minimal Speech to Speech server on the loopback interface."""

    def __init__(self, update_reply: str = "updated", ready_delay_s: float = 0.0):
        # update_reply: "updated", "error" or "silent".
        self.update_reply = update_reply
        self.ready_delay_s = ready_delay_s
        self.received: list[dict] = []
        self.frames: list[tuple[float, bytes]] = []  # (arrival time, audio frame)
        self.auth_headers: list[Optional[str]] = []
        self.paths: list[str] = []  # each connection's path and query
        self.close_codes: list[Optional[int]] = []
        self.ready_at: Optional[float] = None  # when session.updated was sent
        # Called in the server loop with each client message, e.g. to answer
        # tool results with the next reply.
        self.on_message: Optional[Callable[[dict], Optional[list]]] = None
        self._lock = threading.Lock()
        self._ws = None
        self._updates = 0
        self._speaking: list[asyncio.Task] = []
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self.loop.run_forever, daemon=True)

    def start(self) -> "FakeDigiSelf":
        self._thread.start()
        self._server = self._call(self._serve())
        port = self._server.sockets[0].getsockname()[1]
        self.url = f"ws://127.0.0.1:{port}/v1/realtime"
        return self

    def stop(self) -> None:
        self._call(self._stop_speaking())
        self._server.close()
        self._call(self._server.wait_closed())
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(timeout=5)

    def send(self, *events: dict) -> None:
        """Push server events to the connected client, in order."""
        self._call(self._send_all(events))

    def speak(
        self,
        rid: str,
        pieces: list[tuple[str, bytes]],
        *,
        pause_ms: int = 0,
        lead_ms: int = 100,
        chunk_ms: int = 20,
        end: Optional[str] = "completed",
    ) -> None:
        """Speak a reply, without waiting for it to finish.

        Each piece is ``(text, pcm)``: the text, and the audio in
        ``chunk_ms`` chunks in real time, ``lead_ms`` ahead of playback.
        ``pause_ms`` of nothing separates the pieces. ``end`` is the status of
        the closing ``response.done`` (None leaves the reply open).
        """
        self._call(self._start_speaking(rid, pieces, pause_ms, lead_ms, chunk_ms, end))

    def stop_speaking(self) -> None:
        """Stop every reply being spoken, as the server does on a barge-in."""
        self._call(self._stop_speaking())

    def close_client(self, code: int = 1011, reason: str = "worker crashed") -> None:
        self._call(self._ws.close(code, reason))

    def messages(self, kind: str) -> list[dict]:
        with self._lock:
            return [m for m in self.received if m.get("type") == kind]

    def audio_frames(self) -> list[tuple[float, bytes]]:
        with self._lock:
            return list(self.frames)

    def wait_for(self, condition: Callable[[], bool], timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while not condition():
            if time.monotonic() > deadline:
                raise AssertionError("fake DigiSelf: condition not met in time")
            time.sleep(0.01)

    def _call(self, coro, timeout: float = 10.0):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    async def _serve(self):
        return await websockets.serve(self._handler, "127.0.0.1", 0)

    async def _send_all(self, events) -> None:
        for event in events:
            await self._ws.send(json.dumps(event))

    async def _start_speaking(self, rid, pieces, pause_ms, lead_ms, chunk_ms, end):
        task = asyncio.create_task(
            self._speak(rid, pieces, pause_ms, lead_ms, chunk_ms, end)
        )
        self._speaking.append(task)

    async def _stop_speaking(self) -> None:
        tasks, self._speaking = self._speaking, []
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _speak(self, rid, pieces, pause_ms, lead_ms, chunk_ms, end) -> None:
        ws = self._ws
        await ws.send(json.dumps(created(rid)))
        chunk_bytes = OUTPUT_RATE * 2 * chunk_ms // 1000
        started = self.loop.time()
        position = 0.0  # seconds into the reply's playback, pauses included
        for index, (piece, piece_pcm) in enumerate(pieces):
            if index:
                position += pause_ms / 1000
            for sent in range(0, len(piece_pcm), chunk_bytes):
                # Audio for playback time p is sent at p - lead: the first
                # ``lead_ms`` at once, the rest in real time.
                delay = started + position - lead_ms / 1000 - self.loop.time()
                if delay > 0:
                    await asyncio.sleep(delay)
                if sent == 0 and piece:
                    await ws.send(json.dumps(text(rid, piece)))
                chunk = piece_pcm[sent : sent + chunk_bytes]
                await ws.send(json.dumps(audio(rid, chunk)))
                position += len(chunk) / (OUTPUT_RATE * 2)
        if end is not None:
            transcript = "".join(piece for piece, _ in pieces)
            await self._send_all(finished(rid, transcript, end))

    async def _handler(self, ws) -> None:
        self._ws = ws
        self._updates = 0
        self.auth_headers.append(ws.request.headers.get("Authorization"))
        self.paths.append(ws.request.path)
        await ws.send(
            json.dumps({"type": "session.created", "session": {"id": SESSION_ID}})
        )
        try:
            async for raw in ws:
                if isinstance(raw, (bytes, bytearray)):
                    with self._lock:
                        self.frames.append((time.monotonic(), bytes(raw)))
                    continue
                message = json.loads(raw)
                with self._lock:
                    self.received.append(message)
                if message.get("type") == "session.update":
                    await self._answer_update(ws, message["session"])
                elif self.on_message is not None:
                    for event in self.on_message(message) or []:
                        await ws.send(json.dumps(event))
        except websockets.ConnectionClosed:
            pass
        finally:
            with self._lock:
                self.close_codes.append(ws.close_code)

    async def _answer_update(self, ws, session: dict) -> None:
        self._updates += 1
        if self._updates > 1:
            await ws.send(
                json.dumps(error("session_already_configured", "update refused"))
            )
        elif self.update_reply == "error":
            await ws.send(json.dumps(error("voice_not_found", "unknown voice")))
        elif self.update_reply == "updated":
            if self.ready_delay_s:
                await asyncio.sleep(self.ready_delay_s)
            self.ready_at = time.monotonic()
            await ws.send(json.dumps({"type": "session.updated", "session": session}))
