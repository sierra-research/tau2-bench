"""Loopback WebSocket integration tests for DiscreteTimeAliceAdapter."""

from __future__ import annotations

import asyncio
import audioop
import base64
import json
import struct
import threading

import websockets

from tau2.config import TELEPHONY_ULAW_SILENCE
from tau2.voice.audio_native.alice import (
    AliceRealtimeProvider,
    DiscreteTimeAliceAdapter,
)


def _ulaw_voice(n_samples: int = 1600, amp: int = 2400) -> bytes:
    pcm = struct.pack(f"<{n_samples}h", *([amp, -amp] * (n_samples // 2)))
    return audioop.lin2ulaw(pcm, 2)


class _MockAliceServer:
    """Minimal loopback server speaking A.L.I.C.E.'s OpenAI Realtime GA protocol."""

    def __init__(self, expected_token: str = "test-secret") -> None:
        self.expected_token = expected_token
        self.received_auth: str | None = None
        self.received_session: dict | None = None
        self.received_tool_outputs: list[dict] = []
        self.received_truncates: list[dict] = []
        self.truncate_received = threading.Event()
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._stop_event: asyncio.Event | None = None
        self.port: int = 0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> str:
        self._thread.start()
        assert self._ready.wait(timeout=5.0)
        return f"ws://127.0.0.1:{self.port}/v1/realtime"

    def stop(self) -> None:
        if self._stop_event is not None:
            self._loop.call_soon_threadsafe(self._stop_event.set)
        self._thread.join(timeout=5.0)

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._serve())

    async def _serve(self) -> None:
        self._stop_event = asyncio.Event()
        async with websockets.serve(self._handler, "127.0.0.1", 0) as server:
            self.port = server.sockets[0].getsockname()[1]
            self._ready.set()
            await self._stop_event.wait()

    async def _handler(self, ws) -> None:
        req = getattr(ws, "request", None)
        if req is not None:
            self.received_auth = req.headers.get("Authorization")
        await ws.send(
            json.dumps({"type": "session.created", "session": {"id": "sess_test"}})
        )
        audio_appends = 0
        sent_tool = False
        sent_reply = False
        sent_barge_in = False

        try:
            async for raw in ws:
                msg = json.loads(raw)
                typ = msg.get("type")
                if typ == "session.update":
                    self.received_session = msg.get("session")
                    await ws.send(
                        json.dumps({"type": "session.updated", "session": {}})
                    )
                elif typ == "input_audio_buffer.append":
                    audio_appends += 1
                    if audio_appends == 1 and not sent_tool:
                        sent_tool = True
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "response.function_call_arguments.done",
                                    "response_id": "resp_1",
                                    "item_id": "item_fc_1",
                                    "call_id": "call_1",
                                    "name": "lookup_order",
                                    "arguments": json.dumps({"order_id": "W123"}),
                                }
                            )
                        )
                    elif audio_appends == 3 and sent_reply and not sent_barge_in:
                        sent_barge_in = True
                        # Simulate barge-in mid-playback after 1 tick of voiced audio
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "input_audio_buffer.speech_started",
                                    "audio_start_ms": 420,
                                    "item_id": "user_item_1",
                                }
                            )
                        )
                        await ws.send(
                            json.dumps(
                                {"type": "response.cancelled", "response_id": "resp_2"}
                            )
                        )
                elif typ == "conversation.item.create":
                    self.received_tool_outputs.append(msg["item"])
                    if not sent_reply:
                        sent_reply = True
                        # 4 ticks (6400 bytes = 800ms) of real voiced audio + transcript
                        voice = base64.b64encode(_ulaw_voice(6400)).decode("ascii")
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "response.output_audio.delta",
                                    "response_id": "resp_2",
                                    "item_id": "item_msg_1",
                                    "delta": voice,
                                }
                            )
                        )
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "response.output_audio_transcript.delta",
                                    "response_id": "resp_2",
                                    "item_id": "item_msg_1",
                                    "delta": "Your order is confirmed and shipped today.",
                                }
                            )
                        )
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "response.output_audio.done",
                                    "response_id": "resp_2",
                                    "item_id": "item_msg_1",
                                }
                            )
                        )
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "response.done",
                                    "response": {
                                        "id": "resp_2",
                                        "status": "completed",
                                        "output": [
                                            {"id": "item_msg_1", "type": "message"}
                                        ],
                                    },
                                }
                            )
                        )
                elif typ == "conversation.item.truncate":
                    self.received_truncates.append(msg)
                    self.truncate_received.set()
        except websockets.ConnectionClosed:
            return


def test_alice_adapter_loopback_tool_audio_and_bargein():
    server = _MockAliceServer(expected_token="alice-tok-123")
    url = server.start()
    try:
        provider = AliceRealtimeProvider(
            ws_url=url, api_key="alice-tok-123", model="alice"
        )
        adapter = DiscreteTimeAliceAdapter(
            tick_duration_ms=200, send_audio_instant=True, provider=provider
        )
        adapter.connect(system_prompt="Domain policy verbatim.", tools=[])
        assert server.received_auth == "Bearer alice-tok-123"
        assert server.received_session["instructions"] == "Domain policy verbatim."

        # Tick 0: receives tool call, no speech
        r0 = adapter.run_tick(TELEPHONY_ULAW_SILENCE * 1600, tick_number=0)
        assert len(r0.tool_calls) == 1
        assert r0.tool_calls[0].name == "lookup_order"
        assert r0.tool_calls[0].arguments == {"order_id": "W123"}
        assert r0.contains_speech is False

        # Queue tool result -> Tick 1 plays 200ms (25%) of the 800ms reply
        adapter.send_tool_result("call_1", '{"status":"shipped"}')
        r1 = adapter.run_tick(TELEPHONY_ULAW_SILENCE * 1600, tick_number=1)
        assert len(server.received_tool_outputs) == 1
        assert r1.contains_speech is True
        assert "shipped today" not in r1.proportional_transcript

        # Tick 2: barge-in fires at 420ms (20ms = 160 bytes into tick 2)
        r2 = adapter.run_tick(TELEPHONY_ULAW_SILENCE * 1600, tick_number=2)
        assert r2.was_truncated is True
        assert r2.agent_audio_bytes == 160  # exactly 20ms played before cut
        assert r2.truncated_audio_bytes == 4640  # 4800 remaining - 160 played
        assert "shipped today" not in (
            r1.proportional_transcript + r2.proportional_transcript
        )
        assert server.truncate_received.wait(timeout=2.0)
        assert len(server.received_truncates) == 1
        assert server.received_truncates[0]["item_id"] == "item_msg_1"
        assert server.received_truncates[0]["audio_end_ms"] == 220

        # Tick 3: zero ghost audio leaks after barge-in
        r3 = adapter.run_tick(TELEPHONY_ULAW_SILENCE * 1600, tick_number=3)
        assert r3.agent_audio_bytes == 0
        assert r3.contains_speech is False
        assert r3.proportional_transcript == ""

        adapter.disconnect()
    finally:
        server.stop()
