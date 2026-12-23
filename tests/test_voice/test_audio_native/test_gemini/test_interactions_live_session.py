"""Tests for InteractionsLiveSession against an in-memory fake server."""

import array
import asyncio
import base64
import functools
import json

import pytest
import websockets

from tau2.voice.audio_native.gemini.interactions_live import session, wire

MODEL = "models/gemini-live-duplex-1"
URL = "wss://generativelanguage.googleapis.com/v1beta/interactions/live"
CONFIG = {
    "system_instruction": "Be helpful.",
    "thinking_config": {"thinking_level": "HIGH"},
    "speech_config": {
        "voice_config": {"prebuilt_voice_config": {"voice_name": "Zephyr"}},
        "language_code": "en-US",
    },
    "input_audio_transcription": {"language_codes": ["en-US"]},
    "realtime_input_config": {
        "automatic_activity_detection": {
            "start_of_speech_sensitivity": "START_SENSITIVITY_HIGH",
        }
    },
}


def _async_test(fn):
    """Runs an async test function in a fresh event loop."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return asyncio.run(fn(*args, **kwargs))

    return wrapper


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


class FakeWebSocket:
    """In-memory WebSocket: the test plays the server. `None` closes the stream."""

    def __init__(self):
        self.sent = []
        self._inbox = asyncio.Queue()
        self.closed = False

    async def send(self, data):
        if self.closed:
            raise websockets.ConnectionClosed(None, None)
        self.sent.append(json.loads(data))

    async def recv(self):
        item = await self._inbox.get()
        if item is None:
            self.closed = True
            raise websockets.ConnectionClosed(None, None)
        return json.dumps(item)

    async def close(self):
        if not self.closed:
            self.closed = True
            self._inbox.put_nowait(None)

    def push(self, *frames):
        for frame in frames:
            self._inbox.put_nowait(frame)

    def drop(self):
        """Simulates the server closing the connection."""
        self._inbox.put_nowait(None)


class FakeServer:
    """Hands out FakeWebSockets and answers handshake frames.

    `reject_create(frame)` may return an error payload to reject a create frame.
    """

    def __init__(self, reject_create=None):
        self.sockets, self.headers, self.urls, self.creates = [], [], [], []
        self._reject_create = reject_create

    async def connect(self, url, headers):
        ws = FakeWebSocket()
        self.sockets.append(ws)
        self.headers.append(headers)
        self.urls.append(url)
        send = ws.send

        async def answer(data):
            await send(data)
            frame = json.loads(data)
            if frame["event_type"] == "interaction.create":
                self.creates.append(frame)
                error = self._reject_create and self._reject_create(frame)
                if error:
                    ws.push({"event_type": "error", "error": error})
                else:
                    ws.push(
                        {"event_type": "interaction.created", "interaction_id": "int_1"}
                    )
            elif frame["event_type"] == "interaction.connect":
                ws.push({"event_type": "interaction.connected"})

        ws.send = answer
        return ws


def _session(server, **kwargs):
    kwargs.setdefault("api_key", "key")
    kwargs.setdefault("config", CONFIG)
    return session.InteractionsLiveSession(
        model=MODEL, connect_fn=server.connect, **kwargs
    )


async def _collect_turn(sess):
    async def collect():
        return [m async for m in sess.receive()]

    return await asyncio.wait_for(collect(), timeout=5)


async def _wait_for_reconnect(sess, server, count=1):
    for _ in range(100):
        if sess.reconnect_count == count and len(server.sockets) == count + 1:
            break
        await asyncio.sleep(0.02)
    assert sess.reconnect_count == count


def _step_turn(index, audio, *between):
    """Frames for a step-based model turn carrying one audio chunk."""
    return [
        {"event_type": "step.start", "index": index, "step": {"type": "model_output"}},
        {
            "event_type": "step.delta",
            "index": index,
            "delta": {"type": "audio", "data": _b64(audio)},
        },
        *between,
        {"event_type": "step.stop", "index": index},
    ]


def _stream_turn(stream_id, audio, *between):
    """Frames for an output-audio-stream model turn carrying one audio chunk."""
    return [
        {
            "event_type": "output.audio.start",
            "stream_id": stream_id,
            "mime_type": "audio/pcm;rate=24000",
        },
        {
            "event_type": "output.audio.append",
            "stream_id": stream_id,
            "data": _b64(audio),
        },
        *between,
        {"event_type": "output.audio.end", "stream_id": stream_id},
    ]


def test_resampler_16k_to_24k_keeps_a_ramp_monotonic():
    resampler = session.LinearResampler(16000, 24000)
    ramp = array.array("h", range(0, 16000, 10)).tobytes()  # 1600 samples
    out = b"".join(resampler.process(ramp[i : i + 320]) for i in range(0, 3200, 320))
    samples = array.array("h")
    samples.frombytes(out)
    assert len(samples) == pytest.approx(2400, abs=3)
    assert list(samples) == sorted(samples)
    assert max(samples) <= 15990


@_async_test
async def test_create_frame_and_handshake():
    server = FakeServer()
    async with _session(server, store=False, extra_headers={"X-Custom": "v"}) as sess:
        assert sess.interaction_id == "int_1"
    assert server.urls == [URL]
    assert server.headers == [{"x-goog-api-key": "key", "X-Custom": "v"}]
    create = server.creates[0]
    assert create["model"] == MODEL
    assert create["store"] is False
    assert create["system_instruction"] == "Be helpful."
    assert create["generation_config"] == {
        "thinking_level": "high",
        "audio_config": {
            "vad_mode": "auto",
            "input_streams": [{"id": "mic", "mime_type": "audio/pcm;rate=8000"}],
            "start_of_speech_sensitivity": "high",
        },
        "speech_config": {"speakers": [{"voice": "Zephyr", "language": "en-US"}]},
        "transcription_config": {"language_codes": ["en-US"]},
    }
    # No audio was sent, so close sends only interaction.complete.
    assert server.sockets[0].sent[1:] == [wire.build_complete()]


@pytest.mark.parametrize(
    "rejected_field, message",
    [
        (
            "start_of_speech_sensitivity",
            "Unknown parameter 'start_of_speech_sensitivity'",
        ),
        ("store", "Continuous audio models do not support store=true yet."),
    ],
)
@_async_test
async def test_rejected_create_field_is_retried_without_it(rejected_field, message):
    def reject(frame):
        audio_config = frame["generation_config"]["audio_config"]
        rejected = (
            "start_of_speech_sensitivity" in audio_config
            if rejected_field == "start_of_speech_sensitivity"
            else frame.get("store") is not False
        )
        return {"code": "invalid_argument", "message": message} if rejected else None

    server = FakeServer(reject_create=reject)
    async with _session(server) as sess:
        assert sess.interaction_id == "int_1"
    first, retry = server.creates
    assert reject(first) and not reject(retry)
    assert retry["generation_config"]["audio_config"]["vad_mode"] == "auto"


@pytest.mark.parametrize(
    "first_frame, match",
    [
        (
            {"event_type": "error", "error": {"code": "X", "message": "no tools"}},
            "no tools",
        ),
        (None, "access"),  # The server closes the socket during the handshake.
    ],
)
@_async_test
async def test_failed_handshake_raises(first_frame, match):
    async def connect(url, headers):
        ws = FakeWebSocket()
        ws.push(first_frame)
        return ws

    sess = session.InteractionsLiveSession(
        model=None, config={}, api_key="key", connect_fn=connect
    )
    with pytest.raises(session.InteractionsLiveError, match=match):
        await sess.__aenter__()


@_async_test
async def test_audio_transcript_and_tool_call_round_trip():
    server = FakeServer()
    async with _session(server) as sess:
        ws = server.sockets[0]
        await sess.send_realtime_input(audio={"data": b"\x00\x01"})
        await sess.send_realtime_input(audio={"data": b"\x02\x03"})
        assert ws.sent[1:] == [
            wire.build_audio_start("audio/pcm;rate=8000"),
            wire.build_audio_append(b"\x00\x01"),
            wire.build_audio_append(b"\x02\x03"),
        ]

        ws.push(
            {"event_type": "step.start", "index": 1, "step": {"type": "model_output"}},
            {
                "event_type": "step.delta",
                "index": 1,
                "delta": {
                    "type": "audio",
                    "data": _b64(b"\x09\x00"),
                    "transcript": "Hi",
                },
            },
            {
                "event_type": "function_invocation",
                "call_id": "c1",
                "name": "get_reservation",
                "arguments": {"r": "ABC"},
            },
            {"event_type": "step.stop", "index": 1},
        )
        turn = await _collect_turn(sess)
        assert turn[0].data == b"\x09\x00"
        assert turn[1].server_content.output_transcription.text == "Hi"
        call = turn[2].tool_call.function_calls[0]
        assert (call.id, call.name, call.args) == (
            "c1",
            "get_reservation",
            {"r": "ABC"},
        )

        await sess.send_tool_response(
            function_responses=[
                {"id": "c1", "name": "get_reservation", "response": {"output": "x"}}
            ]
        )
        assert ws.sent[-1] == wire.build_function_result(
            "c1", "get_reservation", {"output": "x"}
        )
    # Closing ends the open input audio stream, then the interaction.
    assert ws.sent[-2:] == [wire.build_audio_stop(), wire.build_complete()]


@_async_test
async def test_stream_events_turn_resamples_and_dedupes_text_echo():
    server = FakeServer()
    async with _session(server) as sess:
        ws = server.sockets[0]

        def transcript(tid, text):
            return {
                "event_type": "output.transcript.delta",
                "transcript_id": tid,
                "text": text,
                "transcription_type": "final",
            }

        pcm_16k = array.array("h", range(0, 1600, 10)).tobytes()  # 160 samples
        ws.push(
            {
                "event_type": "output.transcript.start",
                "transcript_id": "u",
                "source": "user",
            },
            transcript("u", "check UA120"),
            {
                "event_type": "output.audio.start",
                "stream_id": "out_0",
                "mime_type": "audio/pcm;rate=16000",
            },
            {
                "event_type": "output.transcript.start",
                "transcript_id": "m",
                "source": "model",
            },
            transcript("m", "Let me check UA120."),
            {"event_type": "output.transcript.stop", "transcript_id": "m"},
            # An omitted stream_id resolves to the single active stream.
            {"event_type": "output.audio.append", "data": _b64(pcm_16k)},
            {
                "event_type": "function_call",
                "call_id": "call_1",
                "name": "get_reservation",
                "arguments": {"r": "UA120"},
            },
            {"event_type": "output.audio.end", "stream_id": "out_0"},
            # A trailing idle status and the finalized text step echo must not
            # duplicate the transcript or end an extra turn.
            {"event_type": "interaction.status_update", "status": "idle"},
            {"event_type": "step.start", "index": 9, "step": {"type": "model_output"}},
            {
                "event_type": "step.delta",
                "index": 9,
                "delta": {"type": "text", "text": "Let me check UA120."},
            },
            {"event_type": "step.stop", "index": 9},
        )
        turn = await _collect_turn(sess)
        content = [m.server_content for m in turn if m.server_content]
        assert [
            c.input_transcription.text for c in content if c.input_transcription
        ] == ["check UA120"]
        assert [
            c.output_transcription.text for c in content if c.output_transcription
        ] == ["Let me check UA120."]
        audio = [m.data for m in turn if m.data]
        # 160 samples at 16 kHz resample to ~240 samples (480 bytes) at 24 kHz.
        assert len(audio) == 1 and len(audio[0]) == pytest.approx(480, abs=6)
        calls = [m.tool_call.function_calls[0] for m in turn if m.tool_call]
        assert [(c.id, c.args) for c in calls] == [("call_1", {"r": "UA120"})]

        ws.push(*_stream_turn("out_1", b"\x04\x05"))
        assert [m.data for m in await _collect_turn(sess)] == [b"\x04\x05"]


@_async_test
async def test_unexpected_close_reattaches_resends_result_and_dedupes():
    server = FakeServer()
    async with _session(server) as sess:
        ws1 = server.sockets[0]
        audio_seq1 = {
            "event_type": "step.delta",
            "index": 1,
            "seq_num": 1,
            "delta": {"type": "audio", "data": _b64(b"a")},
        }
        ws1.push(audio_seq1)
        await asyncio.sleep(0.05)  # The audio arrives before the result.
        await sess.send_tool_response(
            function_responses=[{"id": "c1", "name": "f", "response": {"output": "x"}}]
        )
        await asyncio.sleep(0.05)
        ws1.drop()
        await _wait_for_reconnect(sess, server)

        ws2 = server.sockets[1]
        assert ws2.sent[0] == wire.build_connect("int_1", None)
        # The recent function result is re-sent after the reattach.
        assert ws2.sent[1]["event_type"] == "function_result"
        # The replayed seq 1 is dropped; seq 2 is new.
        ws2.push(
            audio_seq1,
            {
                **audio_seq1,
                "seq_num": 2,
                "delta": {"type": "audio", "data": _b64(b"b")},
            },
            {"event_type": "step.stop", "index": 1, "seq_num": 3},
        )
        assert [m.data for m in await _collect_turn(sess)] == [b"a", b"b"]


class GatedReconnectServer(FakeServer):
    """FakeServer whose reattach connects wait for `gate`, or fail if `fail`."""

    def __init__(self, fail=False):
        super().__init__()
        self.gate = asyncio.Event()
        self.reattach_started = asyncio.Event()
        self._fail = fail

    async def connect(self, url, headers):
        if self.sockets:  # Every connect after the first is a reattach.
            self.reattach_started.set()
            await self.gate.wait()
            if self._fail:
                raise OSError("reattach refused")
        return await super().connect(url, headers)


_RESULT = [{"id": "c1", "name": "f", "response": {"output": "x"}}]


@_async_test
async def test_result_sent_during_reattach_is_sent_once():
    server = GatedReconnectServer()
    async with _session(server) as sess:
        server.sockets[0].drop()
        await asyncio.wait_for(server.reattach_started.wait(), timeout=5)
        # Sent while the reattach holds the lock: it must not also be replayed.
        send = asyncio.create_task(sess.send_tool_response(function_responses=_RESULT))
        await asyncio.sleep(0.05)
        server.gate.set()
        await asyncio.wait_for(send, timeout=5)
        await _wait_for_reconnect(sess, server)

        results = [
            f for f in server.sockets[1].sent if f["event_type"] == "function_result"
        ]
        assert len(results) == 1


@_async_test
async def test_dropped_result_is_resent_on_back_to_back_reattach():
    server = FakeServer()
    async with _session(server) as sess:
        ws1 = server.sockets[0]
        ws1.closed = True  # Send fails on ws1 -> queued in _unsent_results.
        await sess.send_tool_response(function_responses=_RESULT)
        ws1.drop()
        await _wait_for_reconnect(sess, server, count=1)

        ws2 = server.sockets[1]
        assert [
            f["call_id"] for f in ws2.sent if f["event_type"] == "function_result"
        ] == ["c1"]

        # Second disconnect within _RESEND_WINDOW_SECONDS before model activity
        # must still re-send the previously dropped result.
        ws2.drop()
        await _wait_for_reconnect(sess, server, count=2)
        ws3 = server.sockets[2]
        assert [
            f["call_id"] for f in ws3.sent if f["event_type"] == "function_result"
        ] == ["c1"]


@_async_test
async def test_senders_raise_when_reattach_fails(monkeypatch):
    monkeypatch.setattr(session, "_MAX_RECONNECT_ATTEMPTS", 1)
    server = GatedReconnectServer(fail=True)
    async with _session(server) as sess:
        server.sockets[0].drop()
        await asyncio.wait_for(server.reattach_started.wait(), timeout=5)
        senders = [
            asyncio.create_task(sess.send_tool_response(function_responses=_RESULT)),
            asyncio.create_task(sess.send_realtime_input(audio={"data": b"\x00\x01"})),
        ]
        await asyncio.sleep(0.05)
        server.gate.set()
        for sender in senders:
            with pytest.raises(session.InteractionsLiveError, match="reattach"):
                await asyncio.wait_for(sender, timeout=5)
        # Subsequent receive and send calls also fail immediately.
        for _ in range(2):
            with pytest.raises(session.InteractionsLiveError, match="reattach"):
                await _collect_turn(sess)
        with pytest.raises(session.InteractionsLiveError, match="reattach"):
            await asyncio.wait_for(
                sess.send_realtime_input(audio={"data": b"\x02\x03"}), timeout=5
            )
        with pytest.raises(session.InteractionsLiveError, match="reattach"):
            await asyncio.wait_for(
                sess.send_tool_response(function_responses=_RESULT), timeout=5
            )


@_async_test
async def test_fatal_resend_error_wakes_senders_and_raises():
    server = FakeServer()
    original_connect = server.connect
    resend_entered = asyncio.Event()
    release_resend = asyncio.Event()

    async def connect(url, headers):
        ws = await original_connect(url, headers)
        if len(server.sockets) == 1:
            return ws
        original_send = ws.send

        async def send(data):
            if json.loads(data)["event_type"] == "function_result":
                resend_entered.set()
                await release_resend.wait()
                raise websockets.ConnectionClosed(None, None)
            await original_send(data)

        ws.send = send
        return ws

    sess = session.InteractionsLiveSession(
        model=MODEL, config=CONFIG, api_key="key", connect_fn=connect
    )
    async with sess:
        await sess.send_tool_response(function_responses=_RESULT)
        server.sockets[0].drop()
        await asyncio.wait_for(resend_entered.wait(), timeout=5)
        blocked_audio = asyncio.create_task(
            sess.send_realtime_input(audio={"data": b"\x02\x03"})
        )
        await asyncio.sleep(0.02)
        assert not blocked_audio.done()
        release_resend.set()
        with pytest.raises(session.InteractionsLiveError):
            await asyncio.wait_for(blocked_audio, timeout=5)
        with pytest.raises(session.InteractionsLiveError):
            await _collect_turn(sess)
        with pytest.raises(session.InteractionsLiveError):
            await asyncio.wait_for(
                sess.send_tool_response(function_responses=_RESULT), timeout=5
            )


@_async_test
async def test_senders_return_quietly_when_closed_during_reattach():
    server = GatedReconnectServer()
    async with _session(server) as sess:
        server.sockets[0].drop()
        await asyncio.wait_for(server.reattach_started.wait(), timeout=5)
        senders = [
            asyncio.create_task(sess.send_tool_response(function_responses=_RESULT)),
            asyncio.create_task(sess.send_realtime_input(audio={"data": b"\x00\x01"})),
        ]
        await asyncio.sleep(0.05)
        await sess.close()
        await asyncio.wait_for(asyncio.gather(*senders), timeout=5)


@pytest.mark.parametrize(
    "turn_frames",
    [
        lambda audio: _step_turn(
            1,
            audio,
            {
                "event_type": "step.delta",
                "index": 2,
                "delta": {
                    "type": "transcription",
                    "voice_activity": {"type": "speech_started"},
                },
            },
        ),
        lambda audio: _step_turn(
            1, audio, {"event_type": "playback_interruption", "source_step_index": 1}
        ),
        lambda audio: _stream_turn(
            "out_0", audio, {"event_type": "output.interrupted"}
        ),
        lambda audio: _stream_turn(
            "out_0", audio, {"event_type": "interaction.interrupted"}
        ),
    ],
    ids=[
        "speech_started",
        "playback_interruption",
        "output_interrupted",
        "interaction_interrupted",
    ],
)
@_async_test
async def test_barge_in_ends_turn_interrupted_without_spare_turn_end(turn_frames):
    server = FakeServer()
    async with _session(server) as sess:
        ws = server.sockets[0]
        ws.push(*turn_frames(b"\x01\x00"))
        turn1 = await _collect_turn(sess)
        assert turn1[0].data == b"\x01\x00"
        assert turn1[-1].server_content.interrupted

        # The trailing step.stop / output.audio.end must not end the next turn.
        ws.push(*_step_turn(5, b"\x02\x00"))
        assert [m.data for m in await _collect_turn(sess)] == [b"\x02\x00"]


@pytest.mark.parametrize(
    "frames, continuous",
    [
        (_stream_turn("out_0", b"\x01\x00"), True),
        (_stream_turn("out_0", b"\x01\x00")[1:], True),  # output.audio.append only.
        (_step_turn(1, b"\x01\x00"), False),
    ],
    ids=["output_audio_start", "output_audio_append", "step_based"],
)
@_async_test
async def test_is_continuous_audio_latches_on_output_audio(frames, continuous):
    server = FakeServer()
    async with _session(server) as sess:
        assert not sess.is_continuous_audio
        server.sockets[0].push(*frames)
        assert [m.data for m in await _collect_turn(sess)] == [b"\x01\x00"]
        assert sess.is_continuous_audio is continuous
        # The latch survives a reattach.
        server.sockets[0].drop()
        await _wait_for_reconnect(sess, server)
        assert sess.is_continuous_audio is continuous


@_async_test
async def test_continuous_audio_turns_close_on_idle_status():
    server = FakeServer()
    idle = {"event_type": "interaction.status_update", "status": "idle"}
    async with _session(server) as sess:
        ws = server.sockets[0]
        ws.push(*_stream_turn("out_0", b"\x01\x00")[:2], idle)
        assert [m.data for m in await _collect_turn(sess)] == [b"\x01\x00"]

        # The stream stays open for turn 2; the trailing audio.end after idle
        # must not queue a spare turn end.
        append = {"event_type": "output.audio.append", "data": _b64(b"\x02\x00")}
        ws.push(append, idle, {"event_type": "output.audio.end", "stream_id": "out_0"})
        assert [m.data for m in await _collect_turn(sess)] == [b"\x02\x00"]
        ws.push({"event_type": "interaction.completed", "status": {"code": 0}})
        with pytest.raises(ConnectionError):
            await _collect_turn(sess)


@_async_test
async def test_step_usage_emitted_and_completed_usage_not_double_counted():
    server = FakeServer()
    async with _session(server) as sess:
        ws = server.sockets[0]
        ws.push(
            *_step_turn(1, b"a")[:-1],
            {
                "event_type": "step.stop",
                "index": 1,
                "step_usage": {
                    "total_input_tokens": 200,
                    "total_output_tokens": 100,
                    "total_thought_tokens": 15,
                    "input_tokens_by_modality": [
                        {"modality": "text", "tokens": 80},
                        {"modality": "audio", "tokens": 120},
                    ],
                },
            },
            # Cumulative usage for the same leg must not be emitted again.
            {
                "event_type": "interaction.completed",
                "status": {"code": 0},
                "usage": {"total_input_tokens": 200, "total_output_tokens": 100},
            },
        )
        turn = await _collect_turn(sess)
        assert turn[0].data == b"a"
        usage = turn[1].usage_metadata
        assert (
            usage.prompt_token_count,
            usage.response_token_count,
            usage.thoughts_token_count,
        ) == (200, 100, 15)
        assert [(d.modality, d.token_count) for d in usage.prompt_tokens_details] == [
            ("TEXT", 80),
            ("AUDIO", 120),
        ]
        tail = []
        with pytest.raises(ConnectionError):
            async for msg in sess.receive():
                tail.append(msg)
        assert tail == []
