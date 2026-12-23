"""The digiself adapter against a fake DigiSelf server on 127.0.0.1 (no network).

These run the public sync API (connect, run_tick, send_tool_result,
disconnect) over a real WebSocket, so the handshake, the realtime pumps and the
background event loop are exercised as in a benchmark run. The fake server
speaks replies in real time, as the real one does. Exact placement of audio and
text is pinned in test_ticks.py; here the checks allow for the machine's timing.
"""

import asyncio
import threading
import time

import pytest

from tau2.data_model.message import ToolCall
from tau2.environment.tool import Tool
from tau2.voice.audio_native.adapter import create_adapter
from tau2.voice.audio_native.avartha_pipecat.caller_audio import CallerAudioUpsampler
from tau2.voice.audio_native.digiself import (
    DigiSelfProvider,
    DiscreteTimeDigiSelfAdapter,
)
from tau2.voice.audio_native.digiself.provider import (
    redact_url,
    url_with_model,
    validate_url,
)

from .fake_digiself import (
    API_KEY,
    FRAME_BYTES,
    SESSION_ID,
    SILENCE_TICK,
    TICK_BYTES,
    VOICE,
    FakeDigiSelf,
    audio,
    audio_done,
    created,
    done,
    error,
    finished,
    played_audio,
    speech_started,
    telephony,
    text,
    text_done,
    texts,
    tone,
    tool_call,
)

PROMPT = "You are a customer service agent.\n  exact whitespace\n"
SENTENCE = "I can change that flight for you."


def get_order_status(order_id: str) -> str:
    """Get the status of an order.

    Args:
        order_id: The order ID.
    """
    return order_id


@pytest.fixture
def server():
    fake = FakeDigiSelf().start()
    yield fake
    fake.stop()


@pytest.fixture
def settings(server, monkeypatch):
    monkeypatch.setenv("DIGISELF_REALTIME_URL", server.url)
    monkeypatch.setenv("DIGISELF_API_KEY", API_KEY)
    monkeypatch.setenv("DIGISELF_VOICE", VOICE)


@pytest.fixture
def adapter(server, settings):
    adapter, _ = create_adapter(provider="digiself", tick_duration_ms=200)
    adapter.connect(PROMPT, [Tool(get_order_status)], vad_config=None)
    yield adapter
    adapter.disconnect()


def run_until(adapter, condition, max_ticks: int = 10) -> list:
    """Ticks until ``condition(tick)`` holds (a busy machine may delay an event)."""
    ticks = []
    for _ in range(max_ticks):
        ticks.append(adapter.run_tick(SILENCE_TICK))
        if condition(ticks[-1]):
            return ticks
    raise AssertionError(f"condition not met within {max_ticks} ticks")


def silent_ticks(adapter, count: int) -> list:
    return [adapter.run_tick(SILENCE_TICK) for _ in range(count)]


# -- Handshake -----------------------------------------------------------------


def test_connect_sends_the_key_and_the_session_the_benchmark_needs(adapter, server):
    schema = Tool(get_order_status).openai_schema["function"]
    assert server.received[0] == {
        "type": "session.update",
        "session": {
            "type": "realtime",
            "instructions": PROMPT,
            "tools": [
                {
                    "type": "function",
                    "name": "get_order_status",
                    "description": schema["description"],
                    "parameters": schema["parameters"],
                }
            ],
            "tool_choice": "auto",
            "language": "en",
            "backchannel": False,
            "proactive_speech": "off",
            "intelligence_level": "high",
            "audio": {
                "input": {"format": {"type": "audio/pcm", "rate": 16000}},
                "output": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "voice": VOICE,
                },
            },
        },
    }
    assert schema["parameters"]["required"] == ["order_id"]
    assert server.auth_headers == [f"Bearer {API_KEY}"]
    assert server.paths == ["/v1/realtime?model=digiself-voice-1"]
    assert adapter.is_connected and adapter.provider.session_id == SESSION_ID
    # The caller opens the call: the agent is never asked to speak first, and
    # the session is configured once.
    silent_ticks(adapter, 2)
    assert [m["type"] for m in server.received] == ["session.update"]


def test_the_model_the_level_and_the_language_reach_the_server(server, settings):
    adapter, model = create_adapter(
        provider="digiself",
        tick_duration_ms=200,
        model="my-model",
        reasoning_effort="low",
        language="pt-BR",
    )
    adapter.connect(PROMPT, [])
    adapter.disconnect()
    session = server.received[0]["session"]
    # The model is chosen by the URL, before the session exists.
    assert model == "my-model" and "model" not in session
    assert server.paths == ["/v1/realtime?model=my-model"]
    assert session["intelligence_level"] == "standard"
    assert session["language"] == "pt" and session["tools"] == []


def test_extra_session_settings_come_from_the_environment(
    server, settings, monkeypatch
):
    monkeypatch.setenv("DIGISELF_SESSION_EXTRA", '{"x_setting": {"enabled": false}}')
    adapter, _ = create_adapter(provider="digiself", tick_duration_ms=200)
    adapter.connect(PROMPT, [])
    adapter.disconnect()
    session = server.received[0]["session"]
    assert session["x_setting"] == {"enabled": False}
    assert session["backchannel"] is False and session["instructions"] == PROMPT

    monkeypatch.setenv("DIGISELF_SESSION_EXTRA", "[1]")
    adapter, _ = create_adapter(provider="digiself", tick_duration_ms=200)
    with pytest.raises(Exception, match="DIGISELF_SESSION_EXTRA"):
        adapter.connect(PROMPT, [])


def test_connect_returns_once_the_server_says_the_call_is_ready(monkeypatch):
    server = FakeDigiSelf(ready_delay_s=0.4).start()
    try:
        monkeypatch.setenv("DIGISELF_REALTIME_URL", server.url)
        monkeypatch.setenv("DIGISELF_API_KEY", API_KEY)
        monkeypatch.setenv("DIGISELF_VOICE", VOICE)
        adapter, _ = create_adapter(provider="digiself", tick_duration_ms=200)
        started = time.monotonic()
        adapter.connect(PROMPT, [])
        assert time.monotonic() - started >= 0.4
        adapter.run_tick(SILENCE_TICK)
        adapter.disconnect()
        # No caller audio is sent to a session that is not ready.
        frames = server.audio_frames()
        assert len(frames) >= 5 and all(at >= server.ready_at for at, _ in frames)
    finally:
        server.stop()


def test_a_rejected_session_fails_connect(monkeypatch):
    server = FakeDigiSelf(update_reply="error").start()
    try:
        monkeypatch.setenv("DIGISELF_REALTIME_URL", server.url)
        monkeypatch.setenv("DIGISELF_API_KEY", API_KEY)
        monkeypatch.setenv("DIGISELF_VOICE", VOICE)
        adapter, _ = create_adapter(provider="digiself", tick_duration_ms=200)
        with pytest.raises(RuntimeError, match="voice_not_found: unknown voice") as e:
            adapter.connect(PROMPT, [])
        assert API_KEY not in str(e.value)
        assert not adapter.is_connected
        server.wait_for(lambda: len(server.close_codes) == 1)
    finally:
        server.stop()


def test_a_silent_handshake_times_out():
    server = FakeDigiSelf(update_reply="silent").start()
    try:
        provider = DigiSelfProvider(
            url=server.url, api_key=API_KEY, voice=VOICE, handshake_timeout_s=0.3
        )
        with pytest.raises(RuntimeError, match="did not confirm session.update"):
            asyncio.run(provider.connect(PROMPT, []))
        assert provider.ws is None
    finally:
        server.stop()


@pytest.mark.parametrize("missing", ["DIGISELF_API_KEY", "DIGISELF_VOICE"])
def test_a_missing_key_or_voice_fails_connect_with_its_name(
    server, settings, monkeypatch, missing
):
    monkeypatch.delenv(missing)
    adapter = DiscreteTimeDigiSelfAdapter(tick_duration_ms=200)
    with pytest.raises(RuntimeError, match=f"{missing} is not set") as e:
        adapter.connect(PROMPT, [])
    assert API_KEY not in str(e.value)
    assert not adapter.is_connected and server.auth_headers == []


def test_urls_are_checked_and_redacted():
    url = "wss://realtime.example:8443/v1/realtime?token=secret"
    assert redact_url(url) == "wss://realtime.example:8443/v1/realtime"
    assert validate_url("ws://localhost:7871/v1/realtime")
    assert validate_url("wss://realtime.example/v1/realtime")
    for bad in (
        "",
        "http://realtime.example/v1/realtime",
        "wss://user:secret@realtime.example/v1/realtime",
        "ws://realtime.example/v1/realtime",  # the key would travel in plaintext
        "wss://realtime.example:99999/v1/realtime?token=secret",
    ):
        with pytest.raises(ValueError) as e:
            validate_url(bad)
        assert "secret" not in str(e.value)


def test_the_url_names_the_model_once():
    url = "wss://realtime.example/v1/realtime"
    assert url_with_model(url, "a b") == url + "?model=a+b"
    assert url_with_model(url + "?token=x", "m") == url + "?token=x&model=m"
    assert url_with_model(url + "?model=other", "m") == url + "?model=other"
    assert url_with_model(url, None) == url


def test_the_default_url_is_the_hosted_api(monkeypatch):
    monkeypatch.delenv("DIGISELF_REALTIME_URL", raising=False)
    provider = DigiSelfProvider(api_key=API_KEY, voice=VOICE)
    assert provider.url == "wss://realtime-agent.digiself.tech/v1/realtime"


# -- Caller audio: the realtime pump -------------------------------------------


def test_caller_audio_keeps_its_cadence_while_ticks_block(adapter, server):
    started = time.monotonic()
    silent_ticks(adapter, 3)
    time.sleep(1.0)  # the orchestrator blocks: the user simulator is thinking
    silent_ticks(adapter, 3)
    elapsed = time.monotonic() - started
    frames = [(at, frame) for at, frame in server.audio_frames() if at >= started]
    assert all(len(frame) == FRAME_BYTES for _, frame in frames)
    # One 20 ms frame every 20 ms throughout, the blocked second included.
    assert abs(len(frames) - elapsed / 0.02) <= 0.1 * elapsed / 0.02
    gaps = [b[0] - a[0] for a, b in zip(frames, frames[1:])]
    assert max(gaps) < 0.25
    during_block = [f for at, f in frames if started + 0.75 < at < started + 1.45]
    assert len(during_block) >= 25 and all(
        f == bytes(FRAME_BYTES) for f in during_block
    )
    # Simulated time stood still for the block and did not catch up.
    stats = adapter.transport_stats()
    assert stats["stalls"] == 1 and 0.9 < stats["stalled_s"] < 1.3
    assert 2.15 < elapsed < 2.6  # six ticks and the block


def test_caller_speech_reaches_the_server_unbroken_in_real_time(adapter, server):
    import audioop

    speech = audioop.lin2ulaw(tone(1000, hz=300, rate=8000), 2)
    spoken = [speech[i : i + TICK_BYTES] for i in range(0, len(speech), TICK_BYTES)]
    silent_ticks(adapter, 2)
    time.sleep(0.5)  # a stall just before the caller speaks
    for chunk in spoken:
        adapter.run_tick(chunk)
    silent_ticks(adapter, 2)
    reference = CallerAudioUpsampler(16000)
    expected = b"".join(reference.convert_input(chunk) for chunk in spoken)
    server.wait_for(
        lambda: expected[-640:] in b"".join(f for _, f in server.audio_frames())
    )
    frames = server.audio_frames()
    stream = b"".join(frame for _, frame in frames)
    # The second of speech is in the stream whole, with no silence let into it.
    start = stream.find(expected)
    assert start >= 0 and start % FRAME_BYTES == 0
    first, last = start // FRAME_BYTES, (start + len(expected)) // FRAME_BYTES - 1
    assert last - first == 49
    assert 0.9 < frames[last][0] - frames[first][0] < 1.2


def test_ticks_keep_to_a_wall_clock_grid(adapter):
    started = time.monotonic()
    durations = []
    for _ in range(5):
        tick_started = time.monotonic()
        time.sleep(0.03)  # the orchestrator's own work between ticks
        adapter.run_tick(SILENCE_TICK)
        durations.append(time.monotonic() - tick_started)
    # 30 ms late each time, yet five ticks take one second, not 1.15 s.
    assert 0.95 < time.monotonic() - started < 1.1
    assert all(0.15 < d < 0.3 for d in durations[1:])
    # No stall, and no silence let into the caller's audio after the start.
    stats = adapter.transport_stats()
    assert stats["stalls"] == 0 and stats["silence_sent_s"] <= 0.04


# -- Agent audio ---------------------------------------------------------------


def test_agent_reply_is_played_tick_by_tick_and_classified_as_speech(adapter, server):
    speech = tone(1000)
    silent_ticks(adapter, 1)
    server.speak("r1", [(SENTENCE, speech)])
    ticks = silent_ticks(adapter, 9)
    assert played_audio(ticks) == telephony(speech)
    speaking = [t for t in ticks if t.contains_speech]
    assert 5 <= len(speaking) <= 6
    assert all(t.item_ids == ["r1"] for t in speaking)
    for tick in ticks:
        assert sum(len(data) for data, _ in tick.agent_audio_chunks) <= TICK_BYTES
        assert len(tick.get_played_agent_audio()) == TICK_BYTES
    assert not ticks[-1].contains_speech and ticks[-1].agent_audio_bytes == 0
    assert "".join(texts(ticks)) == SENTENCE


def test_a_reply_that_begins_mid_tick_is_placed_where_it_arrived(adapter, server):
    speech = tone(600)
    silent_ticks(adapter, 2)
    # The server starts speaking about 100 ms into the next tick.
    timer = threading.Timer(0.1, server.speak, ("r1", [(SENTENCE, speech)]))
    timer.start()
    ticks = silent_ticks(adapter, 6)
    timer.join()
    first = next(t for t in ticks if t.agent_audio_bytes)
    silence, key = first.agent_audio_chunks[0]
    assert key is None and 40 * 8 <= len(silence) <= 180 * 8
    assert set(silence) == {0x7F} and first.contains_speech
    assert played_audio(ticks) == telephony(speech)


def test_text_is_never_ahead_of_the_audio_that_speaks_it(adapter, server):
    # A slowly spoken "Sure. " (1 s), a pause, then the question.
    pieces = [("Sure. ", tone(1000)), ("Which order is it?", tone(1200, hz=330))]
    server.speak("r1", pieces, pause_ms=300)
    shown, played, first = "", 0, len(telephony(pieces[0][1]))
    for _ in range(20):
        tick = adapter.run_tick(SILENCE_TICK)
        played += len(played_audio([tick]))
        shown += tick.proportional_transcript
        assert "Sure. Which order is it?".startswith(shown)
        if shown != "Sure. Which order is it?":
            assert len(shown) <= 15 * played / 8000
        if played <= first:
            assert len(shown) <= len("Sure. ")  # none of the question yet
    assert shown == "Sure. Which order is it?"
    assert played == first + len(telephony(pieces[1][1]))


def test_audio_that_arrives_while_ticks_block_is_played_late_but_whole(adapter, server):
    speech = tone(2000)
    server.speak("r1", [(SENTENCE, speech)])
    ticks = run_until(adapter, lambda t: t.contains_speech)
    ticks += silent_ticks(adapter, 1)
    time.sleep(0.8)  # the orchestrator blocks while the agent keeps talking
    ticks += silent_ticks(adapter, 12)
    assert played_audio(ticks) == telephony(speech)
    assert all(t.agent_audio_bytes <= TICK_BYTES for t in ticks)
    assert not any(t.was_truncated for t in ticks)
    assert "".join(texts(ticks)) == SENTENCE
    assert 0.6 <= adapter.transport_stats()["max_queued_s"] <= 1.1
    # The queue is gone when the reply is over: the next reply is not late.
    assert adapter._buffered_agent_audio == []
    server.speak("r2", [("Sure.", tone(400))])
    assert len(run_until(adapter, lambda t: t.item_ids == ["r2"])) <= 2


# -- Barge-in and cancelled replies --------------------------------------------


def test_barge_in_cuts_the_reply_and_shows_what_was_spoken(adapter, server):
    speech = tone(3000)
    server.speak("r1", [(SENTENCE + " Which date suits you?", speech)], end=None)
    ticks = run_until(adapter, lambda t: t.contains_speech)
    ticks += silent_ticks(adapter, 4)
    # The server decides the caller's words stop the reply: it says so, stops
    # sending, and reports what was spoken.
    server.stop_speaking()
    server.send(speech_started(), *finished("r1", "I can change that", "cancelled"))
    ticks += run_until(adapter, lambda t: t.was_truncated)
    cut = ticks[-1]
    assert cut.vad_events == ["speech_started", "interrupted"]
    after = silent_ticks(adapter, 3)
    assert all(t.agent_audio_bytes == 0 and not t.contains_speech for t in after)
    played = played_audio(ticks + after)
    assert 0 < len(played) < len(telephony(speech))
    assert telephony(speech).startswith(played)
    shown = "".join(texts(ticks + after))
    assert len(shown) >= 10 and "I can change that".startswith(shown)
    assert adapter._buffered_agent_audio == []
    # The next reply is played as usual.
    answer = tone(400, hz=330)
    server.speak("r2", [("Sure.", answer)])
    later = silent_ticks(adapter, 5)
    assert played_audio(later) == telephony(answer)
    assert "".join(texts(later)) == "Sure."


def test_a_reply_taken_back_after_its_first_audio_shows_none_of_its_unspoken_text(
    adapter, server
):
    # The reply's whole text has arrived (response.output_audio_transcript.done).
    # 0.3 s into the audio the caller goes on speaking: the server takes the
    # reply back, and its closing event says that nothing of it counts.
    speech = tone(3000)
    server.send(created("r1"), text("r1", SENTENCE), text_done("r1", SENTENCE))
    server.send(audio("r1", speech[: 24000 * 2 * 300 // 1000]))
    ticks = run_until(adapter, lambda t: t.contains_speech)
    server.send(audio_done("r1"), done("r1", "cancelled", said=""))
    ticks += run_until(adapter, lambda t: t.was_truncated)
    ticks += silent_ticks(adapter, 4)
    shown = "".join(texts(ticks))
    assert len(shown) <= 8 and SENTENCE.startswith(shown)
    # A reply cut short says in the same place what was spoken.
    server.send(created("r2"), text("r2", SENTENCE), text_done("r2", SENTENCE))
    server.send(audio("r2", speech[: 24000 * 2 * 300 // 1000]))
    later = run_until(adapter, lambda t: t.contains_speech)
    server.send(audio_done("r2"), done("r2", "cancelled", said=SENTENCE[:12]))
    later += run_until(adapter, lambda t: t.was_truncated)
    later += silent_ticks(adapter, 4)
    assert "".join(texts(later)) == SENTENCE[:12]


def test_a_reply_taken_back_before_any_audio_is_not_a_cut(adapter, server):
    server.send(created("r1"), text("r1", "Let me"), text_done("r1", ""))
    server.send(audio_done("r1"), done("r1", "cancelled"))
    ticks = run_until(adapter, lambda t: len(t.events) >= 5)
    ticks += silent_ticks(adapter, 2)
    assert not any(t.was_truncated or t.vad_events for t in ticks)
    assert not any(t.agent_audio_chunks or t.proportional_transcript for t in ticks)


# -- Tools ---------------------------------------------------------------------


def test_tool_call_round_trip(adapter, server):
    answer = tone(600)

    def continue_after_the_result(message: dict):
        if message["type"] == "response.create":
            reply = [created("r2"), text("r2", "It has shipped."), audio("r2", answer)]
            return reply + finished("r2", "It has shipped.")

    server.on_message = continue_after_the_result
    call = tool_call("r1", "call_1", "get_order_status", '{"order_id": "#W1"}')
    server.send(created("r1"), *call, done("r1"))
    tick = run_until(adapter, lambda t: bool(t.tool_calls))[-1]
    assert tick.tool_calls == [
        ToolCall(id="call_1", name="get_order_status", arguments={"order_id": "#W1"})
    ]
    adapter.send_tool_result("call_1", "Order #W1 shipped", request_response=True)
    ticks = silent_ticks(adapter, 6)
    assert server.received[1:] == [
        {
            "type": "conversation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "Order #W1 shipped",
            },
        },
        {"type": "response.create"},
    ]
    assert not any(t.tool_calls for t in ticks)
    assert played_audio(ticks) == telephony(answer)
    assert "".join(texts(ticks)) == "It has shipped."


def test_a_reply_that_speaks_and_then_calls_a_tool(adapter, server):
    said, speech = "Let me check that.", tone(800)
    server.speak("r1", [(said, speech)], end=None)
    ticks = run_until(adapter, lambda t: t.contains_speech)
    # The calls follow once the reply's audio has been sent.
    time.sleep(0.75)
    call = tool_call("r1", "call_1", "get_order_status", '{"order_id": "#W1"}')
    server.send(text_done("r1", said), audio_done("r1"), *call, done("r1"))
    ticks += silent_ticks(adapter, 7)
    calls = [call for t in ticks for call in t.tool_calls]
    assert [(c.id, c.name, c.arguments) for c in calls] == [
        ("call_1", "get_order_status", {"order_id": "#W1"})
    ]
    assert played_audio(ticks) == telephony(speech)
    assert "".join(texts(ticks)) == said
    assert not any(t.was_truncated for t in ticks)


# -- Errors and the end of the call --------------------------------------------


def test_an_error_event_alone_does_not_end_the_call(adapter, server):
    server.send(error("unknown_event", "input_audio_buffer.commit is ignored"))
    ticks = run_until(adapter, lambda t: bool(t.events))
    assert ticks[-1].events[0].describe().startswith("unknown_event")
    silent_ticks(adapter, 2)
    assert adapter.is_connected


def test_a_fatal_error_fails_the_tick_with_the_servers_reason(adapter, server):
    server.send(error("session_expired", "the session ran out"))
    server.close_client(1008, "session expired")
    with pytest.raises(RuntimeError) as e:
        silent_ticks(adapter, 3)
    assert "DigiSelf connection lost" in str(e.value) and "1008" in str(e.value)
    assert "session_expired: the session ran out" in str(e.value)


def test_a_dropped_connection_fails_the_tick(adapter, server):
    silent_ticks(adapter, 1)
    server.close_client(1011, "worker crashed")
    with pytest.raises(RuntimeError, match="DigiSelf connection lost.*1011"):
        silent_ticks(adapter, 3)


def test_a_dropped_connection_fails_the_return_of_a_tool_result(adapter, server):
    server.close_client(1011, "worker crashed")
    server.wait_for(lambda: len(server.close_codes) == 1)
    time.sleep(0.1)
    adapter.send_tool_result("call_1", "shipped")
    with pytest.raises(RuntimeError, match="DigiSelf connection lost"):
        adapter.run_tick(SILENCE_TICK)


def test_disconnect_closes_the_session_and_the_adapter_can_call_again(adapter, server):
    silent_ticks(adapter, 1)
    adapter.disconnect()
    assert not adapter.is_connected
    server.wait_for(lambda: server.close_codes == [1000])
    assert adapter.provider.session_id == SESSION_ID
    assert adapter.get_usage_records() == []
    adapter.disconnect()  # idempotent
    with pytest.raises(RuntimeError, match="Not connected"):
        adapter.run_tick(SILENCE_TICK)
    adapter.connect(PROMPT, [])
    assert adapter.run_tick(SILENCE_TICK, tick_number=1).tick_number == 1
    assert len(server.auth_headers) == 2
