"""Offline OpenAI Realtime playback tests using the actual session and tick paths."""

import base64
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from websockets.protocol import State

from tau2.agent.base.streaming import (
    StreamingMixin,
    StreamingState,
    basic_turn_taking_policy,
)
from tau2.agent.discrete_time_audio_native_agent import (
    DiscreteTimeAudioNativeAgent,
    create_discrete_time_audio_native_agent,
)
from tau2.data_model.audio import AudioFormat
from tau2.data_model.message import UserMessage
from tau2.data_model.run_config import AudioNativeConfig
from tau2.orchestrator.full_duplex_orchestrator import FullDuplexOrchestrator
from tau2.utils.transcript.views import speech_messages
from tau2.voice.audio_native.openai import (
    DiscreteTimeOpenAIAdapter,
    OpenAIRealtimeProvider,
    OpenAIVADConfig,
    OpenAIVADMode,
    parse_realtime_event,
)

TICK_MS = 20
FRAME = b"A" * (8 * TICK_MS)  # 8 kHz mu-law


def speech(start_ms=TICK_MS):
    return parse_realtime_event(
        {"type": "input_audio_buffer.speech_started", "audio_start_ms": start_ms}
    )


def audio(data, response="r1", item="a1"):
    return parse_realtime_event(
        {
            "type": "response.output_audio.delta",
            "response_id": response,
            "item_id": item,
            "delta": base64.b64encode(data).decode(),
        }
    )


def transcript(text, response="r1", item="a1"):
    return parse_realtime_event(
        {
            "type": "response.output_audio_transcript.delta",
            "response_id": response,
            "item_id": item,
            "delta": text,
        }
    )


def done(status="cancelled", response="r1", usage=None):
    return parse_realtime_event(
        {
            "type": "response.done",
            "response": {"status": status, "id": response, "usage": usage},
        }
    )


def play(*batches, vad=None, tick_ms=TICK_MS, audio_format=None):
    """Deliver one event batch per tick and capture outgoing WebSocket messages."""
    provider = OpenAIRealtimeProvider(api_key="test-only")
    ws = provider.ws = AsyncMock(state=State.OPEN)
    ws.recv.return_value = '{"type":"session.updated"}'
    provider.receive_events_for_duration = AsyncMock(side_effect=batches)
    adapter = DiscreteTimeOpenAIAdapter(
        tick_ms, provider=provider, send_audio_instant=True, audio_format=audio_format
    )
    try:
        adapter.connect("Test", [], vad_config=vad)
        ticks = [adapter.run_tick(b"\xff" * adapter.bytes_per_tick) for _ in batches]
    finally:
        adapter.disconnect()
    messages = [json.loads(call.args[0]) for call in ws.send.await_args_list]
    turn = messages[0]["session"]["audio"]["input"]["turn_detection"]
    cuts = [m for m in messages if m["type"] == "conversation.item.truncate"]
    return ticks, turn, cuts


@pytest.mark.parametrize(
    "encoding,rate,silence",
    [("ulaw", 8000, b"\x7f"), ("alaw", 8000, b"\xd5"), ("pcm_s16le", 24000, b"\x00")],
)
def test_interrupted_playback_pads_with_silence_in_the_session_format(
    encoding, rate, silence
):
    fmt = AudioFormat(encoding=encoding, sample_rate=rate)
    half = fmt.bytes_per_second // 100
    ticks, _, cuts = play(
        [audio(b"A" * (half * 2)), transcript("AB"), speech(10)],
        [],
        audio_format=fmt,
    )
    assert [m["audio_end_ms"] for m in cuts] == [10]
    assert ticks[0].agent_audio_bytes == half
    assert ticks[0].get_played_agent_audio() == b"A" * half + silence * half
    assert ticks[1].get_played_agent_audio() == silence * (half * 2)


def test_failed_session_update_closes_owned_socket_before_reconnect(monkeypatch):
    first = AsyncMock(state=State.OPEN)
    first.recv.side_effect = [
        '{"type":"session.created","session":{"id":"old"}}',
        '{"type":"error","error":{"message":"bad config"}}',
    ]
    second = AsyncMock(state=State.OPEN)
    second.recv.side_effect = [
        '{"type":"session.created","session":{"id":"new"}}',
        '{"type":"session.updated"}',
    ]
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    monkeypatch.setattr("websockets.connect", AsyncMock(side_effect=[first, second]))
    adapter = DiscreteTimeOpenAIAdapter(TICK_MS)
    try:
        with pytest.raises(RuntimeError, match="bad config"):
            adapter.connect("Test", [])
        assert not adapter.is_connected
        first.close.assert_awaited_once()
        adapter.connect("Test", [], OpenAIVADConfig(interrupt_response=False))
        assert adapter.provider.session_id == "new"
    finally:
        adapter.disconnect()
    second.close.assert_awaited_once()


def test_default_still_interrupts_immediately_and_does_not_truncate_twice():
    ticks, turn, cuts = play([audio(FRAME * 3)], [speech(), done()], [])
    assert "interrupt_response" not in turn
    assert ticks[1].was_truncated
    assert ticks[1].vad_events == ["speech_started"]
    assert ticks[1].interruption_audio_start_ms == TICK_MS
    assert ticks[1].get_played_agent_audio() == ticks[1].silence_byte * len(FRAME)
    assert not ticks[2].agent_audio_data
    assert [m["item_id"] for m in cuts] == ["a1"]


@pytest.mark.parametrize(
    ("event_tick", "onset_ms", "played_ms"),
    [(0, 0, 0), (1, 200, 200), (1, 300, 300), (1, 400, 400), (3, 600, 600)],
)
def test_auto_interrupt_uses_one_playback_position(event_tick, onset_ms, played_ms):
    # One second of audio with ten evenly spaced transcript markers.
    text = "ABCDEFGHIJ"
    batches = [[audio(b"A" * 8000), transcript(text)], [], [], [], []]
    batches[event_tick].extend([speech(onset_ms), done()])
    ticks, _, cuts = play(*batches, tick_ms=200)
    played = played_ms * 8
    assert b"".join(t.agent_audio_data for t in ticks) == b"A" * played
    assert "".join(t.proportional_transcript for t in ticks) == text[: played_ms // 100]
    assert sum(t.truncated_audio_bytes for t in ticks) == 8000 - played
    assert [m["audio_end_ms"] for m in cuts] == [played_ms]

    # Check the actual message passed to the simulated caller, including padding.
    agent = DiscreteTimeAudioNativeAgent(
        tools=[], domain_policy="test", tick_duration_ms=200
    )
    msg = agent._create_response(ticks[event_tick], [])
    in_tick = played - event_tick * 1600
    assert msg.contains_speech is (in_tick > 0)
    assert msg.content == (text[2 * event_tick : played_ms // 100] or None)
    assert base64.b64decode(msg.audio_content) == (
        b"A" * in_tick + ticks[event_tick].silence_byte * (1600 - in_tick)
    )


def test_auto_interrupt_excludes_other_items_and_discards_only_once():
    # a1 ends at 5 ms, a2 is cut 5 ms in, and a3 is still queued.
    ticks, _, cuts = play(
        [
            audio(FRAME[:40]),
            transcript("A"),
            audio(FRAME, item="a2"),
            transcript("BCDE", item="a2"),
            audio(FRAME, item="a3"),
            transcript("F", item="a3"),
            speech(10),
            done(),
        ],
        [],
    )
    assert ticks[0].proportional_transcript == "A B"
    assert ticks[0].item_ids == ["a1", "a2"]
    assert ticks[0].truncated_audio_bytes == 280
    assert [(c["item_id"], c["audio_end_ms"]) for c in cuts] == [("a2", 5), ("a3", 0)]


@pytest.mark.parametrize(
    "order",
    [
        "ATSC",
        "SATC",
        "ASTC",
        "TSAC",
        "STAC",
        "TASC",
        "ST_AC",
        "TS_AC",
        "SA_TC",
        "AS_TC",
        "S_ATC",
        "CS_AT",
        "TSC_A",
        "ASC_T",
        "SC_T_A",
        "SC_A_T",
    ],
)
def test_interruption_keeps_the_same_text_prefix_across_ticks(order):
    # A/T are the next audio and transcript deltas. S/C are onset and
    # cancellation. An underscore moves delivery into another tick.
    events = {
        "A": audio(FRAME * 2),
        "T": transcript("EFGH"),
        "S": speech(30),
        "C": done(),
    }
    ticks, _, cuts = play(
        [audio(FRAME * 2), transcript("ABCD")],
        *[[events[k] for k in batch] for batch in order.split("_")],
        [],
        vad=OpenAIVADConfig(prefix_padding_ms=0),
    )
    assert [t.proportional_transcript for t in ticks[:2]] == ["AB", "C"]
    assert all(
        not t.proportional_transcript and not t.agent_audio_bytes for t in ticks[2:]
    )
    assert sum(t.agent_audio_bytes for t in ticks) == 240
    assert sum(t.truncated_audio_bytes for t in ticks) == 400
    assert [(m["item_id"], m["audio_end_ms"]) for m in cuts] == [("a1", 30)]


@pytest.mark.parametrize("text_first", [False, True])
def test_unpaired_delta_does_not_retime_previous_speech(text_first):
    # The second pair is longer in text than the first. Both must be emitted
    # once, even when a later item is already queued behind the first one.
    pair = [audio(FRAME * 2), transcript("EFGHIJKL")]
    if text_first:
        pair.reverse()
    ticks, _, cuts = play(
        [audio(FRAME * 3), transcript("ABCD")],
        [pair[0]],
        [pair[1]],
        [
            parse_realtime_event(
                {"type": "response.output_audio.done", "item_id": "a1"}
            ),
            audio(FRAME, "r2", "a2"),
            transcript("M", "r2", "a2"),
        ],
        [],
        [],
    )
    assert [t.proportional_transcript for t in ticks] == [
        "AB",
        "C",
        "D",
        "EFGH",
        "IJKL",
        "M",
    ]
    assert not cuts


@pytest.mark.parametrize("text_tick", [2, 3, 4])
@pytest.mark.parametrize("status", ["completed", "cancelled"])
def test_late_text_waits_even_while_the_previous_span_is_playing(text_tick, status):
    # ABC covers 60 ms. The next ten markers describe 60 + 40 ms of
    # audio. Only 30 ms of that second span will reach the caller.
    batches = [
        [audio(FRAME * 3), transcript("ABC")],
        [audio(FRAME * 3)],
        [],
        [],
        [speech(90)],
        [
            audio(FRAME * 2),
            parse_realtime_event(
                {"type": "response.output_audio.done", "item_id": "a1"}
            ),
            done(status),
        ],
    ]
    batches[text_tick].insert(0, transcript("DEFGHIJKLM"))
    ticks, _, cuts = play(*batches)
    assert [(m["item_id"], m["audio_end_ms"]) for m in cuts] == [("a1", 90)]
    assert sum(t.agent_audio_bytes for t in ticks) == 90 * 8
    assert sum(t.truncated_audio_bytes for t in ticks) == 70 * 8
    assert history_text(as_caller(ticks[:-1])[0]) == ["ABC"]
    expected = "ABCDEF" if status == "completed" else "ABC"
    assert history_text(as_caller(ticks)[0]) == [expected]


def test_queued_item_gets_its_own_transcript_boundary_before_it_plays():
    ticks, _, _ = play(
        [audio(FRAME * 2, "r0", "a0"), audio(FRAME * 2), transcript("ABCD")],
        [transcript("EFGH")],
        [speech(50)],
        [audio(FRAME * 2), done()],
    )
    assert [t.proportional_transcript for t in ticks] == ["", "", "A", ""]


def turn(user_id, ms, *, stop=False):
    if stop:
        return parse_realtime_event(
            dict(
                type="input_audio_buffer.speech_stopped",
                item_id=user_id,
                audio_end_ms=ms,
            )
        )
    return parse_realtime_event(
        dict(
            type="input_audio_buffer.speech_started", item_id=user_id, audio_start_ms=ms
        )
    )


def item_end(status="completed", item="a1", response="r1"):
    return parse_realtime_event(
        {
            "type": "response.output_item.done",
            "response_id": response,
            "item": {"id": item, "type": "message", "status": status},
        }
    )


def as_caller(ticks):
    """Record the messages as the other participant sees them, with no model calls."""
    agent = DiscreteTimeAudioNativeAgent([], "Test", tick_duration_ms=TICK_MS)
    state = StreamingState()
    frames = []
    for i, tick in enumerate(ticks):
        frame = agent._create_response(tick, [])
        frames.append(frame)
        state.update_input_turn_taking_buffer(frame)
        state.record_tick(
            i, "t", None, frame if frame.contains_speech or frame.content else None
        )
    return state, frames


def history_text(state):
    return [m.content for m in state.get_linearized_messages() if m.content]


@pytest.mark.parametrize("boundary", range(1, 7))
def test_final_text_survives_every_completion_boundary(boundary):
    # Only the receive boundary moves. The audio and ordered events are identical.
    last = [
        transcript("失败"),
        parse_realtime_event({"type": "response.output_audio.done", "item_id": "a1"}),
        parse_realtime_event(
            {
                "type": "response.output_audio_transcript.done",
                "item_id": "a1",
                "transcript": "退款失败",
            }
        ),
        parse_realtime_event({"type": "response.content_part.done", "item_id": "a1"}),
        item_end(),
        done("completed"),
    ]
    ticks, _, cuts = play(
        [audio(FRAME * 2), transcript("退款")],
        last[:boundary],
        last[boundary:],
        [],
    )
    state, frames = as_caller(ticks)
    assert not cuts
    assert [t.agent_audio_bytes for t in ticks] == [160, 160, 0, 0]
    assert [m.contains_speech for m in frames] == [True, True, False, False]
    assert [m.content for m in frames] == [
        "退",
        "款失败" if boundary >= 5 else "款",
        None,
        None,
    ]
    assert history_text(state) == ["退款失败"]
    assert state.ticks[1].other_chunk.content == "款失败"


@pytest.mark.parametrize("drained", [False, True])
@pytest.mark.parametrize("status", ["completed", "cancelled"])
def test_audio_end_can_label_remaining_playback_but_cannot_revise_it(drained, status):
    # A 30 ms item spans two ticks. In one schedule the text arrives
    # before the last 10 ms plays, in the other it arrives just after.
    end = parse_realtime_event(
        {"type": "response.output_audio.done", "item_id": "a1", "response_id": "r1"}
    )
    late = [transcript("50"), end]
    ticks, _, cuts = play(
        [audio(FRAME + FRAME[:80])],
        [] if drained else late,
        late if drained else [],
        [done(status)],
    )
    assert not cuts
    assert [t.agent_audio_bytes for t in ticks] == [160, 80, 0, 0]
    assert not any(t.transcript_revisions for t in ticks[:3])
    assert history_text(as_caller(ticks[:3])[0]) == ([] if drained else ["50"])
    revise = drained and status == "completed"
    assert ticks[-1].transcript_revisions == ({"a1": "50"} if revise else {})
    assert history_text(as_caller(ticks)[0]) == (
        ["50"] if not drained or revise else []
    )


@pytest.mark.parametrize("cut", [False, True])
def test_only_a_confirmed_end_can_revise_a_drained_item(cut):
    future = [audio(FRAME * 2), speech(40), done()] if cut else [done("completed")]
    ticks, _, _ = play(
        [audio(FRAME * 2), transcript("AB")], [transcript("CD")], future, []
    )
    state, frames = as_caller(ticks[:2])
    assert history_text(state) == ["AB"]
    snapshot = state.model_copy(update={"ticks": list(state.ticks)})
    agent = DiscreteTimeAudioNativeAgent([], "Test", tick_duration_ms=TICK_MS)
    notification = agent._create_response(ticks[2], [])
    assert not notification.content and not notification.contains_speech
    state.update_input_turn_taking_buffer(notification)
    assert history_text(state) == (["AB"] if cut else ["ABCD"])
    assert history_text(snapshot) == ["AB"]
    assert [m.content for m in frames] == ["A", "B"]


@pytest.mark.parametrize("status", ["cancelled", "failed", "incomplete"])
def test_aborted_response_does_not_finalize_unpaired_text(status):
    ticks, _, _ = play(
        [audio(FRAME * 2), transcript("AB")],
        [transcript("CD")],
        [item_end("incomplete"), done(status)],
        [],
    )
    assert history_text(as_caller(ticks)[0]) == ["AB"]


def test_late_completion_reaches_the_caller_and_saved_trajectory_once():
    """Drive the real two-channel tick loop, including its deep-copied trajectory."""

    class Listener:
        get_next_chunk = StreamingMixin.get_next_chunk
        get_init_state = staticmethod(StreamingState)

        def speech_detection(self, msg):
            return msg.contains_speech

        def _next_turn_taking_action(self, state):
            return None

        def _perform_turn_taking_action(self, state, action):
            return UserMessage(role="user", contains_speech=False), state

    provider = OpenAIRealtimeProvider(api_key="test-only")
    provider.ws = AsyncMock(state=State.OPEN)
    provider.ws.recv.return_value = '{"type":"session.updated"}'
    provider.receive_events_for_duration = AsyncMock(
        side_effect=[
            [audio(FRAME * 2), transcript("AB")],
            [transcript("CD")],
            [done("completed")],
            [],
        ]
    )
    adapter = DiscreteTimeOpenAIAdapter(
        TICK_MS, provider=provider, send_audio_instant=True
    )
    agent = DiscreteTimeAudioNativeAgent(
        [], "Test", adapter=adapter, tick_duration_ms=TICK_MS
    )
    call = FullDuplexOrchestrator(
        "test", agent, Listener(), Mock(), SimpleNamespace(agent_opener="")
    )
    try:
        call._initialize_full_duplex()
        call.step()
        call.step()
        original = call.get_trajectory()
        original_messages = list(call.agent_state.messages)
        call.step()
        # The caller processes the preceding assistant tick.
        assert history_text(call.user_state) == ["AB"]
        call.step()
        assert history_text(call.user_state) == ["ABCD"]
        assert history_text(call.agent_state) == ["ABCD"]
        assert [m.content for m in call.agent_state.messages if m.content] == [
            "A",
            "BCD",
        ]
        assert [m.content for m in original_messages if m.content] == ["A", "B"]
        saved = call.get_trajectory()
        assert [m.content for m in speech_messages(saved) if m.content] == ["ABCD"]
        assert original[2].agent_chunk.content == "B"
        assert saved[2].agent_chunk.content == "BCD"
        assert saved[2].agent_chunk.raw_data["proportional_transcript"] == "B"
        assert (
            original[2].agent_chunk.audio_content == saved[2].agent_chunk.audio_content
        )
        assert not saved[3].agent_chunk.contains_speech
        assert not saved[3].agent_chunk.content
    finally:
        adapter.disconnect()


def test_completion_does_not_repair_an_earlier_truncation():
    ticks, _, _ = play(
        [audio(FRAME * 2), transcript("AB")],
        [transcript("CD"), speech(30)],
        [item_end(), done("completed")],
        [],
    )
    state, frames = as_caller(ticks)
    assert history_text(state) == ["AB"]
    assert [m.content for m in frames] == ["A", "B", None, None]


def test_fully_late_transcript_revises_the_played_item_without_extra_speech():
    ticks, _, _ = play([audio(FRAME)], [], [transcript("AB")], [done("completed")], [])
    state, frames = as_caller(ticks)
    assert history_text(state) == ["AB"]
    assert [m.contains_speech for m in frames] == [True, False, False, False, False]
    assert all(m.content is None for m in frames)
    assert state.ticks[0].other_chunk.content == "AB"


@pytest.mark.parametrize("delay", [0, 1, 3])
def test_cancelling_the_response_preserves_a_completed_item(delay):
    terminal = [[item_end()]] + [[] for _ in range(delay)]
    terminal[-1].append(done())
    ticks, _, _ = play(
        [audio(FRAME * 2), transcript("AB")],
        [transcript("CD")],
        *terminal,
        [],
    )
    assert history_text(as_caller(ticks[:2])[0]) == ["AB"]
    assert history_text(as_caller(ticks[:3])[0]) == ["ABCD"]
    assert history_text(as_caller(ticks)[0]) == ["ABCD"]
    assert ticks[2].transcript_revisions == {"a1": "BCD"}
    assert not any(t.transcript_revisions for t in ticks[3:])


def test_late_text_targets_the_original_item_even_in_a_mixed_frame():
    second = [audio(b"B" * 80, "r2", "a2"), transcript("XY", "r2", "a2")]
    ticks, _, _ = play(
        [audio(FRAME[:80]), transcript("AB"), *second],
        [transcript("CD"), transcript("Z", "r2", "a2")],
        [
            done("completed", "r2"),
            audio(FRAME, "r3", "a3"),
            transcript("NEW", "r3", "a3"),
        ],
        [item_end(), done("completed")],
        [item_end(), done("completed")],
    )
    state, frames = as_caller(ticks)
    assert [m.content for m in frames] == ["AB XY", None, "NEW", None, None]
    assert state.ticks[0].other_chunk.content == "ABCD XYZ"
    assert state.ticks[2].other_chunk.content == "NEW"


def test_item_completion_is_local_and_does_not_complete_siblings():
    ticks, _, _ = play(
        [
            audio(FRAME[:80]),
            transcript("A"),
            audio(FRAME[:80], item="a2"),
            transcript("X", item="a2"),
        ],
        [transcript("B"), transcript("Y", item="a2")],
        [item_end()],
        [item_end("incomplete", item="a2"), done()],
    )
    assert history_text(as_caller(ticks)[0]) == ["AB X"]


def test_no_text_for_a_completed_item_with_no_audio():
    ticks, _, _ = play([transcript("not played")], [item_end(), done("completed")])
    assert history_text(as_caller(ticks)[0]) == []


def test_unrelated_completion_and_empty_packets_do_not_steal_a_tail():
    ticks, _, _ = play(
        [audio(FRAME * 2), transcript("AB")],
        [transcript("CD")],
        [audio(b""), done("completed", "r2")],
        [
            done("completed"),
            audio(b"B" * 160, "r3", "a3"),
            transcript("XY", "r3", "a3"),
        ],
        [done("completed")],
    )
    state, frames = as_caller(ticks)
    assert [m.content for m in frames] == ["A", "B", None, "XY", None]
    assert history_text(as_caller(ticks[:3])[0]) == ["AB"]
    assert as_caller(ticks[:4])[0].ticks[1].other_chunk.content == "BCD"
    assert state.ticks[1].other_chunk.content == "BCD"
    assert state.ticks[3].other_chunk.content == "XY"


@pytest.mark.parametrize("first_end", [20, 25])
def test_separate_turns_in_one_tick_cut_both_items(first_end):
    first = FRAME if first_end == 20 else FRAME * 2
    ticks, _, cuts = play(
        [audio(first), transcript("ABCD")],
        [
            turn("u1", first_end),
            done(),
            turn("u1", 28, stop=True),
            audio(b"B" * 160, "r2", "a2"),
            transcript("WXYZ", "r2", "a2"),
            done("completed", "r2"),
            turn("u2", 35),
        ],
        [],
    )
    kept = (first_end - 20) * 8
    assert ticks[1].agent_audio_data == b"A" * kept + b"B" * (120 - kept)
    assert ticks[1].proportional_transcript == ("WXY" if not kept else "C WX")
    assert ticks[1].truncated_audio_bytes == len(first) + 160 - 280
    assert not ticks[2].agent_audio_data
    assert [(c["item_id"], c["audio_end_ms"]) for c in cuts] == [
        ("a1", first_end),
        ("a2", 35 - first_end),
    ]


@pytest.mark.parametrize(
    ("stop_id", "next_id", "next_ms"),
    [
        (None, "u2", 35),
        ("u1", "u1", 35),
        ("u1", "u2", 19),
        ("other", "u2", 35),
        ("u1", None, 35),
        ("u1", "u2", 20),
    ],
)
def test_ambiguous_repeat_preserves_replacement(stop_id, next_id, next_ms):
    stopped = [turn(stop_id, 28, stop=True)] if stop_id else []
    ticks, _, cuts = play(
        [audio(FRAME)],
        [
            turn("u1", 20),
            done(),
            *stopped,
            audio(b"B" * 160, "r2", "a2"),
            done("completed", "r2"),
            turn(next_id, next_ms),
        ],
        [],
    )
    assert ticks[1].agent_audio_data == b"B" * 160
    assert [(c["item_id"], c["audio_end_ms"]) for c in cuts] == [("a1", 20)]


@pytest.mark.parametrize("delay", [0, 1])
def test_completed_response_can_finish_late_text_over_remaining_audio(delay):
    ticks, _, _ = play(
        [audio(FRAME * 4), transcript("AB")],
        [transcript("CDEF")] + ([] if delay else [done("completed")]),
        [done("completed")] if delay else [],
        [],
        [],
    )
    assert "".join(t.proportional_transcript for t in ticks) == "ABCDEF"
    assert not ticks[-1].proportional_transcript


def test_speech_in_a_gap_retires_a_declared_audio_part_before_its_first_packet():
    declared = parse_realtime_event(
        {
            "type": "response.content_part.added",
            "response_id": "r1",
            "item_id": "a1",
            "part": {"type": "audio"},
        }
    )
    ticks, _, cuts = play(
        [declared],
        [speech(), audio(FRAME), transcript("unheard")],
        [done(), audio(FRAME, "r2", "a2"), transcript("X", "r2", "a2")],
    )
    assert [t.proportional_transcript for t in ticks] == ["", "", "X"]
    assert [t.agent_audio_bytes for t in ticks] == [0, 0, len(FRAME)]
    assert [(c["item_id"], c["audio_end_ms"]) for c in cuts] == [("a1", 0)]


def test_first_speech_with_no_active_audio_keeps_the_next_response():
    text = parse_realtime_event(
        {
            "type": "response.content_part.added",
            "response_id": "r1",
            "item_id": "a1",
            "part": {"type": "text"},
        }
    )
    ticks, _, cuts = play([text], [speech(), audio(FRAME, "r2", "a2")])
    assert ticks[1].agent_audio_data == FRAME
    assert not cuts


def test_cut_does_not_attach_late_text_to_a_replacement():
    new = b"B" * len(FRAME)
    ticks, _, cuts = play(
        [audio(FRAME * 2), transcript("ABCD")],
        [
            speech(30),
            transcript("EFGH"),
            audio(new, "r2", "a2"),
            transcript("XY", "r2", "a2"),
        ],
        [audio(FRAME * 2), done(), transcript("late")],
        [],
    )
    assert [t.proportional_transcript for t in ticks] == ["AB", "C X", "Y", ""]
    assert [(c["item_id"], c["audio_end_ms"]) for c in cuts] == [("a1", 30)]
    assert sum(t.truncated_audio_bytes for t in ticks) == 400


def test_text_ahead_of_audio_before_the_interruption_stays_pending():
    ticks, _, cuts = play(
        [audio(FRAME * 3), transcript("ABCDEF")],
        [transcript("GHIJKL")],
        [speech(50)],
        [audio(FRAME * 3), done()],
    )
    assert [t.proportional_transcript for t in ticks] == ["AB", "CD", "E", ""]
    assert [c["audio_end_ms"] for c in cuts] == [50]


def test_gap_cut_excludes_padding_and_does_not_cancel_new_audio():
    ticks, _, cuts = play(
        [audio(FRAME[:40])],
        [speech(), audio(FRAME, "r2", "a2"), audio(FRAME, response=None)],
        [done(), audio(FRAME, "r2", "a2")],
        [],
    )
    assert [t.item_ids for t in ticks] == [["a1"], ["a2"], ["a2"], []]
    assert [(c["item_id"], c["audio_end_ms"]) for c in cuts] == [("a1", 5)]


@pytest.mark.parametrize("gap", [False, True])
def test_speech_in_a_gap_blocks_late_audio_before_cancellation(gap):
    new = b"B" * len(FRAME)
    batches = [[speech()], [audio(FRAME)]] if gap else [[speech(), audio(FRAME)]]
    ticks, _, cuts = play(
        [audio(FRAME), transcript("A")],
        *batches,
        [done(), audio(new, "r2", "a2"), transcript("X", "r2", "a2")],
        [],
    )
    assert b"".join(t.agent_audio_data for t in ticks) == FRAME + new
    assert "".join(t.proportional_transcript for t in ticks) == "AX"
    assert sum(t.truncated_audio_bytes for t in ticks) == len(FRAME)
    assert [(m["item_id"], m["audio_end_ms"]) for m in cuts] == [("a1", TICK_MS)]


@pytest.mark.parametrize(
    "end",
    [
        done("completed"),
        parse_realtime_event({"type": "response.output_audio.done", "item_id": "a1"}),
        parse_realtime_event(
            {"type": "response.output_item.done", "item": {"id": "a1"}}
        ),
    ],
)
def test_speech_after_audio_has_ended_does_not_cut_a_drained_item(end):
    ticks, _, cuts = play(
        [audio(FRAME), end],
        [speech(), audio(FRAME, "r2", "a2"), transcript("Y", "r2", "a2")],
    )
    assert ticks[1].proportional_transcript == "Y"
    assert not ticks[1].was_truncated and not cuts


def test_speech_in_a_gap_with_interruptions_disabled_does_not_retire_the_item():
    ticks, _, cuts = play(
        [audio(FRAME), transcript("A")],
        [speech()],
        [audio(FRAME), transcript("B")],
        vad=OpenAIVADConfig(interrupt_response=False),
    )
    assert [t.proportional_transcript for t in ticks] == ["A", "", "B"]
    assert not cuts


def test_silent_tick_does_not_make_a_talking_caller_yield():
    config = AudioNativeConfig(provider="openai")
    tick_ms = int(config.tick_duration_ms)
    frame = b"A" * (8 * tick_ms)
    batches = [
        [audio(frame * 2), transcript(part)] for part in ("AB", "CD", "EF", "GH")
    ]
    ticks, _, cuts = play(*batches, [speech(4 * tick_ms), done()], tick_ms=tick_ms)
    agent = DiscreteTimeAudioNativeAgent([], "Test", tick_duration_ms=tick_ms)
    messages = [agent._create_response(t, []) for t in ticks]
    # The caller was already speaking and still has a chunk to deliver.
    state = StreamingState(
        input_turn_taking_buffer=messages,
        consecutive_self_speaking_ticks=6,
        output_streaming_queue=[UserMessage(role="user", content="still talking")],
    )
    action, _ = basic_turn_taking_policy(
        state,
        yield_threshold_when_interrupted=config.yield_threshold_when_interrupted_ticks,
        yield_threshold_when_interrupting=config.yield_threshold_when_interrupting_ticks,
    )
    assert action == "keep_talking"
    assert [m.content for m in messages] == ["A", "B", "C", "D", None]
    assert messages[-1].contains_speech is False
    assert ticks[-1].truncated_audio_bytes == 4 * len(frame)
    assert [m["audio_end_ms"] for m in cuts] == [4 * tick_ms]


@pytest.mark.parametrize("cancel_first", [False, True])
def test_vad_also_reports_a_completed_item_still_playing(cancel_first):
    stop = [speech(), done(response="r2")]
    if cancel_first:
        stop.reverse()
    ticks, _, cuts = play(
        [audio(FRAME * 5), transcript("ABCDE"), done("completed")],
        [audio(FRAME * 2, "r2", "a2"), *stop],
        [],
    )
    assert [t.proportional_transcript for t in ticks] == ["A", "", ""]
    assert ticks[1].truncated_audio_bytes == len(FRAME) * 6
    assert sorted((c["item_id"], c["audio_end_ms"]) for c in cuts) == [
        ("a1", TICK_MS),
        ("a2", 0),
    ]


def test_auto_interrupt_keeps_replacement_and_drops_late_audio_after_it():
    new = b"B" * len(FRAME)
    ticks, _, cuts = play(
        [audio(FRAME * 3), transcript("ABC")],
        [speech(), audio(new * 2, "r2", "a2"), transcript("XY", "r2", "a2"), done()],
        [audio(FRAME)],
        [],
    )
    assert [t.agent_audio_data for t in ticks] == [FRAME, new, new, b""]
    assert [t.get_played_agent_audio() for t in ticks[:3]] == [FRAME, new, new]
    assert [t.proportional_transcript for t in ticks] == ["A", "X", "Y", ""]
    assert sum(t.truncated_audio_bytes for t in ticks) == 3 * len(FRAME)
    assert [m["item_id"] for m in cuts] == ["a1"]


@pytest.mark.parametrize("cancel_first", [False, True])
def test_timed_cut_and_replacement_with_either_event_order(cancel_first):
    new = b"B" * len(FRAME)
    stop = [speech(30), done()]
    if cancel_first:
        stop.reverse()
    ticks, _, cuts = play(
        [audio(FRAME * 3), transcript("ABCDEF")],
        [*stop, audio(new * 2, "r2", "a2"), transcript("WXYZ", "r2", "a2")],
        [],
        [],
    )
    assert b"".join(t.agent_audio_data for t in ticks) == FRAME + FRAME[:80] + new * 2
    assert [t.proportional_transcript for t in ticks] == ["AB", "C W", "XY", "Z"]
    assert sum(t.truncated_audio_bytes for t in ticks) == 240
    assert [(m["item_id"], m["audio_end_ms"]) for m in cuts] == [("a1", 30)]


@pytest.mark.parametrize("with_config", [False, True])
def test_agent_factory_forwards_vad_config(with_config):
    kwargs = (
        {"audio_native_config": AudioNativeConfig(provider="openai")}
        if with_config
        else {"provider": "openai"}
    )
    vad = OpenAIVADConfig(interrupt_response=False)
    agent = create_discrete_time_audio_native_agent(
        [], "Test", vad_config=vad, **kwargs
    )
    assert agent.vad_config == vad


@pytest.mark.parametrize("automatic", [False, True])
def test_truncate_send_failure_keeps_usage_from_the_batch(automatic):
    provider = OpenAIRealtimeProvider(api_key="test-only", model="gpt-realtime")
    provider.ws = AsyncMock(state=State.OPEN)
    provider.ws.recv.return_value = '{"type":"session.updated"}'
    provider.receive_events_for_duration = AsyncMock(
        return_value=[audio(FRAME), speech(0), done(usage={"output_tokens": 9})]
    )
    provider.truncate_item = AsyncMock(side_effect=OSError("send failed"))
    adapter = DiscreteTimeOpenAIAdapter(
        TICK_MS, provider=provider, send_audio_instant=True
    )
    try:
        adapter.connect("Test", [], OpenAIVADConfig(interrupt_response=automatic))
        with pytest.raises(OSError, match="send failed"):
            adapter.run_tick(FRAME)
    finally:
        adapter.disconnect()
    assert [(r.scope_id, r.output_tokens) for r in adapter.get_usage_records()] == [
        ("r1", 9)
    ]


@pytest.mark.parametrize("reconnect", [False, True])
def test_failed_truncate_usage_never_appears_on_another_tick(reconnect):
    provider = OpenAIRealtimeProvider(api_key="test-only", model="gpt-realtime")
    provider.ws = AsyncMock(state=State.OPEN)
    provider.ws.recv.return_value = '{"type":"session.updated"}'
    provider.receive_events_for_duration = AsyncMock(
        side_effect=[
            [audio(FRAME), done(usage={"output_tokens": 9})],
            [],
            [done("completed", "r2", {"output_tokens": 4})],
        ]
    )
    provider.truncate_item = AsyncMock(side_effect=OSError("send failed"))
    adapter = DiscreteTimeOpenAIAdapter(
        TICK_MS, provider=provider, send_audio_instant=True
    )
    try:
        adapter.connect("Test", [])
        with pytest.raises(OSError, match="send failed"):
            adapter.run_tick(FRAME)
        if reconnect:
            adapter.disconnect()
            adapter.connect("Test", [])
        assert not adapter.run_tick(FRAME).usage_records
        assert [u.output_tokens for u in adapter.run_tick(FRAME).usage_records] == [4]
    finally:
        adapter.disconnect()
    assert [u.output_tokens for u in adapter.get_usage_records()] == [9, 4]


@pytest.mark.parametrize("mode", [OpenAIVADMode.SERVER_VAD, OpenAIVADMode.SEMANTIC_VAD])
def test_vad_can_report_speech_without_stopping_playback(mode):
    ticks, turn, cuts = play(
        [audio(FRAME * 3), transcript("ABC")],
        [speech()],
        [done("completed")],
        vad=OpenAIVADConfig(mode=mode, interrupt_response=False),
    )
    assert turn["type"] == mode.value
    assert turn["interrupt_response"] is False
    assert ticks[1].vad_events == ["speech_started"]
    assert all(t.agent_audio_data == FRAME and not t.was_truncated for t in ticks)
    assert [t.proportional_transcript for t in ticks] == ["A", "B", "C"]
    assert not cuts


def test_manual_mode_still_disables_turn_detection():
    _, turn, _ = play([], vad=OpenAIVADConfig(mode=OpenAIVADMode.MANUAL))
    assert turn is None


def test_cancel_after_speech_reports_the_played_item_duration_once():
    ticks, _, cuts = play(
        [audio(FRAME * 5), transcript("ABCDE")],
        [speech()],
        [done(usage={"output_tokens": 9})],
        [done(), audio(FRAME)],
        [],
        vad=OpenAIVADConfig(interrupt_response=False),
    )
    assert [t.proportional_transcript for t in ticks] == ["A", "B", "", "", ""]
    assert ticks[2].was_truncated
    assert ticks[2].truncated_audio_bytes == 3 * len(FRAME)
    assert ticks[2].usage_records[0].output_tokens == 9
    assert ticks[2].usage_records[0].scope_id == "r1"
    assert all(not t.agent_audio_data for t in ticks[2:])
    assert not ticks[3].was_truncated
    assert cuts == [
        {
            "type": "conversation.item.truncate",
            "item_id": "a1",
            "content_index": 0,
            "audio_end_ms": 2 * TICK_MS,
        }
    ]


def test_cancellation_excludes_padding_and_other_items_from_played_duration():
    # The first tick plays 5 ms of another item, 10 ms of a1 and 5 ms of padding.
    ticks, _, cuts = play(
        [audio(FRAME[:40], "r0", "a0"), audio(FRAME[:80])],
        [audio(FRAME), audio(FRAME), done()],
    )
    assert ticks[1].truncated_audio_bytes == 2 * len(FRAME)
    assert [(m["item_id"], m["audio_end_ms"]) for m in cuts] == [("a1", 10)]


@pytest.mark.parametrize("cancel_first", [False, True])
def test_cancel_without_speech_preserves_the_entire_replacement(cancel_first):
    new = b"B" * len(FRAME)
    batch = [audio(new * 2, "r2", "a2"), transcript("XY", "r2", "a2")]
    batch.insert(0 if cancel_first else len(batch), done())
    ticks, _, cuts = play(
        [audio(FRAME * 3), transcript("ABC")], batch, [audio(FRAME)], []
    )
    assert ticks[1].was_truncated
    assert ticks[1].truncated_audio_bytes == 2 * len(FRAME)
    assert [t.agent_audio_data for t in ticks] == [FRAME, new, new, b""]
    assert [t.proportional_transcript for t in ticks] == ["A", "X", "Y", ""]
    assert "truncation_applied" not in ticks[1].model_dump()
    assert [(m["item_id"], m["audio_end_ms"]) for m in cuts] == [("a1", TICK_MS)]


def test_cancellation_before_playback_cuts_only_matching_items():
    ticks, _, cuts = play(
        [audio(FRAME), audio(FRAME, item="a2"), done()], [audio(FRAME)]
    )
    assert ticks[0].was_truncated
    assert all(not t.agent_audio_data for t in ticks)
    assert [(m["item_id"], m["audio_end_ms"]) for m in cuts] == [("a1", 0), ("a2", 0)]


def test_cancel_with_no_backlog_still_rejects_late_audio_by_item():
    ticks, _, cuts = play(
        [audio(FRAME)],
        [done()],
        [audio(FRAME, response=None), transcript("late")],
    )
    assert not ticks[1].was_truncated
    assert not ticks[2].agent_audio_data
    assert not ticks[2].proportional_transcript
    assert not cuts


@pytest.mark.parametrize(
    "event",
    [
        done("completed"),
        done("failed"),
        done("incomplete"),
        done(response="other"),
        done(response=None),
    ],
)
def test_unrelated_or_unidentified_done_does_not_clear_audio(event):
    ticks, _, cuts = play([audio(FRAME * 2)], [event])
    assert ticks[1].agent_audio_data == FRAME
    assert not ticks[1].was_truncated
    assert not cuts


def finish_events(kind):
    confirmation = []
    if kind in {"item", "both"}:
        confirmation.append(item_end())
    if kind in {"response", "both"}:
        confirmation.append(done("completed"))
    return confirmation


@pytest.mark.parametrize("end_kind", ["item", "response", "both"])
@pytest.mark.parametrize("onset", [30, 34])
@pytest.mark.parametrize("order", ["before", "same", "later"])
def test_onset_at_or_after_end_preserves_every_character(end_kind, onset, order):
    completed = finish_events(end_kind)
    batch = [transcript("失败")]
    if order == "before":
        batch.extend(completed)
    batch.append(speech(onset))
    if order == "same":
        batch.extend(completed)
    ticks, _, cuts = play(
        [audio(FRAME + FRAME[:80]), transcript("退款")],
        batch,
        completed if order == "later" else [],
        [],
    )
    state, frames = as_caller(ticks)
    assert history_text(state) == ["退款失败"]
    assert [t.agent_audio_bytes for t in ticks] == [160, 80, 0, 0]
    assert ticks[1].vad_events == ["speech_started"]
    assert sum(t.truncated_audio_bytes for t in ticks) == 0
    assert not any(m.content or m.contains_speech for m in frames[2:])
    if order == "before":
        assert not cuts and not ticks[1].was_truncated
    else:
        # A live stream must be stopped even at its current queue boundary.
        assert [c["audio_end_ms"] for c in cuts] in ([], [30])


@pytest.mark.parametrize("kind", ["item", "response", "both"])
@pytest.mark.parametrize("position", [40, 50, 60])
@pytest.mark.parametrize("order", ["early", "before", "after", "later"])
def test_late_confirmation_uses_the_played_prefix(kind, position, order):
    end = finish_events(kind)
    second = [transcript("DEF")]
    third = [speech(position)]
    if order == "early":
        second += end
    elif order == "before":
        third = end + third
    elif order == "after":
        third += end
    ticks, _, cuts = play(
        [audio(FRAME * 3), transcript("ABC")],
        second,
        third,
        end if order == "later" else [],
        end,
        [],
    )
    state, frames = as_caller(ticks)
    expected = "ABCDEF"[: position // 10]
    assert history_text(state) == [expected]
    assert sum(t.agent_audio_bytes for t in ticks) == position * 8
    assert sum(t.truncated_audio_bytes for t in ticks) == (60 - position) * 8
    if position < 60:
        assert [c["audio_end_ms"] for c in cuts] == [position]
    assert not any(f.contains_speech or f.content for f in frames[3:])
    assert not any(t.transcript_revisions for t in ticks[4:])
    if order == "later":
        assert history_text(as_caller(ticks[:3])[0]) == [
            "AB" if position == 40 else "ABC"
        ]
    elif position == 50:
        assert not any(t.transcript_revisions for t in ticks)


@pytest.mark.parametrize("status", ["cancelled", "incomplete", "failed"])
@pytest.mark.parametrize("same", [True, False])
def test_only_prior_explicit_item_success_survives_unsuccessful_response(status, same):
    terminal = [done(status)]
    ticks, _, _ = play(
        [audio(FRAME * 3), transcript("ABC")],
        [transcript("DEF")],
        ([item_end()] if same else []) + [speech(50)] + (terminal if same else []),
        [] if same else terminal,
        [item_end(), done("completed")],
        [],
    )
    # Only the same-batch case includes item success before the parent ends.
    expected = "ABCDE" if same else "ABC"
    assert history_text(as_caller(ticks)[0]) == [expected]
    assert not any(t.transcript_revisions for t in ticks)


def test_late_end_at_prior_span_boundary_does_not_expose_next_span():
    ticks, _, _ = play(
        [audio(FRAME * 2), transcript("ABCD")],
        [transcript("EFGH")],
        [audio(FRAME * 2), speech(40)],
        [done("completed")],
    )
    assert history_text(as_caller(ticks)[0]) == ["ABCD"]
    assert not any(t.transcript_revisions for t in ticks)


def test_late_media_after_live_gap_cannot_turn_pending_text_into_heard_text():
    ticks, _, cuts = play(
        [audio(FRAME * 2), transcript("AB")],
        [transcript("CD")],
        [speech(40)],
        [audio(FRAME * 2)],
        [done("completed")],
        [],
    )
    assert history_text(as_caller(ticks)[0]) == ["AB"]
    assert [c["audio_end_ms"] for c in cuts] == [40]
    assert sum(t.truncated_audio_bytes for t in ticks) == len(FRAME) * 2


def test_partial_cut_can_use_complete_media_when_confirmation_arrives_later():
    ticks, _, _ = play(
        [audio(FRAME * 2), transcript("AB")],
        [
            transcript("CD"),
            parse_realtime_event(
                {"type": "response.output_audio.done", "item_id": "a1"}
            ),
            speech(30),
        ],
        [item_end(), done("completed")],
        [],
    )
    assert history_text(as_caller(ticks)[0]) == ["ABC"]


def test_closing_old_item_does_not_revise_the_replacement():
    ticks, _, _ = play(
        [audio(FRAME * 3), transcript("ABC")],
        [transcript("DEF")],
        [speech(50), audio(b"B" * 80, "r2", "a2"), transcript("XY", "r2", "a2")],
        [done("completed")],
        [],
    )
    state, frames = as_caller(ticks)
    assert frames[2].content == "C XY"
    assert state.ticks[2].other_chunk.content == "CDE XY"
    assert state.ticks[2].other_chunk.utterance_ids == ["a1", "a2"]
    assert ticks[3].transcript_revisions == {"a1": "CDE"}


@pytest.mark.parametrize("zero", ["before", "after", "alone"])
def test_empty_delta_never_becomes_an_audio_owner(zero):
    other = [audio(b"B" * len(FRAME), "r2", "a2"), transcript("XY", "r2", "a2")]
    batches = {
        "before": [audio(b""), *other],
        "after": [*other, audio(b"")],
        "alone": [audio(b"")],
    }
    ticks, _, _ = play(
        [audio(FRAME * 2), transcript("AB")],
        [transcript("CD")],
        batches[zero],
        [done("completed"), done("completed", "r2")],
        [],
    )
    state, frames = as_caller(ticks)
    assert frames[2].utterance_ids == (None if zero == "alone" else ["a2"])
    assert state.ticks[1].other_chunk.content == "BCD"
    assert history_text(state) == (["ABCD"] if zero == "alone" else ["ABCD XY"])


def test_empty_packet_does_not_retire_a_live_item_or_create_a_cut():
    ticks, _, cuts = play(
        [audio(FRAME), transcript("A")],
        [audio(b"", "r2", "a2"), speech(20)],
        [audio(b"", "r3", "a3"), speech(40)],
    )
    assert [(c["item_id"], c["audio_end_ms"]) for c in cuts] == [("a1", 20)]
    assert not ticks[2].was_truncated


@pytest.mark.parametrize("onset", [29, 30, 34])
@pytest.mark.parametrize("order", ["before", "same", "later"])
def test_cancel_cannot_erase_audio_before_onset(order, onset):
    media_end = parse_realtime_event(
        {"type": "response.output_audio.done", "item_id": "a1", "response_id": "r1"}
    )
    closing = [item_end("incomplete"), done()]
    batch = [media_end]
    if order == "before":
        batch.extend(closing)
    batch.append(turn("u1", onset))
    if order == "same":
        batch.extend(closing)
    ticks, _, cuts = play(
        [audio(FRAME + FRAME[:80]), transcript("ABC")],
        batch,
        closing if order == "later" else [],
        [audio(FRAME, response=None)],
    )
    played = min(onset, 30)
    assert sum(t.agent_audio_bytes for t in ticks) == played * 8
    assert sum(t.truncated_audio_bytes for t in ticks) == (50 - played) * 8
    assert history_text(as_caller(ticks)[0]) == ["ABC"]
    assert [c["audio_end_ms"] for c in cuts] == ([29] if onset < 30 else [])


def test_cancel_after_onset_still_drops_new_unheard_item():
    ticks, _, cuts = play(
        [audio(FRAME + FRAME[:80]), transcript("ABC")],
        [
            item_end("incomplete"),
            turn("u1", 30),
            done(),
            audio(b"B" * 80, "r2", "a2"),
            done(response="r2"),
            audio(b"C" * 80, "r3", "a3"),
        ],
        [],
    )
    assert ticks[1].agent_audio_data == FRAME[:80] + b"C" * 80
    assert ticks[1].truncated_audio_bytes == 80
    assert [(c["item_id"], c["audio_end_ms"]) for c in cuts] == [("a2", 0)]


def test_mixed_cut_retains_completed_prefix_from_cancelled_response():
    ticks, _, cuts = play(
        [audio(FRAME + FRAME[:40]), transcript("AB")],
        [
            item_end("incomplete"),
            done(),
            audio(b"B" * 160, "r2", "a2"),
            turn("u1", 30),
        ],
        [],
    )
    assert ticks[1].agent_audio_data == FRAME[:40] + b"B" * 40
    assert ticks[1].truncated_audio_bytes == 120
    assert [(c["item_id"], c["audio_end_ms"]) for c in cuts] == [("a2", 5)]


@pytest.mark.parametrize("repeat", [True, False])
@pytest.mark.parametrize("extra", [0, 80])
def test_onset_after_closed_queue_still_identifies_the_turn(repeat, extra):
    second = turn("u1", 30) if repeat else turn("u2", 35)
    ticks, _, cuts = play(
        [
            audio(FRAME + FRAME[:extra]),
            transcript("ABC"),
            item_end(),
            done("completed"),
        ],
        [
            turn("u1", 30),
            turn("u1", 32, stop=True),
            audio(b"B" * 160, "r2", "a2"),
            transcript("DEFG", "r2", "a2"),
            second,
            done("completed", "r2"),
        ],
        [],
    )
    kept = 160 if repeat else 120 - extra
    assert (
        b"".join(t.agent_audio_data for t in ticks)
        == b"A" * (160 + extra) + b"B" * kept
    )
    assert sum(t.truncated_audio_bytes for t in ticks) == 160 - kept
    assert [(c["item_id"], c["audio_end_ms"]) for c in cuts] == (
        [] if repeat else [("a2", kept // 8)]
    )


@pytest.mark.parametrize("delay", [0, 1, 3])
@pytest.mark.parametrize(
    "item,status,expected",
    [
        ("completed", "cancelled", "ABC"),
        ("incomplete", "cancelled", "AB"),
        ("completed", "completed", "ABC"),
        ("incomplete", "completed", "AB"),
        ("completed", "failed", "ABC"),
        ("completed", "incomplete", "ABC"),
        ("incomplete", "failed", "AB"),
        ("incomplete", "incomplete", "AB"),
    ],
)
def test_late_item_status_never_extends_past_a_timed_cut(delay, item, status, expected):
    # 30 ms actually played out of 40. CD arrives after playback stops.
    media_end = parse_realtime_event(
        {"type": "response.output_audio.done", "item_id": "a1", "response_id": "r1"}
    )
    terminal = [[media_end, transcript("CD"), item_end(item)]] + [
        [] for _ in range(delay)
    ]
    terminal[-1].append(done(status))
    ticks, _, cuts = play(
        [audio(FRAME * 2), transcript("AB")],
        [turn("u1", 30)],
        *terminal,
        [done(status), transcript("late"), audio(FRAME)],
        [],
    )
    assert b"".join(t.agent_audio_data for t in ticks) == FRAME + FRAME[:80]
    assert sum(t.truncated_audio_bytes for t in ticks) == 240
    assert [(c["item_id"], c["audio_end_ms"]) for c in cuts] == [("a1", 30)]
    assert history_text(as_caller(ticks[:2])[0]) == ["AB"]
    state, frames = as_caller(ticks)
    assert history_text(state) == [expected]
    assert history_text(as_caller(ticks[:3])[0]) == [expected]
    assert ticks[2].transcript_revisions == ({"a1": "BC"} if expected == "ABC" else {})
    assert not any(t.transcript_revisions for t in ticks[3:])
    assert not any(f.contains_speech or f.content for f in frames[2:])


@pytest.mark.parametrize("delay", [0, 1, 2])
def test_parent_cancellation_after_item_success_while_prefix_still_plays(delay):
    end = [[item_end(), speech(50)]] + [[] for _ in range(delay)]
    end[-1].append(done())
    ticks, _, cuts = play(
        [audio(FRAME * 3), transcript("ABC")], [transcript("DEF")], *end, []
    )
    assert [t.agent_audio_bytes for t in ticks[:3]] == [160, 160, 80]
    assert [c["audio_end_ms"] for c in cuts] == [50]
    assert history_text(as_caller(ticks)[0]) == ["ABCDE"]
    assert not any(t.transcript_revisions for t in ticks)


@pytest.mark.parametrize("snapshot", [False, True])
def test_response_does_not_complete_a_sibling_or_inject_output_text(snapshot):
    terminal = [item_end(), item_end("incomplete", item="a2"), done()]
    if snapshot:
        output = [
            {"id": "a1", "status": "completed", "content": [{"transcript": "NEVER"}]},
            {"id": "a2", "status": "incomplete"},
            {"id": "unheard", "status": "completed"},
        ]
        terminal = [
            parse_realtime_event(
                {
                    "type": "response.done",
                    "response": {"id": "r1", "status": "cancelled", "output": output},
                }
            )
        ]
    ticks, _, cuts = play(
        [
            audio(FRAME[:80]),
            transcript("A"),
            audio(FRAME[:80], item="a2"),
            transcript("X", item="a2"),
        ],
        [transcript("B"), transcript("Y", item="a2")],
        terminal,
        [],
    )
    assert not cuts
    assert ticks[2].transcript_revisions == {"a1": "AB"}
    assert history_text(as_caller(ticks)[0]) == ["AB X"]


@pytest.mark.parametrize(
    "terminal",
    [
        [done()],
        [done(), item_end()],
        [item_end(response="other"), done()],
        [item_end("incomplete"), item_end(), done()],
        [item_end("incomplete"), done("completed")],
    ],
)
def test_unrelated_or_post_cancellation_item_success_is_not_evidence(terminal):
    ticks, _, _ = play(
        [audio(FRAME * 2), transcript("AB")],
        [transcript("CD")],
        terminal,
        [item_end(), done("completed")],
        [],
    )
    assert not any(t.transcript_revisions for t in ticks)
    assert history_text(as_caller(ticks)[0]) == ["AB"]


@pytest.mark.parametrize(
    "explicit,snapshot,expected",
    [
        ("completed", "incomplete", "ABCD"),
        ("incomplete", "completed", "AB"),
        (None, "completed", "ABCD"),
        (None, "incomplete", "AB"),
        (None, "in_progress", "AB"),
    ],
)
def test_response_snapshot_only_fills_a_missing_item_status(
    explicit, snapshot, expected
):
    close = parse_realtime_event(
        {
            "type": "response.done",
            "response": {
                "id": "r1",
                "status": "cancelled",
                "output": [None, {"id": "a1", "status": snapshot}],
            },
        }
    )
    prefix = [item_end(explicit)] if explicit else []
    ticks, _, cuts = play(
        [audio(FRAME * 2), transcript("AB")],
        [transcript("CD")],
        [*prefix, close],
        [close],
    )
    assert not cuts
    assert history_text(as_caller(ticks)[0]) == [expected]
    assert not ticks[3].transcript_revisions


@pytest.mark.parametrize("played", [0, 20])
def test_successful_item_cannot_resurrect_unplayed_audio(played):
    first = [audio(FRAME * 2), transcript("AB")]
    stop = [transcript("CD"), item_end(), done()]
    batches = [first, stop] if played else [first + stop]
    ticks, _, cuts = play(*batches, [], [])
    assert [c["audio_end_ms"] for c in cuts] == [played]
    assert sum(t.agent_audio_bytes for t in ticks) == 8 * played
    assert sum(t.truncated_audio_bytes for t in ticks) == 8 * (40 - played)
    assert history_text(as_caller(ticks)[0]) == (["AB"] if played else [])


def test_cancelled_sibling_arriving_after_onset_does_not_share_the_protection():
    ticks, _, cuts = play(
        [audio(FRAME + FRAME[:80]), transcript("ABC")],
        [
            item_end(),
            turn("u1", 30),
            audio(b"B" * 80, item="a2"),
            transcript("XY", item="a2"),
            done(),
            audio(b"C" * 80, "r3", "a3"),
        ],
        [],
    )
    assert ticks[1].agent_audio_data == FRAME[:80] + b"C" * 80
    assert ticks[1].truncated_audio_bytes == 80
    assert [(c["item_id"], c["audio_end_ms"]) for c in cuts] == [("a2", 0)]


@pytest.mark.parametrize("other_id,kept", [("u1", 160), ("u2", 80)])
def test_retransmitted_onset_across_ticks_is_distinct_from_a_new_turn(other_id, kept):
    ticks, _, cuts = play(
        [turn("u1", 10), turn("u1", 14, stop=True)],
        [
            audio(b"B" * 160, "r2", "a2"),
            transcript("XY", "r2", "a2"),
            turn(other_id, 10 if other_id == "u1" else 30),
        ],
        [],
    )
    assert ticks[1].agent_audio_data == b"B" * kept
    assert [c["audio_end_ms"] for c in cuts] == ([] if other_id == "u1" else [10])
    assert ticks[1].vad_events == ["speech_started"]


@pytest.mark.parametrize("status", ["completed", "cancelled", "failed", "incomplete"])
@pytest.mark.parametrize("text_first", [True, False])
@pytest.mark.parametrize("split", [True, False])
def test_packets_after_cut_cannot_retime_the_unsettled_tail(status, text_first, split):
    # 20 ms AB, followed by 40 ms with no text yet. Only 50 ms plays.
    # The last 40 ms is entirely unheard. Move the batch boundary only
    # after the cut, leaving the ordered events and actual playback fixed.
    if text_first:
        moved = transcript("GH")
        last = [audio(FRAME * 2), transcript("IJ")]
    else:
        moved = audio(FRAME)
        last = [audio(FRAME), transcript("GHIJ")]
    first = [transcript("CDEF")]
    middle = [moved] if split else []
    if not split:
        first.append(moved)
    media_end = parse_realtime_event(
        {"type": "response.output_audio.done", "item_id": "a1", "response_id": "r1"}
    )
    ticks, _, cuts = play(
        [audio(FRAME), transcript("AB")],
        [audio(FRAME * 2)],
        [turn("u1", 50)],
        first,
        middle,
        [*last, media_end, item_end(), done(status)],
        [],
    )
    assert [c["audio_end_ms"] for c in cuts] == [50]
    assert sum(t.agent_audio_bytes for t in ticks) == 400
    assert sum(t.truncated_audio_bytes for t in ticks) == 400
    assert not any(t.transcript_revisions for t in ticks[:5])
    assert history_text(as_caller(ticks)[0]) == ["ABCDE"]
    assert not any(t.agent_audio_bytes or t.proportional_transcript for t in ticks[3:])


@pytest.mark.parametrize("move_to_next", [False, True])
@pytest.mark.parametrize("status", ["completed", "cancelled", "incomplete", "failed"])
@pytest.mark.parametrize("item", ["completed", "incomplete", None])
def test_first_transcript_after_onset_cannot_bind_to_a_partial_queue(
    item, status, move_to_next
):
    # 60 ms buffered, 30 ms played, 40 ms still to arrive. The first
    # text arrives after the onset, sometimes within that same batch.
    words = [transcript("ABCDEFGHIJ")]
    close = [item_end(item)] if item else []
    media_end = parse_realtime_event(
        {"type": "response.output_audio.done", "response_id": "r1", "item_id": "a1"}
    )
    ticks, _, cuts = play(
        [audio(FRAME * 3)],
        [turn("u1", 30)] + ([] if move_to_next else words),
        words if move_to_next else [],
        [audio(FRAME * 2), media_end, *close, done(status)],
        [],
    )
    assert [c["audio_end_ms"] for c in cuts] == [30]
    assert [t.agent_audio_bytes for t in ticks] == [160, 80, 0, 0, 0]
    assert sum(t.truncated_audio_bytes for t in ticks) == 560
    assert not any(t.proportional_transcript for t in ticks)
    assert not any(t.transcript_revisions for t in ticks[:3])
    confirmed = item == "completed" or (item is None and status == "completed")
    assert ticks[3].transcript_revisions == ({"a1": "ABC"} if confirmed else {})
    assert history_text(as_caller(ticks)[0]) == (["ABC"] if confirmed else [])


@pytest.mark.parametrize("status", ["failed", "incomplete", "cancelled", "completed"])
@pytest.mark.parametrize("item", ["incomplete", "completed"])
def test_partial_item_fallback_in_parent_snapshot(status, item):
    terminal = parse_realtime_event(
        {
            "type": "response.done",
            "response": {
                "id": "r1",
                "status": status,
                "output": [
                    {"id": "a1", "status": item, "content": [{"transcript": "NEVER"}]}
                ],
            },
        }
    )
    ticks, _, _ = play(
        [audio(FRAME * 2), transcript("AB")],
        [transcript("CD")],
        [terminal],
        [terminal],
        [],
    )
    assert history_text(as_caller(ticks)[0]) == (
        ["ABCD"] if item == "completed" else ["AB"]
    )
    assert not ticks[3].transcript_revisions


@pytest.mark.parametrize("same_batch", [False, True])
@pytest.mark.parametrize("packets", [1, 2, 4])
@pytest.mark.parametrize("parent", ["completed", "cancelled"])
def test_text_only_arrival_before_cut_can_describe_later_media(
    same_batch, packets, parent
):
    extra = audio(b"A" * (320 // packets))
    on_cut = [transcript("CDEFGHIJ"), turn("u1", 50)]
    end = parse_realtime_event(
        {"type": "response.output_audio.done", "item_id": "a1", "response_id": "r1"}
    )
    ticks, _, cuts = play(
        [audio(FRAME), transcript("AB")],
        [audio(FRAME * 2)],
        on_cut + ([extra] if same_batch else []),
        [] if same_batch else [extra],
        [*([extra] * (packets - 1)), end, item_end(), done(parent)],
        [],
    )
    assert history_text(as_caller(ticks[:4])[0]) == ["AB"]
    assert history_text(as_caller(ticks)[0]) == ["ABCDE"]
    assert [c["audio_end_ms"] for c in cuts] == [50]
    assert sum(t.agent_audio_bytes for t in ticks) == 400
    assert sum(t.truncated_audio_bytes for t in ticks) == 400


@pytest.mark.parametrize("played, count", [(27, 27), (28, 28), (29, 29)])
def test_exact_character_boundary_never_rounds_up_twice(played, count):
    text = "0123456789" * 5
    ticks, _, _ = play(
        [audio(b"A" * 400), transcript(text)],
        [speech(played), done()],
        [],
    )
    assert history_text(as_caller(ticks)[0]) == [text[:count]]
    assert "".join(t.proportional_transcript for t in ticks) == text[:count]


@pytest.mark.parametrize("status", ["completed", "incomplete", "failed", "cancelled"])
@pytest.mark.parametrize("stage", ["same_batch", "queued", "drained"])
@pytest.mark.parametrize("with_audio", [False, True])
def test_response_end_seals_an_item_even_without_item_status(status, stage, with_audio):
    # No output_item.done and no item in the response snapshot.
    original = FRAME if stage == "drained" else FRAME * 2
    closed = [audio(original), transcript("AB"), done(status)]
    late = [transcript("XY")]
    if with_audio:
        late.append(audio(b"B" * len(FRAME)))
    batches = [closed + late] if stage == "same_batch" else [closed, late]
    ticks, _, _ = play(*batches, [], [])
    expected = b"" if status == "cancelled" else original
    assert b"".join(t.agent_audio_data for t in ticks) == expected
    assert sum(t.truncated_audio_bytes for t in ticks) == (
        len(original) - len(expected) + (len(FRAME) if with_audio else 0)
    )
    assert history_text(as_caller(ticks)[0]) == (["AB"] if expected else [])
    assert not any(t.transcript_revisions for t in ticks)


def test_closed_response_rejects_new_items_but_not_replacement_audio():
    ticks, _, cuts = play(
        [done("completed")],
        [
            audio(FRAME, item="a2"),
            transcript("late", item="a2"),
            audio(b"B" * len(FRAME), "r2", "a3"),
            transcript("ok", "r2", "a3"),
        ],
        [],
    )
    assert b"".join(t.agent_audio_data for t in ticks) == b"B" * len(FRAME)
    assert sum(t.truncated_audio_bytes for t in ticks) == len(FRAME)
    assert history_text(as_caller(ticks)[0]) == ["ok"]
    assert not cuts


@pytest.mark.parametrize("closed", [False, True])
def test_concurrent_audio_gap_cannot_resume_after_a_different_response(closed):
    # A is between packets. B either finishes exactly at the onset or
    # is cut halfway through it. Neither case should let A resume.
    b = audio(b"B" * 80, "r2", "a2")
    stop = [done("completed", "r2"), speech(30)] if closed else [speech(25)]
    ticks, _, cuts = play(
        [audio(FRAME)], [b, *stop], [audio(FRAME), audio(b"C" * 160, "r3", "a3")], []
    )
    assert [t.agent_audio_data for t in ticks] == [
        FRAME,
        b"B" * (80 if closed else 40),
        b"C" * 160,
        b"",
    ]
    assert sorted((c["item_id"], c["audio_end_ms"]) for c in cuts) == (
        [("a1", 20)] if closed else [("a1", 20), ("a2", 5)]
    )


@pytest.mark.parametrize("status", ["completed", "incomplete"])
def test_terminal_item_without_audio_cannot_be_reopened(status):
    declared = parse_realtime_event(
        {
            "type": "response.content_part.added",
            "response_id": "r1",
            "item_id": "a1",
            "part": {"type": "audio"},
        }
    )
    ticks, _, cuts = play(
        [audio(b""), item_end(status)],
        [declared, audio(FRAME), transcript("late")],
        [speech(40), audio(FRAME, "r2", "a2")],
    )
    assert not cuts
    assert ticks[1].truncated_audio_bytes == len(FRAME)
    assert [t.agent_audio_data for t in ticks] == [b"", b"", FRAME]


@pytest.mark.parametrize("prior_span", [False, True])
@pytest.mark.parametrize("text_in_cut", [False, True])
def test_text_after_an_unpaired_playback_gap_cannot_reveal_future_media(
    prior_span, text_in_cut
):
    # Only the receive boundary moves. Text already in flight at the onset
    # describes both the previously received audio and the last unheard 40 ms.
    prefix = [[audio(FRAME), transcript("AB")]] if prior_span else []
    words = transcript("CDEFGHIJKL" if prior_span else "ABCDEFGHIJ")
    onset = 70 if prior_span else 50
    end = parse_realtime_event(
        {"type": "response.output_audio.done", "item_id": "a1", "response_id": "r1"}
    )
    ticks, _, cuts = play(
        *prefix,
        [audio(FRAME * 3)],
        [] if text_in_cut else [words],
        ([words] if text_in_cut else []) + [turn("u1", onset)],
        [audio(FRAME * 2), end, item_end(), done("completed")],
        [],
    )
    assert [c["audio_end_ms"] for c in cuts] == [onset]
    assert sum(t.agent_audio_bytes for t in ticks) == 8 * onset
    assert sum(t.truncated_audio_bytes for t in ticks) == 400
    assert history_text(as_caller(ticks[:-2])[0]) == (["AB"] if prior_span else [])
    assert history_text(as_caller(ticks)[0]) == ["ABCDEFG" if prior_span else "ABCDE"]


@pytest.mark.parametrize("text_in_cut", [False, True])
def test_unpaired_audio_can_wait_behind_a_different_item(text_in_cut):
    words = transcript("ABCDEFGHIJ")
    ticks, _, cuts = play(
        [
            audio(FRAME, "r0", "a0"),
            transcript("Z", "r0", "a0"),
            done("completed", "r0"),
            audio(FRAME * 3),
        ],
        [] if text_in_cut else [words],
        ([words] if text_in_cut else []) + [speech(50)],
        [audio(FRAME * 2), item_end(), done("completed")],
    )
    assert [(m["item_id"], m["audio_end_ms"]) for m in cuts] == [("a1", 30)]
    # Check each item's actual contribution, independently of how the
    # caller renders the separator between distinct items.
    assert ticks[-1].transcript_revisions == {"a1": "ABC"}
    caller, _ = as_caller(ticks)
    assert [
        (t.other_chunk.utterance_ids, t.other_chunk.content or "")
        for t in caller.ticks
        if t.other_chunk and t.other_chunk.contains_speech
    ] == [(["a0"], "Z"), (["a1"], ""), (["a1"], "ABC")]
    # Compare with the same 30 ms of audio and the same text placement,
    # but no interruption or unheard suffix.
    control, _, _ = play(
        [
            audio(FRAME, "r0", "a0"),
            transcript("Z", "r0", "a0"),
            done("completed", "r0"),
            audio(FRAME + FRAME[:80]),
        ],
        [],
        [transcript("ABC"), item_end(), done("completed")],
        [],
    )
    assert history_text(caller) == history_text(as_caller(control)[0]) == ["Z ABC"]


@pytest.mark.parametrize("reconnect", [False, True])
def test_failed_truncate_preserves_sent_audio_clock_only_in_current_session(reconnect):
    provider = OpenAIRealtimeProvider(api_key="test-only")
    provider.ws = AsyncMock(state=State.OPEN)
    provider.ws.recv.return_value = '{"type":"session.updated"}'
    # The first tick's input was already sent when the truncate failed.
    # In either session, interrupt the replacement 10 ms into its first tick.
    origin = 0 if reconnect else TICK_MS
    provider.receive_events_for_duration = AsyncMock(
        side_effect=[
            [audio(FRAME), done()],
            [
                audio(FRAME * 2, "r2", "a2"),
                transcript("ABCD", "r2", "a2"),
                speech(origin + 10),
            ],
            [],
        ]
    )
    provider.truncate_item = AsyncMock(side_effect=[OSError("send failed"), None])
    adapter = DiscreteTimeOpenAIAdapter(
        TICK_MS, provider=provider, send_audio_instant=True
    )
    try:
        adapter.connect("Test", [])
        with pytest.raises(OSError, match="send failed"):
            adapter.run_tick(FRAME)
        if reconnect:
            adapter.disconnect()
            adapter.connect("Test", [])
        tick = adapter.run_tick(FRAME)
        following = adapter.run_tick(FRAME)
    finally:
        adapter.disconnect()
    assert tick.cumulative_user_audio_at_tick_start_ms == origin
    assert tick.agent_audio_data == FRAME[:80]
    assert tick.proportional_transcript == "A"
    assert provider.truncate_item.await_args.kwargs == {
        "item_id": "a2",
        "content_index": 0,
        "audio_end_ms": 10,
    }
    assert following.cumulative_user_audio_at_tick_start_ms == origin + TICK_MS


@pytest.mark.parametrize("second", ["completed", "cancelled"])
@pytest.mark.parametrize("same_tick", [True, False])
def test_repeated_response_end_cannot_charge_again_or_drop_playback(second, same_tick):
    first = [
        audio(FRAME * 3),
        transcript("ABC"),
        done("completed", usage={"output_tokens": 9}),
    ]
    again = [done(second, usage={"output_tokens": 9})]
    ticks, _, cuts = play(
        first + (again if same_tick else []), [] if same_tick else again, []
    )
    assert [t.agent_audio_bytes for t in ticks] == [160, 160, 160]
    assert [r.output_tokens for t in ticks for r in t.usage_records] == [9]
    assert history_text(as_caller(ticks)[0]) == ["ABC"]
    assert not cuts


def test_item_declaration_scopes_deltas_and_rejects_conflicting_owners():
    added = parse_realtime_event(
        {
            "type": "response.output_item.added",
            "response_id": "r1",
            "item": {"id": "a1", "type": "message", "role": "assistant"},
        }
    )
    ticks, _, cuts = play(
        [added, audio(FRAME * 3, response=None), transcript("ABC", response=None)],
        [
            transcript("wrong", "r2"),
            audio(FRAME, "r2"),
            done(),
            audio(b"B" * 160, "r2", "a2"),
            transcript("ok", "r2", "a2"),
        ],
        [],
    )
    assert [t.agent_audio_data for t in ticks] == [FRAME, b"B" * 160, b""]
    assert [t.proportional_transcript for t in ticks] == ["A", "ok", ""]
    assert ticks[1].truncated_audio_bytes == 3 * len(FRAME)
    assert [(c["item_id"], c["audio_end_ms"]) for c in cuts] == [("a1", 20)]


@pytest.mark.parametrize("owner,late", [("r2", False), ("r1", True)])
def test_media_end_cannot_change_another_or_already_closed_item(owner, late):
    end = parse_realtime_event(
        {"type": "response.output_audio.done", "item_id": "a1", "response_id": owner}
    )
    ticks, _, _ = play(
        [audio(FRAME * 2), transcript("AB")],
        [transcript("CD"), speech(30)],
        ([] if late else [end]) + [item_end(), done("completed")],
        [end] if late else [],
    )
    assert history_text(as_caller(ticks)[0]) == ["AB"]
    assert not any(t.transcript_revisions for t in ticks)


def test_closed_audio_can_still_receive_transcript_but_no_more_sound():
    end = parse_realtime_event(
        {"type": "response.output_audio.done", "item_id": "a1", "response_id": "r1"}
    )
    ticks, _, cuts = play(
        [audio(FRAME), end],
        [audio(FRAME), transcript("AB"), item_end(), done("completed")],
        [],
    )
    assert [t.agent_audio_data for t in ticks] == [FRAME, b"", b""]
    assert ticks[1].truncated_audio_bytes == len(FRAME)
    assert history_text(as_caller(ticks)[0]) == ["AB"]
    assert not cuts
