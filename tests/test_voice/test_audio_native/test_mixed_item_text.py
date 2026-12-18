"""The live adapter must record the source of text on a shared tick."""

import base64
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from websockets.protocol import State

from tau2.agent.base.streaming import StreamingState
from tau2.agent.discrete_time_audio_native_agent import DiscreteTimeAudioNativeAgent
from tau2.data_model.message import AssistantMessage, Tick
from tau2.utils.transcript.linearization import apply_transcript_revisions
from tau2.utils.transcript.views import (
    build_agent_turns,
    extract_spoken_turns,
    speech_messages,
)
from tau2.voice.audio_native.openai import (
    DiscreteTimeOpenAIAdapter,
    OpenAIRealtimeProvider,
    parse_realtime_event,
)


def item(number, ms, text):
    fields = {"item_id": f"a{number}", "response_id": f"r{number}"}
    return [
        parse_realtime_event(
            dict(
                type="response.output_audio.delta",
                delta=base64.b64encode(bytes([number]) * ms * 8).decode(),
                **fields,
            )
        ),
        parse_realtime_event(
            dict(type="response.output_audio_transcript.delta", delta=text, **fields)
        ),
    ]


def delayed_text_with_media_end(events):
    delta = events.pop()
    return [
        delta,
        parse_realtime_event(
            {
                "type": "response.output_audio.done",
                "response_id": delta.response_id,
                "item_id": delta.item_id,
            }
        ),
    ]


def play(batches):
    provider = OpenAIRealtimeProvider(api_key="offline")
    provider.ws = AsyncMock(state=State.OPEN)
    provider.ws.recv.return_value = '{"type":"session.updated"}'
    provider.receive_events_for_duration = AsyncMock(side_effect=batches)
    adapter = DiscreteTimeOpenAIAdapter(20, provider=provider, send_audio_instant=True)
    agent = DiscreteTimeAudioNativeAgent(
        [], "test", adapter=adapter, tick_duration_ms=20
    )
    caller = StreamingState()
    try:
        state = agent.get_init_state()
        frames = []
        for i in range(len(batches)):
            msg, state = agent.get_next_chunk(state)
            frames.append(msg)
            caller.update_input_turn_taking_buffer(msg)
            caller.record_tick(i, "t", None, msg)
        return frames, caller
    finally:
        adapter.disconnect()


@pytest.mark.parametrize("empty_middle", [False, True])
def test_early_first_number_does_not_swallow_the_second(empty_middle):
    second = item(2, 30 if empty_middle else 10, "20")
    batches = [item(1, 30, "50"), second]
    if empty_middle:
        batches.append(delayed_text_with_media_end(second))
    frames, caller = play(batches)
    assert caller.get_linearized_messages()[0].content == "50 20"
    saved = [
        Tick(tick_id=i, timestamp="t", agent_chunk=f) for i, f in enumerate(frames)
    ]
    assert [m.content for m in speech_messages(saved) if m.content] == ["50 20"]
    middle = frames[1]
    assert middle.utterance_ids == ["a1", "a2"]
    assert middle.get_audio_bytes() == bytes([1]) * 80 + bytes([2]) * 80
    assert middle.raw_data["transcript_parts"] == {
        "a1": "",
        "a2": "" if empty_middle else "20",
    }
    if empty_middle:
        assert middle.contains_speech and not middle.content
        assert frames[2].content == "20"


@pytest.mark.parametrize("first_late", [False, True])
@pytest.mark.parametrize("second_late", [False, True])
def test_leading_space_survives_shared_tick(first_late, second_late):
    first, second = item(1, 30, "50"), item(2, 30, " 20")
    middle = delayed_text_with_media_end(first) if first_late else []
    last = delayed_text_with_media_end(second) if second_late else []
    frames, caller = play([first, middle + second, last])
    assert caller.get_linearized_messages()[0].content == "50 20"
    assert AssistantMessage.merge_chunks(frames).content == "50 20"
    if first_late and not second_late:
        assert frames[1].content == "50 "
        assert frames[1].raw_data["transcript_parts"] == {"a1": "50", "a2": " "}


@pytest.mark.parametrize(
    "left,right,expected",
    [
        ("50", " 20", "50 20"),
        ("50 ", "20", "50 20"),
        ("50 ", " 20", "50  20"),
        ("50", "	20", "50	20"),
        ("50", "20", "50 20"),
    ],
)
def test_initial_playback_preserves_item_whitespace(left, right, expected):
    first = item(1, 10, left)
    audio, text = item(2, 10, right)
    done = parse_realtime_event(
        dict(type="response.done", response={"id": "r2", "status": "completed"})
    )
    immediate, _ = play([first + [audio, text, done]])
    assert immediate[0].content == expected
    saved = Tick.model_validate_json(
        Tick(tick_id=0, timestamp="t", agent_chunk=immediate[0]).model_dump_json()
    )
    assert saved.agent_chunk.raw_data["transcript_parts"] == {"a1": left, "a2": right}
    assert [m.content for m in speech_messages([saved])] == [expected]
    for view in (build_agent_turns, extract_spoken_turns):
        assert [m.text for m in view(SimpleNamespace(ticks=[saved]))] == [expected]


@pytest.mark.parametrize(
    "left,right,expected",
    [
        ("50", " 20", "50 20"),
        ("50 ", "20", "50 20"),
        ("50 ", " 20", "50  20"),
        ("50", "\t20", "50\t20"),
        ("50", "20", "50 20"),
    ],
)
def test_delayed_shared_frame_keeps_authored_whitespace(left, right, expected):
    audio, text = item(2, 10, right)
    end = parse_realtime_event(
        {"type": "response.done", "response": {"id": "r2", "status": "completed"}}
    )
    frames, caller = play([item(1, 10, left) + [audio], [text, end]])
    assert frames[0].content == left
    assert not frames[1].contains_speech
    assert frames[1].raw_data["transcript_revisions"] == {"a2": right}
    assert caller.get_linearized_messages()[0].content == expected
    ticks = [Tick(tick_id=0, timestamp="t", agent_chunk=frames[0])]
    apply_transcript_revisions(ticks, frames[1], "agent_chunk")
    saved = Tick.model_validate_json(ticks[0].model_dump_json())
    assert saved.agent_chunk.content == expected
    assert saved.agent_chunk.raw_data["transcript_parts"] == {"a1": left, "a2": right}
    assert [m.content for m in speech_messages([saved])] == [expected]
    for view in (build_agent_turns, extract_spoken_turns):
        assert [m.text for m in view(SimpleNamespace(ticks=[saved]))] == [expected]


@pytest.mark.parametrize(
    "late_left,late_right,right,before,after_left,after_right",
    [
        (False, True, "20", "50", "50", "50 20"),
        (False, True, " 20", "50", "50", "50 20"),
        (True, False, " 20", " 20", "50 20", " 20"),
        (True, True, " 20", "", "50", " 20"),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_confirmations_repair_only_their_own_played_item(
    late_left, late_right, right, before, after_left, after_right, reverse
):
    first, second = item(1, 30, "50"), item(2, 30, right)
    middle = [first.pop()] if late_left else []
    last = [second.pop()] if late_right else []
    order = (2, 1) if reverse else (1, 2)
    ends = [
        [
            parse_realtime_event(
                {
                    "type": "response.done",
                    "response": {"id": f"r{n}", "status": "completed"},
                }
            )
        ]
        for n in order
    ]
    frames, caller = play([first, middle + second, last, *ends])
    assert caller.get_linearized_messages()[0].content == "50 20"
    assert [len(f.get_audio_bytes()) for f in frames[:3]] == [160] * 3
    assert all(not f.contains_speech and not f.content for f in frames[3:])

    # Replay the original frames once. Observe both consumers before
    # confirmation, after just one response closes, and after both close.
    state = StreamingState()
    ticks = []
    expected = {2: before, 3: after_right if reverse else after_left, 4: "50 20"}
    for n, frame in enumerate(frames):
        state.update_input_turn_taking_buffer(frame)
        state.record_tick(n, "t", None, frame)
        apply_transcript_revisions(ticks, frame, "agent_chunk")
        ticks.append(Tick(tick_id=n, timestamp="t", agent_chunk=frame))
        if n in expected:
            assert state.get_linearized_messages()[0].content == expected[n]
            assert [m.content for m in speech_messages(ticks) if m.content] == (
                [expected[n]] if expected[n] else []
            )
