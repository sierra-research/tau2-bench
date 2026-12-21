"""A shared frame keeps playback order even when an item returns."""

import pytest

from tau2.data_model.message import AssistantMessage, Tick
from tau2.utils.transcript.linearization import apply_transcript_revisions
from tau2.utils.transcript.views import speech_messages

from .test_openai_interruptions import (
    as_caller,
    audio,
    done,
    history_text,
    play,
    speech,
    transcript,
)


@pytest.mark.parametrize("silent_first", [False, True])
@pytest.mark.parametrize("late", ["none", "middle", "both"])
def test_interleaved_items_follow_audible_order(silent_first, late):
    # A-B-A has two equal A runs. In B(silence)-A-B, B first speaks last.
    outer, middle = ("b", "a") if silent_first else ("a", "b")
    first = (b"\xff\x7f" if silent_first else b"AA") * 20
    media = [
        audio(first, "r1", outer),
        audio(b"B" * 80, "r2", middle),
        audio(b"C" * 40, "r1", outer),
    ]
    words = [
        transcript("3" if silent_first else "13", "r1", outer),
        transcript("2", "r2", middle),
    ]
    split = {"none": 2, "middle": 1, "both": 0}[late]
    ticks, _, _ = play(
        media + words[:split],
        words[split:] + [done("completed", "r1"), done("completed", "r2")],
    )
    caller, frames = as_caller(ticks)
    assert frames[0].utterance_ids == [outer, middle]
    assert frames[0].get_audio_bytes() == first + b"B" * 80 + b"C" * 40
    expected = "23" if silent_first else "123"
    assert "".join(history_text(caller)).replace(" ", "") == expected

    # Persist the original uncorrected frame, then replay the late update.
    saved = []
    for i, frame in enumerate(frames):
        tick = Tick(tick_id=i, timestamp="t", agent_chunk=frame)
        restored = Tick.model_validate_json(tick.model_dump_json())
        apply_transcript_revisions(saved, restored.agent_chunk, "agent_chunk")
        saved.append(restored)
    assert (
        "".join(m.content or "" for m in speech_messages(saved)).replace(" ", "")
        == expected
    )
    if late == "both":
        assert not frames[0].content


def test_legacy_frame_without_audibility_metadata_keeps_item_order():
    old = AssistantMessage(
        role="assistant",
        contains_speech=True,
        utterance_ids=["b", "a"],
        content="1",
        raw_data={"transcript_parts": {"a": "", "b": "1"}},
    )
    saved = [Tick(tick_id=0, timestamp="t", agent_chunk=old)]
    correction = AssistantMessage(
        role="assistant", raw_data={"transcript_revisions": {"a": "2"}}
    )
    apply_transcript_revisions(saved, correction, "agent_chunk")
    assert saved[0].agent_chunk.content == "1 2"
    assert old.content == "1"


@pytest.mark.parametrize("offset", [None, 20, 21, 30])
@pytest.mark.parametrize("buffered", [False, True])
@pytest.mark.parametrize("resumed", [False, True])
def test_interleaved_revision_during_silence(offset, buffered, resumed):
    first = [
        audio(b"A" * 40, "ra", "a"),
        audio(b"B" * 80, "rb", "b"),
        audio(b"A" * 40, "ra", "a"),
        transcript("2", "rb", "b"),
        done("completed", "rb"),
    ]
    second = []
    tail = b"\xff" * 160 + (b"D" * 80 if resumed else b"")
    (first if buffered else second).append(audio(tail, "ra", "a"))
    if offset is not None:
        second.append(speech(offset))
    text = "13456789" if resumed else "13"
    second.extend([transcript(text, "ra", "a"), done("completed", "ra")])
    ticks, _, _ = play(first, second, [])
    caller, frames = as_caller(ticks)
    assert caller.ticks[0].other_chunk.content == "1 2 3"
    assert frames[0].content == "2"
    assert not frames[1].content
    expected = "123456789" if resumed and offset is None else "123"
    assert "".join(history_text(caller)).replace(" ", "") == expected


@pytest.mark.parametrize("late_middle", [False, True])
def test_empty_middle_run_does_not_split_one_item(late_middle):
    first = [
        audio(b"A" * 40, "ra", "a"),
        audio(b"B" * 80, "rb", "b"),
        audio(b"A" * 40, "ra", "a"),
        transcript("1234", "ra", "a"),
        done("completed", "ra"),
    ]
    later = [transcript("X", "rb", "b")] if late_middle else []
    ticks, _, _ = play(first, later + [done("completed", "rb")])
    caller, frames = as_caller(ticks)
    assert ticks[0].proportional_transcript == "1234"
    assert frames[0].content == "1234"
    assert history_text(caller) == ["12 X 34" if late_middle else "1234"]


@pytest.mark.parametrize("suffix", ["", "Z"])
def test_pending_text_shifts_live_and_revised_run_boundaries(suffix):
    # The first 160 bytes carry no text yet. On the silent tick the tracker
    # releases 4/10 characters. In the next tick X falls at byte 360 of 400.
    first = [audio(b"A" * 160, "ra", "a")]
    second = [
        audio(b"\xff" * 160, "ra", "a"),
        audio(b"A" * 40, "ra", "a"),
        audio(b"B" * 80, "rb", "b"),
        audio(b"A" * 40, "ra", "a"),
        transcript("0123456789", "ra", "a"),
        transcript("X", "rb", "b"),
        done("completed", "rb"),
    ]
    last = [transcript(suffix, "ra", "a")] if suffix else []
    ticks, _, _ = play(first, second, [], last + [done("completed", "ra")])
    for _ in range(2):
        caller, frames = as_caller(ticks)
        assert not frames[1].content
        assert frames[2].content == "012345678 X 9"
        assert ticks[2].transcript_splits == {"a": [5]}
        assert frames[2].raw_data["transcript_splits"] == {"a": [9]}
        assert history_text(caller) == ["012345678 X 9" + suffix]
        if suffix:
            assert frames[3].raw_data["transcript_revision_splits"] == {"a": [9]}
            tick = Tick(tick_id=2, timestamp="t", agent_chunk=frames[2])
            saved = [Tick.model_validate_json(tick.model_dump_json())]
            apply_transcript_revisions(saved, frames[3], "agent_chunk")
            assert saved[0].agent_chunk.content == "012345678 X 9Z"
