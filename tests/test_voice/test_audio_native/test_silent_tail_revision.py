"""An inactive media frame has no transcript replacement slot in history."""

import pytest

from .test_openai_interruptions import (
    FRAME,
    as_caller,
    audio,
    done,
    history_text,
    item_end,
    play,
    transcript,
)


@pytest.mark.parametrize("tail", [b"\x7f", b"\xff"])
@pytest.mark.parametrize("late", [False, True])
def test_one_byte_boundary_preserves_the_confirmed_prefix(tail, late):
    # Only the receive boundary moves. Activity can depend on the provider.
    events = [audio(FRAME[:-1]), transcript("B"), audio(tail)]
    split = 2 if late else 3
    ticks, _, _ = play(
        [audio(FRAME), transcript("A")],
        events[:split],
        events[split:],
        [transcript("C"), done("completed")],
        [],
    )
    state, frames = as_caller(ticks)
    assert history_text(state) == ["ABC"]
    assert all(not m.content for m in frames[3:])
    assert b"".join(m.get_audio_bytes() for m in frames[:3]) == (
        FRAME
        + FRAME[:-1]
        + (b"\x7f" + tail if late else tail + b"\x7f")
        + b"\x7f" * 159
    )


@pytest.mark.parametrize("suffix", ["", "CD"])
@pytest.mark.parametrize("same_tick", [False, True])
def test_only_active_fragments_receive_confirmed_text(suffix, same_tick):
    tail = [audio(b"\x7f\xff" * 160)]
    if suffix:
        tail.append(transcript(suffix))
    close = [transcript("EF"), item_end()]
    ticks, _, _ = play(
        [audio(FRAME), transcript("A")],
        [audio(FRAME), transcript("B")],
        tail,
        close if same_tick else [],
        [] if same_tick else close,
        [done()],
    )
    # The adapter has consumed both media frames. Only the active one
    # preceding them has an entry in the participant's history.
    ticks[2].contains_speech = ticks[3].contains_speech = False
    state, frames = as_caller(ticks)
    assert [m.contains_speech for m in frames] == [
        True,
        True,
        False,
        False,
        False,
        False,
    ]
    assert [t.agent_audio_bytes for t in ticks] == [160, 160, 160, 160, 0, 0]
    assert history_text(state) == ["AB" + suffix + "EF"]
    assert state.ticks[1].other_chunk.content == "B" + suffix + "EF"
    assert not any(m.content for m in frames[2:])
    assert not ticks[-1].transcript_revisions


def test_inactive_tail_cannot_confirm_an_incomplete_item():
    ticks, _, _ = play(
        [audio(FRAME), transcript("A")],
        [audio(FRAME), transcript("B")],
        [audio(b"\xff" * 160), transcript("CD")],
        [item_end("incomplete"), done("completed")],
        [],
    )
    ticks[2].contains_speech = False
    assert history_text(as_caller(ticks)[0]) == ["AB"]
    assert not any(t.transcript_revisions for t in ticks)


def test_inactive_media_cannot_create_a_revision_target():
    ticks, _, _ = play(
        [audio(FRAME)],
        [transcript("ghost"), done("completed")],
    )
    ticks[0].contains_speech = False
    state, frames = as_caller(ticks)
    assert not history_text(state)
    assert not ticks[1].transcript_revisions
    assert not frames[1].raw_data.get("transcript_revisions")


def test_pending_text_follows_its_item_and_replay_is_stable():
    ticks, _, _ = play(
        [audio(FRAME), transcript("A")],
        [audio(FRAME), transcript("B")],
        [audio(FRAME, item="z"), transcript("X", item="z")],
        [audio(FRAME), transcript("C")],
    )
    ticks[1].contains_speech = False
    for _ in range(2):
        _, frames = as_caller(ticks)
        assert [m.content for m in frames] == ["A", None, "X", "BC"]
    assert ticks[1].proportional_transcript == "B"
