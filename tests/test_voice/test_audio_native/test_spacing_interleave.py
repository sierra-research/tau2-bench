"""Spacing follows the final text owner when an item returns within a tick."""

import pytest

from .test_openai_interruptions import (
    as_caller,
    audio,
    done,
    history_text,
    play,
    transcript,
)


@pytest.mark.parametrize("silent_first", [False, True])
@pytest.mark.parametrize("late_middle", [False, True])
def test_shared_frame_reports_last_text_owner_after_a_return(silent_first, late_middle):
    # a,b,a followed by a. Physical IDs end in b, visible text ends in a.
    initial = [
        audio((b"\xff" if silent_first else b"A") * 40, "ra", "a"),
        audio(b"B" * 80, "rb", "b"),
        audio(b"C" * 40, "ra", "a"),
        transcript("3" if silent_first else "13", "ra", "a"),
    ]
    later = [audio(b"D" * 160, "ra", "a"), transcript("4", "ra", "a")]
    (later if late_middle else initial).append(transcript("2", "rb", "b"))
    later.extend([done("completed", "ra"), done("completed", "rb")])
    ticks, _, _ = play(initial, later)
    caller, _ = as_caller(ticks)
    assert history_text(caller) == ["2 34" if silent_first else "1 2 34"]
