"""Item evidence qualifies text without remapping time to a count of nonzero samples."""

import pytest

from tau2.data_model.audio import AudioFormat

from .test_openai_interruptions import (
    as_caller,
    audio,
    done,
    history_text,
    play,
    speech,
    transcript,
)


@pytest.mark.parametrize(
    "encoding, rate, quiet, signal",
    [
        ("ulaw", 8000, b"\xff", b"A"),
        ("alaw", 8000, b"\xd5", b"A"),
        ("pcm_s16le", 24000, b"\x00\x00", b"\x00\x01"),
    ],
)
def test_sparse_unplayed_audio_cannot_accelerate_the_first_span(
    encoding, rate, quiet, signal
):
    # The final sample makes this an internal pause, not trailing silence.
    fmt = AudioFormat(encoding=encoding, sample_rate=rate)
    n = rate // 50
    packet = signal * n + quiet * (n - 1) + signal
    ts, _, cuts = play(
        [audio(packet[:1]), audio(packet[1:]), transcript("ABCDEFGHIJ")],
        [speech(20), done()],
        audio_format=fmt,
    )
    assert [c["audio_end_ms"] for c in cuts] == [20]
    assert ts[0].agent_audio_data == signal * n
    assert ts[0].proportional_transcript == "ABCDE"


@pytest.mark.parametrize("status", ["completed", "cancelled"])
def test_signal_ends_before_an_internal_pause(status):
    # A new marker is not due merely because the tick reached the pause.
    packet = b"A" * 160 + b"\xff" * 160 + b"B" * 160
    ts, _, cuts = play(
        [audio(packet), transcript("ABC")], [], [speech(40), done(status)]
    )
    assert [c["audio_end_ms"] for c in cuts] == [40]
    assert history_text(as_caller(ts)[0]) == ["A"]


@pytest.mark.parametrize("close", [0, 1, 2])
def test_late_suffix_on_silent_tail_preserves_character_order(close):
    batches = [[audio(b"A" * 160 + b"\xff" * 160)], [], []]
    batches[close] += [transcript("ABCD"), done("completed")]
    ts, _, _ = play(*batches)
    state, frames = as_caller(ts)
    assert state.ticks[0].other_chunk.content == "ABCD"
    assert history_text(state) == ["ABCD"]
    assert not frames[1].content


def test_silent_prefix_of_next_span_does_not_stretch_previous_one():
    ts, _, _ = play(
        [audio(b"A" * 320), transcript("AB")],
        [audio(b"\xff" * 160 + b"B" * 320), transcript("CD"), done("completed")],
        [],
        [],
        [],
    )
    assert [t.proportional_transcript for t in ts] == ["A", "B", "", "C", "D"]


@pytest.mark.parametrize("cut_ms", [0, 10])
def test_mid_packet_leading_silence_cannot_release_past_signal(cut_ms):
    ts, _, _ = play(
        [audio(b"A" * 160), transcript("A")],
        [audio(b"\xff" * 80 + b"B" * 160), transcript("BC"), speech(20 + cut_ms)],
        [done("completed")],
    )
    assert history_text(as_caller(ts)[0]) == ["A"]


def test_completion_can_close_a_fully_heard_span_before_an_unplayed_one():
    ts, _, _ = play(
        [audio(b"A" * 160 + b"\xff" * 160), transcript("AB")],
        [audio(b"B" * 160), transcript("C")],
        [speech(40), done("completed")],
    )
    state, _ = as_caller(ts)
    assert history_text(state) == ["AB"]


@pytest.mark.parametrize("with_other", [False, True])
@pytest.mark.parametrize("sample, expected", [(b"\x01\x00", 0), (b"\x00\x01", 1)])
def test_pcm_split_across_ticks_belongs_to_the_nonzero_half(
    sample, expected, with_other
):
    from tau2.agent.base.streaming import StreamingState
    from tau2.agent.discrete_time_audio_native_agent import DiscreteTimeAudioNativeAgent

    fmt = AudioFormat(encoding="pcm_s16le", sample_rate=24000)
    other = (
        [
            audio(b"\x10\x10" * 120, response="r2", item="a2"),
            transcript("Y", response="r2", item="a2"),
        ]
        if with_other
        else []
    )
    ts, _, _ = play(
        [audio(sample[:1]), transcript("X")],
        [audio(sample[1:]), done("completed"), *other],
        audio_format=fmt,
    )
    agent = DiscreteTimeAudioNativeAgent(
        [], "Test", tick_duration_ms=20, audio_format=fmt
    )
    state = StreamingState()
    for i, tick in enumerate(ts):
        msg = agent._create_response(tick, [])
        state.update_input_turn_taking_buffer(msg)
        state.record_tick(
            i, "t", None, msg if msg.contains_speech or msg.content else None
        )
    shown = [
        (t.other_chunk.content or "") if t.other_chunk else "" for t in state.ticks
    ]
    assert [i for i, s in enumerate(shown) if "X" in s] == [expected]
    assert [i for i, s in enumerate(shown) if "Y" in s] == ([1] if with_other else [])


@pytest.mark.parametrize("cut", [20, 30])
def test_late_confirmation_when_only_the_silent_tail_was_cut(cut):
    ts, _, cuts = play(
        [audio(b"A" * 160)],
        [audio(b"\xff" * 160), speech(cut)],
        [transcript("好的"), done("completed")],
    )
    assert [c["audio_end_ms"] for c in cuts] == [cut]
    assert history_text(as_caller(ts)[0]) == ["好的"]
