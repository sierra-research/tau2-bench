"""Evidence must belong to the item, not to the whole media tick."""

import pytest

from tau2.data_model.audio import AudioFormat
from tau2.voice.audio_native.openai import parse_realtime_event

from .test_openai_interruptions import (
    as_caller,
    audio,
    done,
    history_text,
    item_end,
    play,
    speech,
    transcript,
)


def by_item(helper, value, key):
    return helper(value, item=key, response="r" + key)


def audio_end(key):
    return parse_realtime_event(
        dict(type="response.output_audio.done", response_id="r" + key, item_id=key)
    )


@pytest.mark.parametrize("tick_ms", [100, 200])
@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("quiet", [b"\x7f", b"\xff", b"\x7f\xff"])
@pytest.mark.parametrize("completed", [False, True])
def test_shared_inaudible_item_has_no_caller_text(tick_ms, early, quiet, completed):
    a = [
        by_item(audio, b"A" * 800, "a"),
        by_item(transcript, "好", "a"),
        audio_end("a"),
        done("completed", response="ra"),
    ]
    b = [by_item(audio, (quiet * 800)[:800], "b")]
    word = by_item(transcript, "退款成功", "b")
    if early:
        b.append(word)
    rest = [speech(200), by_item(audio, b"B" * 3200, "b")]
    if not early:
        rest.append(word)
    rest.append(done("completed" if completed else "cancelled", response="rb"))
    batches = [a + b, rest] if tick_ms == 200 else [a, b, rest, []]
    ticks, _, cuts = play(*batches, tick_ms=tick_ms)
    media = b"".join(t.get_played_agent_audio() for t in ticks)
    assert media == b"A" * 800 + (quiet * 800)[:800] + b"\x7f" * 1600
    assert [(c["item_id"], c["audio_end_ms"]) for c in cuts] == [("b", 100)]
    state, frames = as_caller(ticks)
    assert history_text(state) == ["好"]
    assert not any("退款" in (f.content or "") for f in frames)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("cut", [False, True])
def test_mid_item_silence_cannot_release_the_next_phrase(split, cut):
    # "好" is already paired. A delta for future speech arrives during the gap.
    # Changing only whether gap+voice share one provider packet can't reveal it.
    first = [audio(b"A" * 800), transcript("好")]
    gap = b"\xff\x7f" * 400
    after = [audio(gap), audio(b"B" * 800)] if split else [audio(gap + b"B" * 800)]
    second = after + [transcript("退款成功")]
    third = [speech(200)] if cut else []
    fourth = [done("completed")]
    ticks, _, cuts = play(first, second, third, fourth, tick_ms=100)
    state, frames = as_caller(ticks)
    assert frames[0].content == "好" and not frames[1].content
    assert frames[1].get_audio_bytes() == gap
    if cut:
        assert [c["audio_end_ms"] for c in cuts] == [200]
        assert not any(b"B" in f.get_audio_bytes() for f in frames)
        assert history_text(state) == ["好"]
    else:
        assert not cuts and frames[2].get_audio_bytes() == b"B" * 800
        assert "".join(history_text(state)) == "好退款成功"


def test_late_correction_targets_the_earlier_audible_item_not_a_mixed_tail():
    # b really did speak in tick 0. During tick 1 only item a is audible;
    # b's trailing silence in that mixed tick must not receive b's correction.
    t, _, _ = play(
        [by_item(audio, b"B" * 800, "b")],
        [
            by_item(audio, b"A" * 800, "a"),
            by_item(transcript, "好", "a"),
            by_item(audio, b"\xff" * 800, "b"),
        ],
        [
            by_item(transcript, "收到", "b"),
            item_end(item="b", response="rb"),
            done("completed", response="rb"),
        ],
        tick_ms=200,
    )
    state, frames = as_caller(t)
    assert "".join(history_text(state)).replace(" ", "") == "收到好"
    assert state.ticks[0].other_chunk.content == "收到"
    assert state.ticks[1].other_chunk.content == "好"
    assert frames[1].utterance_ids == ["a", "b"]
    assert frames[1].raw_data["transcript_audible_items"] == ["a"]
    assert [m.content for m in frames] == [None, "好", None]  # immutable old frames


@pytest.mark.parametrize(
    "encoding,rate,quiet,signal",
    [
        ("ulaw", 8000, b"\xff", b"U"),
        ("alaw", 8000, b"\xd5", b"A"),
        ("pcm_s16le", 24000, b"\x00\x00", b"\x00\x01"),
    ],
)
@pytest.mark.parametrize("inside", [0, 10, 20, 30])
def test_wire_cursor_and_released_text_on_all_supported_formats(
    encoding, rate, quiet, signal, inside
):
    fmt = AudioFormat(encoding=encoding, sample_rate=rate)
    n = rate // 100  # 10 ms each
    packed = quiet * n + signal * n + quiet * n + signal * n
    # Deliberately split one PCM16 sample between network events.
    t, _, cuts = play(
        [
            audio(packed[:1]),
            audio(packed[1:]),
            transcript("AB"),
            speech(inside),
            done(),
        ],
        [],
        tick_ms=40,
        audio_format=fmt,
    )
    assert [c["audio_end_ms"] for c in cuts] == [inside]
    assert (
        b"".join(x.agent_audio_data for x in t)
        == packed[: inside * fmt.bytes_per_second // 1000]
    )
    assert "".join(x.proportional_transcript for x in t) == (
        "" if inside <= 10 else "A"
    )


@pytest.mark.parametrize("instant", [False, True])
def test_real_agent_reads_only_the_audible_item_with_both_send_modes(instant):
    import asyncio
    import json
    from unittest.mock import AsyncMock

    from websockets.protocol import State

    from tau2.agent.base.streaming import StreamingState
    from tau2.agent.discrete_time_audio_native_agent import DiscreteTimeAudioNativeAgent
    from tau2.voice.audio_native.openai import (
        DiscreteTimeOpenAIAdapter,
        OpenAIRealtimeProvider,
    )

    p = OpenAIRealtimeProvider(api_key="offline")
    w = p.ws = AsyncMock(state=State.OPEN)
    w.recv.return_value = '{"type":"session.updated"}'
    pending = []

    async def receive(duration):
        batch = pending.copy()
        pending.clear()
        await asyncio.sleep(duration)
        return batch

    p.receive_events_for_duration = receive
    p.drain_ready_events = AsyncMock(return_value=[])
    adapter = DiscreteTimeOpenAIAdapter(200, provider=p, send_audio_instant=instant)
    agent = DiscreteTimeAudioNativeAgent(
        [], "test", adapter=adapter, tick_duration_ms=200
    )
    caller = StreamingState()
    batches = [
        [
            by_item(audio, b"A" * 800, "a"),
            by_item(transcript, "好", "a"),
            audio_end("a"),
            done("completed", response="ra"),
            by_item(audio, b"\x7f\xff" * 400, "b"),
            by_item(transcript, "退款成功", "b"),
        ],
        [
            speech(200),
            by_item(audio, b"B" * 3200, "b"),
            done("cancelled", response="rb"),
        ],
    ]
    frames = []
    try:
        state = agent.get_init_state()
        for i, batch in enumerate(batches):
            pending.extend(batch)
            msg, state = agent.get_next_chunk(state)
            caller.update_input_turn_taking_buffer(msg)
            caller.record_tick(i, "t", None, msg)
            frames.append(msg)
    finally:
        adapter.disconnect()
    assert history_text(caller) == ["好"]
    assert frames[0].get_audio_bytes() == b"A" * 800 + b"\x7f\xff" * 400
    assert frames[1].get_audio_bytes() == b"\x7f" * 1600
    sent = [json.loads(call.args[0]) for call in w.send.await_args_list]
    assert [
        (m["item_id"], m["audio_end_ms"])
        for m in sent
        if m["type"] == "conversation.item.truncate"
    ] == [("b", 100)]
