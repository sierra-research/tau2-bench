"""Regression coverage for caller yield on byte-identical agent playback."""

from typing import NamedTuple
from unittest.mock import Mock

import pytest

from tau2.agent.discrete_time_audio_native_agent import DiscreteTimeAudioNativeAgent
from tau2.config import TELEPHONY_ULAW_SILENCE
from tau2.data_model.audio import TELEPHONY_AUDIO_FORMAT, AudioEncoding, AudioFormat
from tau2.data_model.message import AssistantMessage, UserMessage
from tau2.data_model.run_config import AudioNativeConfig
from tau2.user.user_simulator_streaming import (
    UserAudioStreamingState,
    VoiceStreamingUserSimulator,
)
from tau2.voice.audio_native.adapter import DiscreteTimeAdapter
from tau2.voice.audio_native.tick_result import TickResult


def _agent(ticks, *, audio_format=TELEPHONY_AUDIO_FORMAT, tick_duration_ms=200):
    adapter = Mock(spec=DiscreteTimeAdapter)
    adapter.is_connected = True
    adapter.run_tick.side_effect = ticks
    return DiscreteTimeAudioNativeAgent(
        tools=[],
        domain_policy="Test",
        provider="openai",
        audio_format=audio_format,
        tick_duration_ms=tick_duration_ms,
        adapter=adapter,
    )


class _QueuedCaller(VoiceStreamingUserSimulator):
    """Use the actual caller decision and queue handlers without TTS or noise."""

    def __init__(self, config):
        self._audio_taps = None
        self.realtime_generation = False
        self.integration_ticks = 1
        self.enable_user_initiated_interruption = self.use_llm_backchannel = False
        self.backchannel_min_threshold = self.backchannel_max_threshold = None
        self.backchannel_poisson_rate = self.interruption_check_interval = None
        self.tick_duration_seconds = config.tick_duration_seconds
        self.yield_threshold_when_interrupted = (
            config.yield_threshold_when_interrupted_ticks
        )
        self.yield_threshold_when_interrupting = (
            config.yield_threshold_when_interrupting_ticks
        )
        self.wait_to_respond_threshold_other = (
            config.wait_to_respond_threshold_other_ticks
        )
        self.wait_to_respond_threshold_self = (
            config.wait_to_respond_threshold_self_ticks
        )

    def _apply_chunk_effects(self, chunk, state, is_speech):
        return chunk or UserMessage(role="user", content="", contains_speech=False)


class _Trial(NamedTuple):
    audio: tuple[bytes, ...]
    text: tuple[str | None, ...]
    flags: str
    action: str
    emitted: tuple[str, ...]
    remaining: tuple[str, ...]


def _trial(late, *, caller_initiated=False, last_sample=TELEPHONY_ULAW_SILENCE):
    config = AudioNativeConfig(provider="openai")
    caller = _QueuedCaller(config)
    preceding_agent_ticks = 2 if caller_initiated else 0
    threshold = (
        config.yield_threshold_when_interrupting_ticks
        if caller_initiated
        else config.yield_threshold_when_interrupted_ticks
    )
    num_ticks = threshold - preceding_agent_ticks
    size = int(TELEPHONY_AUDIO_FORMAT.bytes_per_second * config.tick_duration_seconds)
    raw = [b"A" * 320, *([b"A" * size] * (num_ticks - 3)), b"A" * (size - 1), b""]
    raw[-1 if late else -2] += last_sample
    ticks = [
        TickResult(
            tick_number=i + 1,
            audio_sent_bytes=size,
            audio_sent_duration_ms=config.tick_duration_ms,
            bytes_per_tick=size,
            agent_audio_chunks=[(data, "item")] if data else [],
            proportional_transcript={1: "ab", 2: "c"}.get(i, ""),
        )
        for i, data in enumerate(raw)
    ]
    agent = _agent(ticks, tick_duration_ms=config.tick_duration_ms)
    agent_state = agent.get_init_state()
    caller_state = UserAudioStreamingState.model_construct(
        system_messages=[],
        messages=[],
        consecutive_self_speaking_ticks=1 if caller_initiated else 2,
        consecutive_other_speaking_ticks=preceding_agent_ticks,
        input_turn_taking_buffer=[
            AssistantMessage(role="assistant", content="prior", contains_speech=True)
            for _ in range(preceding_agent_ticks)
        ],
        output_streaming_queue=[
            UserMessage(role="user", content=str(i), contains_speech=True)
            for i in range(1, num_ticks + 3)
        ],
    )
    assistant_messages = []
    emitted = []
    caller_message = UserMessage(role="user", content="", contains_speech=False)
    for _ in ticks:
        assistant_message, agent_state = agent.get_next_chunk(
            agent_state, caller_message
        )
        assistant_messages.append(assistant_message)
        caller_message, caller_state = caller.get_next_chunk(
            caller_state, assistant_message
        )
        if caller_message.content:
            emitted.append(caller_message.content)
    return _Trial(
        tuple(message.get_audio_bytes() or b"" for message in assistant_messages),
        tuple(message.content for message in assistant_messages),
        "".join("1" if m.contains_speech else "0" for m in assistant_messages),
        caller_message.turn_taking_action.action,
        tuple(emitted),
        tuple(message.content for message in caller_state.output_streaming_queue),
    )


@pytest.mark.parametrize("caller_initiated", [False, True], ids=["other", "self"])
def test_same_playback_keeps_the_same_caller_queue(caller_initiated):
    early = _trial(False, caller_initiated=caller_initiated)
    late = _trial(True, caller_initiated=caller_initiated)
    assert early.audio == late.audio
    assert early.text == late.text
    num_ticks = 23 if caller_initiated else 5
    assert len(b"".join(early.audio)) == num_ticks * 1600
    assert (
        early[2:]
        == late[2:]
        == (
            "1" * (num_ticks - 1) + "0",
            "keep_talking",
            tuple(str(i) for i in range(1, num_ticks + 1)),
            (str(num_ticks + 1), str(num_ticks + 2)),
        )
    )


@pytest.mark.parametrize("caller_initiated", [False, True], ids=["other", "self"])
@pytest.mark.parametrize("tail", [b"\xff", b"\xff" * 1600], ids=["late-ff", "all-ff"])
def test_ulaw_zero_codes_keep_the_caller_queue(caller_initiated, tail):
    reference = _trial(True, caller_initiated=caller_initiated)
    actual = _trial(True, caller_initiated=caller_initiated, last_sample=tail)
    # Same decoded samples, different wire bytes. Preserve the bytes sent.
    assert actual.audio[:-1] == reference.audio[:-1]
    assert actual.audio[-1] == tail.ljust(1600, TELEPHONY_ULAW_SILENCE)
    assert actual[1:] == reference[1:]


@pytest.mark.parametrize(
    "tail", [b"A", b"\x7f\xff\xfe\xff\x7f"], ids=["marker", "near-zero"]
)
def test_one_played_non_silent_sample_still_counts_as_a_tick(tail):
    trial = _trial(True, last_sample=tail)
    assert trial.flags == "11111"
    assert trial.action == "stop_talking"
    assert trial.emitted == ("1", "2", "3", "4")
    assert trial.remaining == ()


@pytest.mark.parametrize(
    "encoding, silence, raw, explicit, active",
    [
        (AudioEncoding.ULAW, b"\x7f", b"", None, False),
        (AudioEncoding.ULAW, b"\x7f", b"\x7f" * 1600, None, False),
        (AudioEncoding.ULAW, b"\xff", b"\x7f\xff" * 800, None, False),
        (AudioEncoding.ULAW, b"\x7f", b"\xff", True, True),
        (AudioEncoding.ULAW, b"\x7f", b"\x7f", True, True),
        (AudioEncoding.ULAW, b"\x7f", b"A", False, False),
        (AudioEncoding.ALAW, b"\xd5", b"\xd5" * 1600, None, False),
        (AudioEncoding.ALAW, b"\xd5", b"\x55" * 1600, None, True),
        (AudioEncoding.PCM_S16LE, b"\x00", b"\xff" * 3200, None, True),
        (AudioEncoding.PCM_S16LE, b"\x00", b"\x00" * 3200, None, False),
        # Odd transport lengths are normalized by playout padding, not by VAD.
        (AudioEncoding.PCM_S16LE, b"\x00", b"\x00", None, False),
        (AudioEncoding.PCM_S16LE, b"\x00", b"\x01", None, True),
    ],
    ids=[
        "empty",
        "ulaw-padding",
        "ulaw-mixed-ff-fill",
        "explicit-true-ff",
        "explicit-true",
        "explicit-false",
        "alaw-padding",
        "alaw-nonfill",
        "pcm-minus-one",
        "pcm-padding",
        "pcm-odd-zero",
        "pcm-odd-nonzero",
    ],
)
def test_playback_fallback_respects_padding_and_explicit_activity(
    encoding, silence, raw, explicit, active
):
    audio_format = AudioFormat(encoding=encoding, sample_rate=8000)
    size = audio_format.bytes_per_second // 5
    result = TickResult(
        tick_number=1,
        audio_sent_bytes=size,
        audio_sent_duration_ms=200,
        bytes_per_tick=size,
        bytes_per_second=audio_format.bytes_per_second,
        silence_byte=silence,
        agent_audio_chunks=[(raw, "item")] if raw else [],
        contains_speech=explicit,
    )
    agent = _agent([result], audio_format=audio_format)
    message, _ = agent.get_next_chunk(agent.get_init_state())
    assert message.get_audio_bytes() == raw + silence * (size - len(raw))
    assert message.contains_speech is active


def test_non_silent_samples_clipped_before_playback_do_not_count():
    result = TickResult(
        tick_number=1,
        audio_sent_bytes=1600,
        audio_sent_duration_ms=200,
        bytes_per_tick=1600,
        agent_audio_chunks=[(TELEPHONY_ULAW_SILENCE * 160 + b"A", "item")],
        was_truncated=True,
        interruption_audio_start_ms=20,
    )
    agent = _agent([result])
    message, _ = agent.get_next_chunk(agent.get_init_state())
    assert message.get_audio_bytes() == TELEPHONY_ULAW_SILENCE * 1600
    assert message.contains_speech is False
