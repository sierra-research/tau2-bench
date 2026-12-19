"""Tests for DiscreteTimeGeminiAdapter speech detection and live transcripts.

Covers `contains_speech` / `speech_peak_threshold` and the continuous-audio path
(full-duplex Live Interactions models), where text deltas are aligned to the
audio byte offset at which they arrived and emitted as `LiveTranscriptTick`s.
"""

import asyncio
import audioop
from unittest import mock

import pytest

from tau2.voice.audio_native.gemini.discrete_time_adapter import (
    DiscreteTimeGeminiAdapter,
)
from tau2.voice.audio_native.gemini.events import (
    GeminiAudioDeltaEvent,
    GeminiInterruptionEvent,
    GeminiTextDeltaEvent,
)
from tau2.voice.audio_native.tick_result import TickResult

USER_AUDIO = b"\xff" * 1600  # 200ms of 8kHz ulaw per tick.


def _text(text, item_id="item_1"):
    return GeminiTextDeltaEvent(type="text.delta", text=text, item_id=item_id)


def _audio(data, item_id="item_1"):
    return GeminiAudioDeltaEvent(type="audio.delta", data=data, item_id=item_id)


class _ScriptedProvider:
    """Returns the next scripted list of events on each tick."""

    needs_reconnection = False

    def __init__(self, ticks, is_continuous_audio, live_session_id="int_live"):
        self._ticks = iter(ticks)
        self.is_continuous_audio = is_continuous_audio
        self.live_session_id = live_session_id

    async def send_audio(self, audio):
        del audio

    async def receive_events_for_duration(self, duration):
        del duration
        return next(self._ticks)


def _run_ticks(monkeypatch, provider, n, peak=lambda _pcm, _w: 2000, **kwargs):
    """Runs `n` ticks with passthrough audio conversion; returns tick results."""

    async def _noop_sleep(delay):
        del delay

    adapter = DiscreteTimeGeminiAdapter(
        tick_duration_ms=200, provider=provider, **kwargs
    )
    adapter._connected = True
    adapter._bg_loop = mock.Mock(is_running=True)
    adapter._bg_loop.run_coroutine.side_effect = lambda coro, timeout=None: (
        asyncio.run(coro)
    )
    monkeypatch.setattr(adapter._audio_converter, "convert_input", lambda d: d)
    monkeypatch.setattr(adapter._audio_converter, "convert_output", lambda d: d)
    # Each ulaw byte becomes one PCM16 sample whose low byte is the ulaw byte.
    monkeypatch.setattr(
        audioop, "ulaw2lin", lambda d, _w: bytes(b for x in d for b in (x, 0))
    )
    monkeypatch.setattr(audioop, "max", peak)
    monkeypatch.setattr(asyncio, "sleep", _noop_sleep)
    return adapter, [adapter.run_tick(USER_AUDIO, tick_number=i) for i in range(n)]


def _fragments(result):
    return [
        (f.speaker, f.text, f.ingress_audio_bytes)
        for f in result.live_transcript.fragments
    ]


@pytest.mark.parametrize(
    "ulaw_bytes, peak, threshold, expected",
    [
        pytest.param(b"", 0, None, False, id="empty"),
        pytest.param(b"\x7f" * 160, 162, None, False, id="idle_noise"),
        pytest.param(b"\x7e" * 160, 500, None, False, id="at_threshold"),
        pytest.param(b"\x00" * 160, 2000, None, True, id="speech"),
        pytest.param(b"\x7f" * 160, 162, 100, True, id="custom_threshold"),
    ],
)
def test_run_tick_sets_contains_speech(
    monkeypatch, ulaw_bytes, peak, threshold, expected
):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    kwargs = {} if threshold is None else {"speech_peak_threshold": threshold}
    adapter = DiscreteTimeGeminiAdapter(tick_duration_ms=200, **kwargs)
    adapter._connected = True
    adapter._bg_loop = mock.Mock(is_running=True)
    fake_result = TickResult(
        tick_number=0,
        audio_sent_bytes=1600,
        audio_sent_duration_ms=200.0,
        bytes_per_tick=1600,
        agent_audio_chunks=[(ulaw_bytes, "u1")] if ulaw_bytes else [],
    )

    def _return_fake_result(coro, timeout=None):
        coro.close()  # The real tick is replaced by `fake_result`.
        return fake_result

    adapter._bg_loop.run_coroutine.side_effect = _return_fake_result
    monkeypatch.setattr(audioop, "ulaw2lin", lambda d, _w: b"\x00\x01" * len(d))
    monkeypatch.setattr(audioop, "max", lambda _pcm, _w: peak)

    assert adapter.run_tick(USER_AUDIO, tick_number=0).contains_speech is expected


def test_continuous_audio_emits_live_transcript_and_speech_intervals(monkeypatch):
    # 160 ulaw bytes = one 20ms frame; b"\x01" frames are loud, b"\x7f" idle.
    loud, idle = b"\x01" * 160, b"\x7f" * 160
    audio = loud + idle + loud + idle * 7 + idle * 5  # 1600 played + 800 buffered.
    provider = _ScriptedProvider(
        [[_text("Hello "), _audio(audio), _text("world.")], []],
        is_continuous_audio=True,
    )
    _, (r0, r1) = _run_ticks(
        monkeypatch,
        provider,
        2,
        peak=lambda pcm, _w: 2000 if 1 in pcm[::2] else 162,
        speech_peak_threshold=500,
    )

    assert r0.live_transcript.session_id == "int_live"
    assert r0.proportional_transcript == "Hello "
    assert _fragments(r0) == [("agent", "Hello ", 0)]
    assert r0.live_transcript.speech_intervals_ms == [(0.0, 20.0), (40.0, 60.0)]
    assert r0.contains_speech

    assert r1.proportional_transcript == "world."
    assert _fragments(r1) == [("agent", "world.", 2400)]
    assert r1.live_transcript.speech_intervals_ms == []
    assert not r1.contains_speech


def test_interruption_prunes_unplayed_live_deltas(monkeypatch):
    provider = _ScriptedProvider(
        [
            # Tick 0: 3200 bytes arrive (1600 played, 1600 buffered).
            [_text("Part 1 "), _audio(b"\x01" * 3200), _text("Part 2 ")],
            # Tick 1: the buffered 1600 bytes play; the new 1600 bytes and
            # "Part 3 " are truncated by the interruption; later text is ignored.
            [
                _audio(b"\x01" * 1600),
                _text("Part 3 "),
                GeminiInterruptionEvent(type="interruption"),
                _text("Skipped"),
            ],
            # Tick 2: the post-interruption reply aligns at offset 3200..4800.
            [_audio(b"\x01" * 1600, "item_2"), _text("Fresh.", "item_2")],
        ],
        is_continuous_audio=True,
    )
    adapter, (r0, r1) = _run_ticks(monkeypatch, provider, 2)

    assert r0.proportional_transcript == "Part 1 "
    assert r1.was_truncated and r1.truncated_audio_bytes == 1600
    assert r1.proportional_transcript == "Part 2 "
    assert adapter._received_audio_bytes == adapter._played_audio_bytes == 3200
    assert len(adapter._live_transcript_deltas) == 0

    r2 = adapter.run_tick(USER_AUDIO, tick_number=2)
    assert r2.proportional_transcript == "Fresh."
    assert _fragments(r2) == [("agent", "Fresh.", 4800)]

    adapter.clear_buffers()
    assert not adapter._continuous_audio
    assert adapter._received_audio_bytes == adapter._played_audio_bytes == 0
    assert len(adapter._live_transcript_deltas) == 0


def test_preserves_transcript_deltas_received_before_continuous_latch(monkeypatch):
    class _LateLatchProvider(_ScriptedProvider):
        async def receive_events_for_duration(self, duration):
            events = await super().receive_events_for_duration(duration)
            # Output audio (which latches continuous mode) starts on tick 1.
            self.is_continuous_audio = any(
                isinstance(e, GeminiAudioDeltaEvent) for e in events
            )
            return events

    provider = _LateLatchProvider(
        [[_text("Early ")], [_audio(b"\x01" * 1600), _text("reply.")]],
        is_continuous_audio=False,
    )
    _, (r0, r1) = _run_ticks(monkeypatch, provider, 2)

    assert r0.live_transcript is None
    assert r0.proportional_transcript == ""
    assert r1.proportional_transcript == "Early reply."
    assert _fragments(r1) == [("agent", "Early ", 0), ("agent", "reply.", 1600)]


def test_turn_based_path_has_no_live_transcript(monkeypatch):
    provider = _ScriptedProvider(
        [[_audio(b"\x01" * 2400), _text("Hello world.")], []], is_continuous_audio=False
    )
    adapter, (r0, r1) = _run_ticks(monkeypatch, provider, 2)

    assert r0.live_transcript is None and r1.live_transcript is None
    # Turn-based text is distributed proportionally to the played audio.
    assert (r0.proportional_transcript, r1.proportional_transcript) == (
        "Hello wo",
        "rld.",
    )
    assert len(adapter._live_transcript_deltas) == 0
