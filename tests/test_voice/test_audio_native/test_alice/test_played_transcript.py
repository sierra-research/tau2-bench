"""Honest played-audio transcript and speech-detection tests for alice."""

import audioop
import struct

from tau2.config import TELEPHONY_ULAW_SILENCE
from tau2.voice.audio_native.alice.discrete_time_adapter import (
    PlayedClauseTranscript,
    mark_played_speech,
)
from tau2.voice.audio_native.tick_result import TickResult


def _ulaw_tone(amplitude: int, n_samples: int = 1600) -> bytes:
    pcm = struct.pack(f"<{n_samples}h", *([amplitude, -amplitude] * (n_samples // 2)))
    return audioop.lin2ulaw(pcm, 2)


def test_open_clause_holds_text_until_span_closed():
    """Open streaming clause must NEVER reveal text ahead of spoken audio."""
    ut = PlayedClauseTranscript(item_id="item_1", bytes_per_second=8000)
    # First 200ms audio chunk arrives with full clause text at onset
    ut.add_audio(1600)
    ut.add_transcript("I found your order number W-4-8-2-9-1-0.")

    # Tick 1 plays 200ms while clause is still open -> 0 chars emitted ahead of audio
    assert ut.get_transcript_for_audio(1600) == ""

    # Remaining 3.8s arrives and audio.done closes the clause at 32,000 bytes (4.0s)
    ut.add_audio(30400)
    ut.close_audio()

    # Tick 2 plays another 200ms (total played = 400ms / 4000ms = 10%)
    t2 = ut.get_transcript_for_audio(1600)
    assert len(t2) < len("I found your order number W-4-8-2-9-1-0.")

    # Play remaining 3.6s across ticks -> 100% of text emitted with zero loss
    pieces = [t2]
    for _ in range(18):
        pieces.append(ut.get_transcript_for_audio(1600))
    assert "".join(pieces) == "I found your order number W-4-8-2-9-1-0."
    assert ut.drain_completed() == ""


def test_multi_clause_exact_boundaries_and_zero_drop():
    ut = PlayedClauseTranscript(item_id="item_2", bytes_per_second=8000)
    # Clause 0 spans [0, 8000] (1.0s)
    ut.add_audio(1600)
    ut.add_transcript("Hello there.")
    ut.add_audio(6400)
    # Clause 1 begins at byte 8000 -> closes Clause 0 at [0, 8000]
    ut.add_audio(1600)
    ut.add_transcript(" How can I help today?")
    ut.add_audio(6400)
    ut.close_audio()

    # Playing first 4000 bytes (50% of Clause 0) must NOT emit any of Clause 1
    first_half = ut.get_transcript_for_audio(4000)
    assert "How" not in first_half
    assert "help" not in first_half

    # Playing next 4000 bytes finishes Clause 0 exactly without leaking Clause 1
    second_half = ut.get_transcript_for_audio(4000)
    assert (first_half + second_half) == "Hello there."

    # Playing remaining 8000 bytes emits all of Clause 1
    rest = ut.get_transcript_for_audio(4000) + ut.get_transcript_for_audio(4000)
    assert rest == " How can I help today?"


def test_barge_in_discards_unplayed_clause_and_words():
    ut = PlayedClauseTranscript(item_id="item_3", bytes_per_second=8000)
    # Clause 0 [0, 8000] + Clause 1 [8000, 24000]
    ut.add_audio(8000)
    ut.add_transcript("Sure thing.")
    ut.add_audio(1600)
    ut.add_transcript(" Your refund of fifty-four dollars is on the way.")

    # Play only 4000 bytes (500ms of Clause 0), then barge-in cuts the reply
    ut.interrupt()
    emitted = ut.get_transcript_for_audio(4000)
    assert "refund" not in emitted
    assert "fifty-four" not in emitted
    assert "on the way" not in emitted
    # Subsequent late audio or transcript deltas must be ignored
    ut.add_audio(4000)
    ut.add_transcript(" Extra late words.")
    assert ut.drain_completed() == ""


def test_late_audio_done_drains_cleanly():
    ut = PlayedClauseTranscript(item_id="item_4", bytes_per_second=8000)
    ut.add_audio(1600)
    ut.add_transcript("Confirmed.")
    # Audio fully played on tick 1 before audio.done arrives
    assert ut.get_transcript_for_audio(1600) == ""
    # Tick 2 receives audio.done with no more audio chunks
    ut.close_audio()
    assert ut.drain_completed() == "Confirmed."
    assert ut.drain_completed() == ""


def test_mark_played_speech_ignores_silence_and_detects_voice():
    silent = TickResult(
        tick_number=1,
        audio_sent_bytes=1600,
        audio_sent_duration_ms=200.0,
        bytes_per_tick=1600,
        agent_audio_chunks=[(TELEPHONY_ULAW_SILENCE * 1600, "item_1")],
    )
    mark_played_speech(silent)
    assert silent.contains_speech is False

    quiet_noise = TickResult(
        tick_number=2,
        audio_sent_bytes=1600,
        audio_sent_duration_ms=200.0,
        bytes_per_tick=1600,
        agent_audio_chunks=[(_ulaw_tone(16, 1600), "item_1")],
    )
    mark_played_speech(quiet_noise)
    assert quiet_noise.contains_speech is False

    voiced = TickResult(
        tick_number=3,
        audio_sent_bytes=1600,
        audio_sent_duration_ms=200.0,
        bytes_per_tick=1600,
        agent_audio_chunks=[(_ulaw_tone(2000, 1600), "item_1")],
    )
    mark_played_speech(voiced)
    assert voiced.contains_speech is True
