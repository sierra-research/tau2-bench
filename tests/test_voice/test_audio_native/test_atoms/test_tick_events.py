"""The atoms adapter's tick bookkeeping: provider activity and the held utterance tail."""

import base64

from tau2.voice.audio_native.atoms.discrete_time_adapter import DiscreteTimeAtomsAdapter
from tau2.voice.audio_native.tick_result import TickResult


def _adapter(monkeypatch, tmp_path):
    monkeypatch.setenv("ATOMS_TAU_REPO", str(tmp_path))
    monkeypatch.setenv("ATOMS_TAU_BOT_MODULE", "atoms_bot")
    monkeypatch.setenv("ATOMS_TAU_OUTPUT", str(tmp_path))
    return DiscreteTimeAtomsAdapter(tick_duration_ms=200)


def _tick(adapter):
    return TickResult(
        tick_number=1,
        audio_sent_bytes=0,
        audio_sent_duration_ms=0.0,
        bytes_per_tick=adapter.bytes_per_tick,
    )


def test_bot_audio_counts_as_provider_activity(monkeypatch, tmp_path):
    adapter = _adapter(monkeypatch, tmp_path)
    result = _tick(adapter)
    assert not result.has_provider_activity
    payload = base64.b64encode(bytes(160)).decode()
    adapter._process_event(result, {"event": "media", "media": {"payload": payload}})
    assert result.has_provider_activity


def test_the_held_tail_stays_within_its_utterance(monkeypatch, tmp_path):
    adapter = _adapter(monkeypatch, tmp_path)
    result = _tick(adapter)
    hold = adapter._end_hold_bytes
    previous = b"p" * 160
    short_tail = b"n" * (hold - 1)
    result.agent_audio_chunks = [(previous, "atoms-1"), (short_tail, "atoms-2")]
    adapter._utterance_id = "atoms-2"
    adapter._hold_utterance_end(result)
    assert result.agent_audio_chunks == [(previous, "atoms-1")]
    assert adapter._held_end == [(short_tail, "atoms-2")]
