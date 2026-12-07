"""Local mode starts the bot with the system's basics and its own keys file, nothing else."""

import subprocess

import pytest

from tau2.voice.audio_native.atoms.discrete_time_adapter import (
    BOT_SYSTEM_ENV,
    DiscreteTimeAtomsAdapter,
)


def _local(monkeypatch, tmp_path):
    monkeypatch.delenv("ATOMS_TAU_WS_URL", raising=False)
    monkeypatch.setenv("ATOMS_TAU_REPO", str(tmp_path))
    monkeypatch.setenv("ATOMS_TAU_BOT_MODULE", "atoms_bot")
    monkeypatch.setenv("ATOMS_TAU_OUTPUT", str(tmp_path))
    monkeypatch.setenv("ATOMS_TAU_ENV_FILE", str(tmp_path / "bot.env"))
    return DiscreteTimeAtomsAdapter(tick_duration_ms=200)


def test_the_bot_gets_the_system_basics_and_its_keys_file_only(monkeypatch, tmp_path):
    # The user simulator's keys sit in tau2's environment; the bot must not see them.
    monkeypatch.setenv("OPENAI_API_KEY", "user-simulator-key")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "user-simulator-voice-key")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setenv("HOME", str(tmp_path))
    adapter = _local(monkeypatch, tmp_path)
    adapter.call_dir = tmp_path
    started = {}

    def fake_popen(command, **kwargs):
        started.update(command=command, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    adapter._spawn_bot(tmp_path / "config.json", 9000)
    adapter._log_file.close()

    env = started["env"]
    assert set(env) <= set(BOT_SYSTEM_ENV) | {"PYTHONPATH"}
    assert env["PATH"] == "/usr/bin:/bin"
    assert env["HOME"] == str(tmp_path)
    assert env["PYTHONPATH"] == str(tmp_path)
    assert "OPENAI_API_KEY" not in env and "ELEVENLABS_API_KEY" not in env
    assert started["command"][-2:] == ["--env-file", str(tmp_path / "bot.env")]


def test_local_mode_needs_the_bots_keys_file(monkeypatch, tmp_path):
    _local(monkeypatch, tmp_path)
    monkeypatch.delenv("ATOMS_TAU_ENV_FILE")
    with pytest.raises(ValueError, match="ATOMS_TAU_ENV_FILE"):
        DiscreteTimeAtomsAdapter(tick_duration_ms=200)
