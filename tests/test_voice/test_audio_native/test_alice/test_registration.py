"""Registration, config, and run-settings tests for the alice provider."""

import pytest

from tau2.agent.discrete_time_audio_native_agent import (
    CASCADED_MODEL_INSTRUCTION,
    DiscreteTimeAudioNativeAgent,
    build_audio_native_system_prompt,
)
from tau2.config import (
    AUDIO_NATIVE_PROVIDER_TYPES,
    DEFAULT_AUDIO_NATIVE_MODELS,
    DEFAULT_AUDIO_NATIVE_REASONING_EFFORT,
)
from tau2.data_model.audio import AudioEncoding, AudioFormat
from tau2.data_model.run_config import AudioNativeConfig
from tau2.voice.audio_native.adapter import (
    RUN_SETTINGS,
    create_adapter,
    provider_run_settings,
    recorded_run_settings,
)
from tau2.voice.audio_native.alice import (
    DiscreteTimeAliceAdapter,
    run_settings,
)


def test_provider_registered_as_cascaded():
    assert DEFAULT_AUDIO_NATIVE_MODELS["alice"] == "alice"
    assert DEFAULT_AUDIO_NATIVE_REASONING_EFFORT["alice"] is None
    assert AUDIO_NATIVE_PROVIDER_TYPES["alice"] == "cascaded"
    assert "alice" in RUN_SETTINGS

    cfg = AudioNativeConfig(provider="alice", model="alice")
    assert cfg.provider == "alice"
    assert cfg.realtime_generation_enabled is False


def test_cascaded_system_prompt_applied():
    prompt = build_audio_native_system_prompt("Follow airline rules.", provider="alice")
    assert CASCADED_MODEL_INSTRUCTION in prompt
    assert "Follow airline rules." in prompt


def test_create_adapter_and_agent_vad_none():
    adapter, model = create_adapter(provider="alice", tick_duration_ms=200)
    assert isinstance(adapter, DiscreteTimeAliceAdapter)
    assert model == "alice"

    agent = DiscreteTimeAudioNativeAgent(
        tools=[],
        domain_policy="Test policy",
        provider="alice",
        model="alice",
    )
    assert agent.vad_config is None


def test_rejects_reasoning_effort_and_non_telephony():
    with pytest.raises(ValueError, match="reasoning-effort"):
        create_adapter(provider="alice", tick_duration_ms=200, reasoning_effort="high")
    pcm24 = AudioFormat(encoding=AudioEncoding.PCM_S16LE, sample_rate=24000)
    with pytest.raises(ValueError, match="telephony"):
        create_adapter(provider="alice", tick_duration_ms=200, audio_format=pcm24)


def test_run_settings_strips_credentials_and_query(monkeypatch):
    monkeypatch.setenv(
        "ALICE_WS_URL",
        "wss://user:secret@alice.example.com:443/v1/realtime?token=abc&model=alice",
    )
    monkeypatch.setenv("ALICE_API_KEY", "sk-should-never-appear")
    settings = provider_run_settings("alice")
    assert settings == {"endpoint": "wss://alice.example.com:443/v1/realtime"}
    assert "secret" not in str(settings)
    assert "sk-should-never-appear" not in str(settings)
    assert recorded_run_settings("alice", settings) == settings

    assert run_settings({}) == {"endpoint": None}
