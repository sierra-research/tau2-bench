"""The atoms provider is registered like the other audio-native providers."""

import pytest

from tau2.config import (
    AUDIO_NATIVE_PROVIDER_TYPES,
    DEFAULT_AUDIO_NATIVE_MODELS,
    DEFAULT_AUDIO_NATIVE_REASONING_EFFORT,
)
from tau2.data_model.run_config import AudioNativeConfig
from tau2.data_model.simulation import VoiceRunConfig
from tau2.runner.batch import get_run_info
from tau2.voice.audio_native.adapter import create_adapter, recorded_run_settings
from tau2.voice.audio_native.atoms.discrete_time_adapter import (
    DiscreteTimeAtomsAdapter,
)


def test_defaults():
    assert DEFAULT_AUDIO_NATIVE_MODELS["atoms"] == "electron-2.0"
    assert DEFAULT_AUDIO_NATIVE_REASONING_EFFORT["atoms"] is None
    assert AUDIO_NATIVE_PROVIDER_TYPES["atoms"] == "cascaded"


def test_the_user_simulator_generates_the_caller_in_real_time_by_default():
    assert AudioNativeConfig(provider="atoms").realtime_generation_enabled is True


def test_the_factory_builds_the_adapter(monkeypatch, tmp_path):
    monkeypatch.setenv("ATOMS_TAU_REPO", str(tmp_path))
    monkeypatch.setenv("ATOMS_TAU_BOT_MODULE", "atoms_bot")
    monkeypatch.setenv("ATOMS_TAU_OUTPUT", str(tmp_path))
    monkeypatch.setenv("ATOMS_TAU_ENV_FILE", str(tmp_path / "bot.env"))
    adapter, model = create_adapter(provider="atoms", tick_duration_ms=200)
    assert isinstance(adapter, DiscreteTimeAtomsAdapter)
    assert model == adapter.model == "electron-2.0"


def test_reasoning_effort_is_the_agents_own(monkeypatch, tmp_path):
    monkeypatch.setenv("ATOMS_TAU_REPO", str(tmp_path))
    monkeypatch.setenv("ATOMS_TAU_BOT_MODULE", "atoms_bot")
    monkeypatch.setenv("ATOMS_TAU_OUTPUT", str(tmp_path))
    monkeypatch.setenv("ATOMS_TAU_ENV_FILE", str(tmp_path / "bot.env"))
    with pytest.raises(ValueError):
        DiscreteTimeAtomsAdapter(tick_duration_ms=200, reasoning_effort="high")


def _run_info(monkeypatch, **env):
    for name in ("ATOMS_TAU_WS_URL", "ATOMS_TAU_BOT"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    config = VoiceRunConfig(
        domain="retail", audio_native_config=AudioNativeConfig(provider="atoms")
    )
    return get_run_info(config, tasks=[]).agent_info.llm_args


def test_a_run_records_the_agent_settings_it_was_given(monkeypatch):
    # ATOMS_TAU_BOT and ATOMS_TAU_WS_URL pick the agent outside the run config, so
    # a saved run records them: two runs with different agents save different info.
    assert _run_info(monkeypatch, ATOMS_TAU_BOT='{"message_cap": 5}') == {
        "endpoint": None,
        "bot": {"message_cap": 5},
    }
    assert _run_info(monkeypatch) == {"endpoint": None, "bot": {}}
    # A hosted run records its endpoint, never credentials put in the URL.
    hosted = _run_info(
        monkeypatch,
        ATOMS_TAU_WS_URL="wss://user:secret@agent.example:8443/ws?token=x",
    )
    assert hosted == {"endpoint": "wss://agent.example:8443/ws", "bot": None}


def test_the_contract_check_accepts_a_complete_atoms_record_or_none():
    for record in (
        {"endpoint": None, "bot": {"message_cap": 5}},
        {"endpoint": "wss://agent.example/ws", "bot": None},
    ):
        assert recorded_run_settings("atoms", record) == record
    assert recorded_run_settings("atoms", None) is None  # runs before recording
    for bad in (
        {},
        {"bot": {}},
        {"endpoint": 1, "bot": None},
        {"endpoint": None, "bot": "{}"},
    ):
        assert recorded_run_settings("atoms", bad) != bad
