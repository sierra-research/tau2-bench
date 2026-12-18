"""The digiself integration is reachable through the public configuration, the
CLI and the audio-native agent."""

import argparse

import pytest

from tau2.agent.discrete_time_audio_native_agent import (
    AUDIO_NATIVE_VOICE_INSTRUCTION,
    CASCADED_MODEL_INSTRUCTION,
    DiscreteTimeAudioNativeAgent,
)
from tau2.cli import add_run_args
from tau2.config import (
    AUDIO_NATIVE_PROVIDER_TYPES,
    DEFAULT_AUDIO_NATIVE_MODELS,
    DEFAULT_AUDIO_NATIVE_REASONING_EFFORT,
    DEFAULT_DIGISELF_MODEL,
    resolve_audio_native_model,
)
from tau2.data_model.audio import (
    TELEPHONY_AUDIO_FORMAT,
    AudioEncoding,
    AudioFormat,
    audio_bytes_to_string,
    audio_string_to_bytes,
)
from tau2.data_model.message import ToolCall, ToolMessage, UserMessage
from tau2.data_model.simulation import AudioNativeConfig, VoiceRunConfig
from tau2.environment.tool import Tool
from tau2.runner.batch import get_run_info
from tau2.voice.audio_native.adapter import create_adapter, recorded_run_settings
from tau2.voice.audio_native.digiself import (
    DigiSelfProvider,
    DiscreteTimeDigiSelfAdapter,
)

from .fake_digiself import (
    API_KEY,
    SESSION_ID,
    SILENCE_TICK,
    TICK_BYTES,
    VOICE,
    FakeDigiSelf,
    created,
    done,
    telephony,
    tone,
    tool_call,
)


def test_configuration_accepts_digiself():
    config = AudioNativeConfig(provider="digiself", model=DEFAULT_DIGISELF_MODEL)
    assert config.provider == "digiself"
    assert AUDIO_NATIVE_PROVIDER_TYPES["digiself"] == "audio_native"
    assert DEFAULT_AUDIO_NATIVE_REASONING_EFFORT["digiself"] == "high"
    assert resolve_audio_native_model("digiself") == DEFAULT_DIGISELF_MODEL
    # The caller's LLM and TTS run beside the ticks unless the run asks otherwise: DigiSelf
    # runs a call on the wall clock.
    assert config.realtime_generation_enabled is True
    blocking = config.model_copy(update={"realtime_generation": False})
    assert blocking.realtime_generation_enabled is False


def test_factory_selects_digiself_without_connecting(monkeypatch):
    for name in ("DIGISELF_REALTIME_URL", "DIGISELF_API_KEY", "DIGISELF_VOICE"):
        monkeypatch.delenv(name, raising=False)
    adapter, model = create_adapter(provider="digiself", tick_duration_ms=200)
    assert isinstance(adapter, DiscreteTimeDigiSelfAdapter)
    assert model == DEFAULT_AUDIO_NATIVE_MODELS["digiself"] == DEFAULT_DIGISELF_MODEL
    assert adapter.model == DEFAULT_DIGISELF_MODEL
    assert not adapter.is_connected and adapter.realtime_pacing
    # The provider is built lazily and never raises; connect() checks the settings.
    assert isinstance(adapter.provider, DigiSelfProvider)
    assert adapter.provider.session_id is None
    # The default reasoning effort selects the high level; the call's language
    # defaults to English.
    assert adapter.provider.intelligence_level == "high"
    assert adapter.provider.language == "en"


def test_runs_record_the_settings_outside_the_run_config(monkeypatch):
    monkeypatch.delenv("DIGISELF_SESSION_EXTRA", raising=False)
    config = VoiceRunConfig(
        domain="retail",
        audio_native_config=AudioNativeConfig(
            provider="digiself", model=DEFAULT_DIGISELF_MODEL
        ),
    )
    record = get_run_info(config, tasks=[]).agent_info.llm_args
    assert record == {"transcript_reveal_cps": 15.0, "session_extra": {}}
    # The recorded cap is the one the adapter applies.
    adapter, _ = create_adapter(provider="digiself", tick_duration_ms=200)
    assert adapter.transcript_reveal_cps == record["transcript_reveal_cps"]
    monkeypatch.setenv("DIGISELF_SESSION_EXTRA", '{"x_setting": true}')
    changed = get_run_info(config, tasks=[]).agent_info.llm_args
    assert changed["session_extra"] == {"x_setting": True}


def test_the_contract_check_accepts_a_complete_record_or_none():
    record = {"transcript_reveal_cps": 15.0, "session_extra": {}}
    assert recorded_run_settings("digiself", record) == record
    assert recorded_run_settings("digiself", None) is None  # runs before recording
    for bad in (
        {},
        {"transcript_reveal_cps": 15.0},
        {"transcript_reveal_cps": "15", "session_extra": {}},
        {"transcript_reveal_cps": 15.0, "session_extra": None},
    ):
        assert recorded_run_settings("digiself", bad) != bad


def test_level_and_language_reach_the_provider_and_the_label_is_kept():
    adapter, model = create_adapter(
        provider="digiself",
        tick_duration_ms=200,
        model="my-label",
        reasoning_effort="low",
        language="es",
    )
    assert model == adapter.model == "my-label"
    assert adapter.provider.intelligence_level == "standard"
    assert adapter.provider.language == "es"
    for effort, level in (
        ("minimal", "standard"),
        ("medium", "standard"),
        ("xhigh", "high"),
    ):
        adapter, _ = create_adapter(
            provider="digiself", tick_duration_ms=200, reasoning_effort=effort
        )
        assert adapter.provider.intelligence_level == level


def test_cli_accepts_digiself():
    parser = argparse.ArgumentParser()
    add_run_args(parser)
    args = parser.parse_args(
        ["--domain", "retail", "--audio-native", "--audio-native-provider", "digiself"]
    )
    assert args.audio_native_provider == "digiself"


def test_settings_the_provider_does_not_take_are_rejected():
    with pytest.raises(ValueError, match="reasoning"):
        create_adapter(
            provider="digiself", tick_duration_ms=200, reasoning_effort="ultra"
        )
    # create_adapter rejects a voice override for every provider but openai;
    # the agent's voice comes from DIGISELF_VOICE.
    with pytest.raises(ValueError, match="voice"):
        create_adapter(provider="digiself", tick_duration_ms=200, voice="aki")
    pcm16 = AudioFormat(encoding=AudioEncoding.PCM_S16LE, sample_rate=16000)
    with pytest.raises(ValueError, match="telephony"):
        create_adapter(provider="digiself", tick_duration_ms=200, audio_format=pcm16)
    adapter, _ = create_adapter(provider="digiself", tick_duration_ms=200)
    with pytest.raises(ValueError, match="modality"):
        adapter.connect("prompt", [], modality="audio_in_text_out")


def test_agent_uses_server_turn_taking_and_the_audio_native_prompt():
    agent = DiscreteTimeAudioNativeAgent(
        tools=[], domain_policy="POLICY", tick_duration_ms=200, provider="digiself"
    )
    assert agent.vad_config is None
    assert AUDIO_NATIVE_VOICE_INSTRUCTION in agent.system_prompt
    assert "Transcribed Speech" not in agent.system_prompt
    assert CASCADED_MODEL_INSTRUCTION not in agent.system_prompt
    assert agent.system_prompt.endswith("POLICY")


def get_order_status(order_id: str) -> str:
    """Get the status of an order.

    Args:
        order_id: The order ID.
    """
    return order_id


def test_the_agent_turns_a_call_into_messages_for_the_orchestrator(monkeypatch):
    """One call through DiscreteTimeAudioNativeAgent, as the orchestrator drives it."""
    server = FakeDigiSelf().start()
    monkeypatch.setenv("DIGISELF_REALTIME_URL", server.url)
    monkeypatch.setenv("DIGISELF_API_KEY", API_KEY)
    monkeypatch.setenv("DIGISELF_VOICE", VOICE)
    agent = DiscreteTimeAudioNativeAgent(
        tools=[Tool(get_order_status)],
        domain_policy="POLICY",
        tick_duration_ms=200,
        provider="digiself",
        language="en",
    )
    caller = UserMessage(
        role="user",
        content="",
        is_audio=True,
        audio_content=audio_bytes_to_string(SILENCE_TICK),
        audio_format=TELEPHONY_AUDIO_FORMAT,
        contains_speech=False,
    )
    try:
        state = agent.get_init_state()
        session = server.received[0]["session"]
        assert session["instructions"] == agent.system_prompt
        assert [tool["name"] for tool in session["tools"]] == ["get_order_status"]

        said, speech = "Let me check that.", tone(600)
        server.speak("r1", [(said, speech)])
        messages = []
        for _ in range(6):
            message, state = agent.get_next_chunk(state, caller)
            messages.append(message)
        spoken = [m for m in messages if m.contains_speech]
        assert 3 <= len(spoken) <= 4
        assert all(m.utterance_ids == ["r1"] for m in spoken)
        assert "".join(m.content or "" for m in messages) == said
        played = b"".join(audio_string_to_bytes(m.audio_content) for m in messages)
        assert len(played) == 6 * TICK_BYTES and telephony(speech) in played
        # What the trajectory keeps of a tick must serialize.
        assert all(m.raw_data["bytes_per_tick"] == TICK_BYTES for m in messages)

        call = tool_call("r2", "call_1", "get_order_status", '{"order_id": "#W1"}')
        server.send(created("r2"), *call, done("r2"))
        calls = []
        for _ in range(3):
            message, state = agent.get_next_chunk(state, caller)
            calls += message.tool_calls or []
        assert calls == [
            ToolCall(
                id="call_1", name="get_order_status", arguments={"order_id": "#W1"}
            )
        ]
        result = ToolMessage(id="call_1", role="tool", content="shipped")
        agent.get_next_chunk(state, caller, tool_results=result)
        server.wait_for(lambda: server.messages("response.create"))
        (output,) = server.messages("conversation.item.create")
        assert output["item"] == {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": "shipped",
        }
        assert agent.adapter.provider.session_id == SESSION_ID
        assert agent.get_usage_records() == []
    finally:
        agent.stop()
        server.stop()
    assert not agent.adapter.is_connected
