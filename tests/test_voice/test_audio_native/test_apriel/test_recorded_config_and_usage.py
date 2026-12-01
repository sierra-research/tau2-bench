"""Regression coverage for late model resolution and saved Apriel usage."""

import asyncio
import io

import pytest
from dotenv import load_dotenv

from tau2 import cli
from tau2.config import DEFAULT_APRIEL_MODEL
from tau2.data_model.run_config import AudioNativeConfig
from tau2.voice.audio_native.adapter import create_adapter
from tau2.voice.audio_native.apriel.discrete_time_adapter import (
    DiscreteTimeAprielAdapter,
)
from tau2.voice.audio_native.apriel.events import parse_realtime_event


@pytest.fixture
def apriel_env(monkeypatch):
    monkeypatch.setenv("APRIEL_REALTIME_API_KEY", "test-key")
    monkeypatch.setenv("APRIEL_REALTIME_BASE_URL", "wss://apriel.example/v1/realtime")
    monkeypatch.delenv("APRIEL_MODEL_NAME", raising=False)


def test_late_dotenv_model_is_recorded_and_used(apriel_env, monkeypatch):
    # All tau modules above were imported before this dotenv file was loaded.
    monkeypatch.setenv("APRIEL_MODEL_NAME", "before-dotenv")
    load_dotenv(stream=io.StringIO("APRIEL_MODEL_NAME=endpoint-model\n"), override=True)
    config = AudioNativeConfig(provider="apriel")
    adapter, model = create_adapter(
        provider="apriel", tick_duration_ms=200, model=config.model
    )
    assert DEFAULT_APRIEL_MODEL == "Apriel-Voice-27B-Preview"
    assert (
        config.model
        == adapter.model
        == adapter.provider.model
        == model
        == "endpoint-model"
    )

    saved = config.model_dump_json()
    monkeypatch.setenv("APRIEL_MODEL_NAME", "different-endpoint-model")
    assert AudioNativeConfig.model_validate_json(saved).model == "endpoint-model"
    direct, label = create_adapter(provider="apriel", tick_duration_ms=200)
    assert direct.provider.model == label == "different-endpoint-model"


def test_default_model_without_environment(apriel_env):
    config = AudioNativeConfig(provider="apriel")
    adapter = DiscreteTimeAprielAdapter(tick_duration_ms=200, send_audio_instant=True)
    assert (
        config.model == adapter.model == adapter.provider.model == DEFAULT_APRIEL_MODEL
    )


@pytest.mark.parametrize("explicit", [None, "cli-selected-model"])
def test_cli_records_effective_model(apriel_env, monkeypatch, explicit):
    monkeypatch.setenv("APRIEL_MODEL_NAME", "dotenv-selected-model")
    argv = [
        "tau2",
        "run",
        "--benchmark",
        "none",
        "--domain",
        "airline",
        "--audio-native",
        "--audio-native-provider",
        "apriel",
    ]
    if explicit is not None:
        argv += ["--audio-native-model", explicit]
    monkeypatch.setattr("sys.argv", argv)
    configs = []
    monkeypatch.setattr(cli, "run_domain", configs.append)
    cli.main()
    assert configs[0].audio_native_config.model == (explicit or "dotenv-selected-model")


def response_done(event_id, response_id="r1", status="completed"):
    return parse_realtime_event(
        {
            "type": "response.done",
            "event_id": event_id,
            "response": {
                "id": response_id,
                "status": status,
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "input_token_details": {"audio_tokens": 80},
                    "output_token_details": {"audio_tokens": 15},
                },
            },
        }
    )


def test_tick_usage_is_saved_once_and_survives_session_reset(apriel_env, monkeypatch):
    adapter = DiscreteTimeAprielAdapter(
        tick_duration_ms=200, send_audio_instant=True, model="recorded-model"
    )
    events = [response_done("e1")]

    async def execute_tick(user_audio, result, tick_start):
        for event in events:
            await adapter._tick_runner._process_event(result, event)

    monkeypatch.setattr(adapter._tick_runner, "execute_tick", execute_tick)

    async def run():
        first = await adapter._async_run_tick(b"\xff" * 1600, 0)
        assert len(first.usage_records) == 1
        record = first.usage_records[0]
        assert (record.provider, record.model, record.scope_id) == (
            "apriel",
            "recorded-model",
            "r1",
        )
        assert (record.input_tokens, record.output_tokens) == (100, 20)
        assert (record.input_audio_tokens, record.output_audio_tokens) == (80, 15)
        events[:] = [response_done("e2")]
        duplicate = await adapter._async_run_tick(b"\xff" * 1600, 1)
        assert duplicate.usage_records == []
        assert len(adapter.get_usage_records()) == 1

        adapter.clear_buffers()
        assert len(adapter.get_usage_records()) == 1
        events[:] = [response_done("e3")]
        new_session = await adapter._async_run_tick(b"\xff" * 1600, 0)
        assert len(new_session.usage_records) == 1
        assert len(adapter.get_usage_records()) == 2

    asyncio.run(run())


def test_usage_is_retained_when_the_tick_fails(apriel_env, monkeypatch):
    adapter = DiscreteTimeAprielAdapter(tick_duration_ms=200, send_audio_instant=True)

    async def execute_tick(user_audio, result, tick_start):
        await adapter._tick_runner._process_event(
            result, response_done("e1", status="failed")
        )
        raise ConnectionError("socket closed after final usage")

    monkeypatch.setattr(adapter._tick_runner, "execute_tick", execute_tick)
    with pytest.raises(ConnectionError):
        asyncio.run(adapter._async_run_tick(b"\xff" * 1600, 0))
    records = adapter.get_usage_records()
    assert len(records) == 1
    assert records[0].input_tokens == 100
