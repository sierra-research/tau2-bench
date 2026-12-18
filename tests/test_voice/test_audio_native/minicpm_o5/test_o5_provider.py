"""Offline tests for the O5 audio-native provider.

These tests verify the provider's wire-protocol encoding without
connecting to a real endpoint.
"""

import json

import pytest

from tau2.voice.audio_native.minicpm_o5.provider import O5RealtimeProvider


class TestO5WireProtocol:
    """Test frame construction and protocol details."""

    def test_provider_requires_url(self):
        with pytest.raises(ValueError, match="TAU2_O5_URL"):
            O5RealtimeProvider(url="", api_key="test-token")

    def test_provider_requires_token(self):
        with pytest.raises(ValueError, match="TAU2_O5_GATEWAY_TOKEN"):
            O5RealtimeProvider(url="wss://example.com/realtime", api_key="")

    def test_provider_accepts_valid_config(self):
        p = O5RealtimeProvider(
            url="wss://example.com/realtime",
            api_key="test-token",
            model="test-model",
        )
        assert p.url == "wss://example.com/realtime"
        assert p.model == "test-model"

    def test_url_appends_mode_audio(self):
        p = O5RealtimeProvider(
            url="wss://example.com/v1/realtime",
            api_key="t",
        )
        assert "mode=audio" in p._url()

    def test_url_preserves_existing_query(self):
        p = O5RealtimeProvider(
            url="wss://example.com/v1/realtime?foo=bar",
            api_key="t",
        )
        u = p._url()
        assert "foo=bar" in u
        assert "mode=audio" in u

    def test_protocol_version_default(self):
        import os
        os.environ.pop("TAU2_O5_PROTOCOL", None)
        p = O5RealtimeProvider(
            url="wss://example.com/realtime",
            api_key="t",
        )
        assert p.protocol_version == "5"

    def test_tools_wire_format(self):
        """Tool definitions should be OpenAI-schema compatible."""
        p = O5RealtimeProvider(
            url="wss://example.com/realtime",
            api_key="t",
        )

        class FakeTool:
            def __init__(self, name):
                self.openai_schema = {
                    "type": "function",
                    "function": {
                        "name": name,
                        "parameters": {"type": "object", "properties": {}},
                    },
                }

        tools = [FakeTool("get_user_details"), FakeTool("cancel_reservation")]
        wire = p._tools_wire(tools)
        assert len(wire) == 2
        assert wire[0]["function"]["name"] == "get_user_details"


class TestO5AdapterFactory:
    """Test the adapter is registered correctly."""

    def test_provider_in_choices(self):
        import argparse

        from tau2.cli import add_run_args

        parser = argparse.ArgumentParser()
        add_run_args(parser)
        action = next(
            a for a in parser._actions if "--audio-native-provider" in a.option_strings
        )
        assert "minicpm_o5" in action.choices

        import tau2.voice.audio_native.adapter as adapter_mod

        # The factory should have an o5 branch
        import inspect
        src = inspect.getsource(adapter_mod.create_adapter)
        assert '"minicpm_o5"' in src

    def test_provider_in_config_literal(self):
        from tau2.data_model.run_config import AudioNativeConfig

        config = AudioNativeConfig(provider="minicpm_o5")
        assert config.provider == "minicpm_o5"

    def test_provider_in_default_models(self):
        from tau2.config import DEFAULT_AUDIO_NATIVE_MODELS
        assert "minicpm_o5" in DEFAULT_AUDIO_NATIVE_MODELS
