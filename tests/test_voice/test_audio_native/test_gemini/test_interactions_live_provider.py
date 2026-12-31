"""Tests for GeminiLiveProvider's Live Interactions API ("iapi") support."""

import base64
import types

import pytest
from google.genai import types as genai_types

from tau2.voice.audio_native.gemini import provider as provider_mod
from tau2.voice.audio_native.gemini.interactions_live import session as iapi_session

from .test_interactions_live_session import FakeServer, _async_test, _collect_turn

IAPI_MODEL = "models/gemini-live-duplex-1"
BIDI_MODEL = "gemini-3.1-flash-live-preview"
AUTOMATIC_VAD = provider_mod.GeminiVADConfig(mode=provider_mod.GeminiVADMode.AUTOMATIC)


@pytest.fixture(autouse=True)
def _no_protocol_env(monkeypatch):
    monkeypatch.delenv("GEMINI_LIVE_PROTOCOL", raising=False)


class TestResolveGeminiLiveProtocol:
    @pytest.mark.parametrize(
        "model, protocol, env, expected",
        [
            # An explicit protocol wins over the env var and the model default.
            ("gemini-live-duplex-1", "bidi", "iapi", "bidi"),
            (BIDI_MODEL, " IAPI ", None, "iapi"),
            # The env var wins over the model default; an empty one is ignored.
            ("gemini-live-1", None, "bidi", "bidi"),
            (BIDI_MODEL, None, "iapi", "iapi"),
            ("gemini-live-1", None, "", "iapi"),
            # Models served only by the Live Interactions API default to iapi.
            ("gemini-live-1", None, None, "iapi"),
            (IAPI_MODEL, None, None, "iapi"),
            ("Models/Gemini-Live-1", None, None, "iapi"),
            # Everything else defaults to bidi.
            (BIDI_MODEL, None, None, "bidi"),
            (None, None, None, "bidi"),
        ],
    )
    def test_resolution_order(self, monkeypatch, model, protocol, env, expected):
        if env is not None:
            monkeypatch.setenv("GEMINI_LIVE_PROTOCOL", env)
        assert provider_mod.resolve_gemini_live_protocol(model, protocol) == expected

    @pytest.mark.parametrize("protocol, env", [("websocket", None), (None, "grpc")])
    def test_unknown_protocol_raises(self, monkeypatch, protocol, env):
        if env is not None:
            monkeypatch.setenv("GEMINI_LIVE_PROTOCOL", env)
        with pytest.raises(ValueError, match="Unknown Gemini Live protocol"):
            provider_mod.resolve_gemini_live_protocol("gemini-live-1", protocol)

    def test_provider_resolves_protocol_from_model(self):
        for model, expected in ((IAPI_MODEL, "iapi"), (BIDI_MODEL, "bidi")):
            provider = provider_mod.GeminiLiveProvider(api_key="key", model=model)
            assert provider.gemini_live_protocol == expected


def test_create_iapi_session_defaults_store_false():
    provider = provider_mod.GeminiLiveProvider(api_key="key", model=IAPI_MODEL)
    sess = provider._create_iapi_session(config={})
    assert isinstance(sess, iapi_session.InteractionsLiveSession)
    assert sess._create_frame["store"] is False


@pytest.mark.parametrize(
    "attrs", [{"use_vertex_ai": True}, {"api_key": None}], ids=["vertex", "no_key"]
)
def test_create_iapi_session_requires_api_key(attrs):
    provider = provider_mod.GeminiLiveProvider(api_key="key", model=IAPI_MODEL)
    for name, value in attrs.items():
        setattr(provider, name, value)
    with pytest.raises(ValueError, match="needs GEMINI_API_KEY"):
        provider._create_iapi_session(config={})


@_async_test
async def test_connect_uses_iapi_session_for_iapi_models(monkeypatch):
    server = FakeServer()

    class _FakeServerSession(iapi_session.InteractionsLiveSession):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, connect_fn=server.connect, **kwargs)

    monkeypatch.setattr(iapi_session, "InteractionsLiveSession", _FakeServerSession)
    provider = provider_mod.GeminiLiveProvider(api_key="key", model=IAPI_MODEL)
    provider._client = None  # The google-genai client must not be used.
    await provider.connect(
        system_prompt="Be helpful.", tools=[], vad_config=AUTOMATIC_VAD
    )
    try:
        assert isinstance(provider._session, _FakeServerSession)
        create = server.creates[0]
        assert create["model"] == IAPI_MODEL
        assert create["store"] is False
        assert create["generation_config"]["audio_config"] == {
            "vad_mode": "auto",
            "input_streams": [{"id": "mic", "mime_type": "audio/pcm;rate=8000"}],
            "start_of_speech_sensitivity": "high",
        }
        assert provider._client is None
    finally:
        await provider.disconnect()


@_async_test
async def test_connect_uses_genai_live_for_bidi_models():
    captured = {}

    class _FakeBidiSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

    def fake_connect(*, model, config):
        captured.update(model=model, config=config)
        return _FakeBidiSession()

    provider = provider_mod.GeminiLiveProvider(api_key="key", model=BIDI_MODEL)
    provider._create_iapi_session = None  # Must not be called for bidi.
    provider._client = types.SimpleNamespace(
        aio=types.SimpleNamespace(live=types.SimpleNamespace(connect=fake_connect))
    )
    await provider.connect(
        system_prompt="Be helpful.", tools=[], vad_config=AUTOMATIC_VAD
    )
    try:
        assert captured["model"] == BIDI_MODEL
        aad = captured["config"].realtime_input_config.automatic_activity_detection
        assert not aad.disabled
        assert aad.start_of_speech_sensitivity == (
            genai_types.StartSensitivity.START_SENSITIVITY_HIGH
        )
    finally:
        await provider.disconnect()


@_async_test
async def test_continuous_audio_and_live_session_id_properties():
    provider = provider_mod.GeminiLiveProvider(api_key="key", model=IAPI_MODEL)
    provider.session_id = "fallback-session-id"
    assert not provider.is_continuous_audio
    assert provider.live_session_id == "fallback-session-id"

    server = FakeServer()
    async with iapi_session.InteractionsLiveSession(
        model=IAPI_MODEL, config={}, api_key="key", connect_fn=server.connect
    ) as sess:
        provider._session = sess
        assert not provider.is_continuous_audio
        assert provider.live_session_id == "int_1"
        server.sockets[0].push(
            {
                "event_type": "output.audio.append",
                "stream_id": "out_0",
                "data": base64.b64encode(b"\x01\x00").decode(),
            },
            {"event_type": "output.audio.end", "stream_id": "out_0"},
        )
        assert [m.data for m in await _collect_turn(sess)] == [b"\x01\x00"]
        assert provider.is_continuous_audio
        assert provider.live_session_id == "int_1"
