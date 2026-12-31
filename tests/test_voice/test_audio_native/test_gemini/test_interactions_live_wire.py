"""Unit tests for the Gemini Live Interactions wire-format helpers."""

import base64
import enum

import pytest

from tau2.voice.audio_native.gemini.interactions_live import wire

DEFAULT_URL = "wss://generativelanguage.googleapis.com/v1beta/interactions/live"


class _StartSensitivity(str, enum.Enum):
    """Stands in for google.genai.types.StartSensitivity."""

    START_SENSITIVITY_HIGH = "START_SENSITIVITY_HIGH"


@pytest.mark.parametrize(
    "base, expected",
    [
        (None, DEFAULT_URL),
        ("", DEFAULT_URL),
        ("https://example.com", "wss://example.com/v1beta/interactions/live"),
        ("example.com", "wss://example.com/v1beta/interactions/live"),
        (
            "ws://10.0.0.1:8080/v1beta/interactions/live",
            "ws://10.0.0.1:8080/v1beta/interactions/live",
        ),
        # A path ending in an API version keeps that version.
        ("https://example.com/v1alpha/", "wss://example.com/v1alpha/interactions/live"),
        ("example.com/v1", "wss://example.com/v1/interactions/live"),
        (
            "https://example.com/proxy",
            "wss://example.com/proxy/v1beta/interactions/live",
        ),
    ],
)
def test_resolve_ws_url(base, expected):
    assert wire.resolve_ws_url(base) == expected


@pytest.mark.parametrize("bad_url", ["ftp://example.com", "wss:///v1beta", "https://"])
def test_resolve_ws_url_rejects_invalid_scheme_and_empty_host(bad_url):
    with pytest.raises(ValueError, match="Unsupported Live Interactions"):
        wire.resolve_ws_url(bad_url)


@pytest.mark.parametrize(
    "model, expected",
    [
        (None, wire.DEFAULT_MODEL),
        ("  ", wire.DEFAULT_MODEL),
        ("gemini-live-1", "models/gemini-live-1"),
        ("models/gemini-live-duplex-1", "models/gemini-live-duplex-1"),
    ],
)
def test_normalize_model(model, expected):
    assert wire.normalize_model(model) == expected
    assert wire.normalize_model(model).startswith("models/")


def test_build_create_from_live_config():
    tools = [
        {
            "function_declarations": [
                {
                    "name": "get_reservation",
                    "description": "Look up a reservation.",
                    "parameters_json_schema": {
                        "type": "OBJECT",
                        "properties": {"r": {"$ref": "#/$defs/Res"}},
                        "$defs": {"Res": {"type": "STRING", "description": "Code"}},
                        "required": ["r"],
                    },
                }
            ]
        }
    ]
    frame = wire.build_create(
        model="gemini-live-duplex-1",
        system_instruction=wire.system_instruction_text(
            {"parts": [{"text": "Be"}, {"text": "helpful."}]}
        ),
        tools=wire.tools_from_declarations(tools),
        thinking_level="HIGH",
        input_mime_type="audio/pcm;rate=8000",
        voice="Zephyr",
        speech_language="en-US",
        start_of_speech_sensitivity=_StartSensitivity.START_SENSITIVITY_HIGH,
        enable_input_transcription=True,
        transcription_language_codes=["en-US"],
        store=False,
    )
    assert frame == {
        "event_type": "interaction.create",
        "model": "models/gemini-live-duplex-1",
        "system_instruction": "Be\n\nhelpful.",
        "store": False,
        "tools": [
            {
                "type": "function",
                "name": "get_reservation",
                "description": "Look up a reservation.",
                # $refs are inlined and OpenAPI-style upper-case types lowered.
                "parameters": {
                    "type": "object",
                    "properties": {"r": {"type": "string", "description": "Code"}},
                    "required": ["r"],
                },
            }
        ],
        "generation_config": {
            "thinking_level": "high",
            "audio_config": {
                "vad_mode": "auto",
                "input_streams": [{"id": "mic", "mime_type": "audio/pcm;rate=8000"}],
                "start_of_speech_sensitivity": "high",
            },
            "speech_config": {"speakers": [{"voice": "Zephyr", "language": "en-US"}]},
            "transcription_config": {"language_codes": ["en-US"]},
        },
    }


@pytest.mark.parametrize(
    "kwargs, key, expected",
    [
        # Manual VAD omits start_of_speech_sensitivity.
        (
            {
                "input_mime_type": "audio/pcm;rate=8000",
                "vad_mode": "manual",
                "start_of_speech_sensitivity": "HIGH",
            },
            "audio_config",
            {
                "vad_mode": "manual",
                "input_streams": [{"id": "mic", "mime_type": "audio/pcm;rate=8000"}],
            },
        ),
        ({"voice": "Zephyr"}, "speech_config", {"speakers": [{"voice": "Zephyr"}]}),
        ({"speech_language": "es-ES"}, "speech_config", None),
        ({"enable_input_transcription": True}, "transcription_config", {}),
        ({"enable_input_transcription": False}, "transcription_config", None),
    ],
)
def test_build_create_generation_config_variants(kwargs, key, expected):
    frame = wire.build_create(model="models/m", **kwargs)
    assert frame["generation_config"].get(key) == expected
    assert "store" not in frame


AUDIO = base64.b64encode(b"\x01\x02").decode()


def _delta(**delta):
    return {"event_type": "step.delta", "index": 2, "seq_num": 5, "delta": delta}


@pytest.mark.parametrize(
    "events, expected",
    [
        (
            [{"event_type": "interaction.created", "interaction_id": "i"}],
            [("created", "i")],
        ),
        (
            [_delta(type="audio", data=AUDIO, transcript="Hi")],
            [("audio", b"\x01\x02"), ("output_transcript", "Hi")],
        ),
        # Interim transcriptions and unknown delta types are skipped.
        (
            [
                _delta(type="transcription", transcription_type="interim", text="p"),
                _delta(type="thought_summary"),
            ],
            [],
        ),
        (
            [_delta(type="transcription", transcription_type="final", text="hi")],
            [("input_transcript", "hi")],
        ),
        (
            [_delta(type="transcription", voice_activity={"type": "START_OF_SPEECH"})],
            [("speech_started", None)],
        ),
        (
            [
                {
                    "event_type": "output.audio.start",
                    "stream_id": "o",
                    "mime_type": "audio/pcm;rate=24000",
                }
            ],
            [("output_audio_start", 24000)],
        ),
        (
            [{"event_type": "output.audio.append", "stream_id": "o", "data": AUDIO}],
            [("output_audio_append", b"\x01\x02")],
        ),
        (
            [{"event_type": "function_call", "id": "c2", "name": "f", "arguments": {}}],
            [("function_invocation", "c2")],
        ),
        (
            [{"event_type": "interaction.status_update", "status": "IDLE"}],
            [("status_update", "idle")],
        ),
        (
            [{"event_type": "playback_interruption", "source_step_index": 2}],
            [("playback_interruption", 2)],
        ),
        ([{"event_type": "output.interrupted"}], [("playback_interruption", None)]),
        (
            [{"event_type": "interaction.requires_reconnection"}],
            [("reconnection_required", None)],
        ),
        (
            [{"event_type": "interaction.completed", "status": {"message": "OK"}}],
            [("completed", 0)],
        ),
    ],
)
def test_parse_frame(events, expected):
    # Compare each event's kind and its most relevant payload field.
    key_field = {
        "created": "interaction_id",
        "audio": "data",
        "output_audio_append": "data",
        "output_transcript": "text",
        "input_transcript": "text",
        "output_audio_start": "sample_rate",
        "function_invocation": "call_id",
        "status_update": "status",
        "playback_interruption": "index",
        "completed": "status_code",
    }
    parsed = wire.parse_frame({"events": events})
    assert [
        (e.kind, getattr(e, key_field[e.kind]) if e.kind in key_field else None)
        for e in parsed
    ] == expected


def test_parse_step_usage_prefers_step_usage_over_cumulative():
    (event,) = wire.parse_frame(
        {
            "event_type": "step.stop",
            "index": 2,
            "step_usage": {
                "total_input_tokens": 200,
                "total_output_tokens": 100,
                "total_thought_tokens": 15,
                "input_tokens_by_modality": [{"modality": "audio", "tokens": 120}],
            },
            "usage": {"total_input_tokens": 9999},
        }
    )
    assert (event.kind, event.index) == ("step_stop", 2)
    assert event.usage == {
        "prompt_token_count": 200,
        "response_token_count": 100,
        "thoughts_token_count": 15,
        "prompt_tokens_details": [{"modality": "AUDIO", "token_count": 120}],
    }
