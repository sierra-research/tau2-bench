"""JSON wire format of the Gemini API Live Interactions WebSocket.

Pure functions that build client frames for, and parse server frames from,
`wss://<host>/v1beta/interactions/live`.
"""

import base64
import copy
import dataclasses
import re
import urllib.parse
from typing import Any, Iterable, Mapping, Optional

DEFAULT_HOST = "generativelanguage.googleapis.com"
DEFAULT_MODEL = "models/gemini-3.8-live-extended-thinking"
DEFAULT_THINKING_LEVEL = "low"
API_VERSION = "v1beta"
LIVE_PATH = f"/{API_VERSION}/interactions/live"
# ID of the single input audio stream declared in `interaction.create` /
# `input.audio.start` and referenced by each `input.audio.append`.
INPUT_STREAM_ID = "mic"

_API_VERSIONS = ("v1alpha", "v1beta", "v1")
_SOS_SENSITIVITY_MAP = {
    "HIGH": "high",
    "START_SENSITIVITY_HIGH": "high",
    "START_OF_SPEECH_SENSITIVITY_HIGH": "high",
    "LOW": "low",
    "START_SENSITIVITY_LOW": "low",
    "START_OF_SPEECH_SENSITIVITY_LOW": "low",
}


def resolve_ws_url(base: Optional[str]) -> str:
    """Returns the Live Interactions WebSocket URL for `base`.

    Args:
        base: None or empty string (defaults to `generativelanguage.googleapis.com`),
            a bare host, or an http(s):// or ws(s):// URL. Without an
            `/interactions/live` path, `/interactions/live` is appended to a path
            that ends in an API version (e.g. `/v1alpha`) and
            `/v1beta/interactions/live` to any other path.
    """
    base = (base or "").strip()
    if not base:
        return f"wss://{DEFAULT_HOST}{LIVE_PATH}"
    if "://" not in base:
        base = f"wss://{base}"
    parsed = urllib.parse.urlparse(base)
    scheme = {"https": "wss", "http": "ws"}.get(parsed.scheme, parsed.scheme)
    if scheme not in ("ws", "wss") or not parsed.hostname:
        raise ValueError(f"Unsupported Live Interactions URL: {base}")
    path = parsed.path.rstrip("/")
    if "/interactions/live" not in path:
        if path.rsplit("/", 1)[-1] in _API_VERSIONS:
            path = f"{path}/interactions/live"
        else:
            path = f"{path}{LIVE_PATH}"
    return urllib.parse.urlunparse(parsed._replace(scheme=scheme, path=path))


def normalize_model(model: Optional[str]) -> str:
    """Returns `model` with a `models/` prefix (default model if empty)."""
    model = (model or "").strip() or DEFAULT_MODEL
    return model if model.startswith("models/") else f"models/{model}"


def normalize_start_of_speech_sensitivity(value: Any) -> Optional[str]:
    """Normalizes a start-of-speech sensitivity enum or string to `"high"`/`"low"`.

    Returns None when unset or unspecified.
    """
    if value is None:
        return None
    raw = str(getattr(value, "value", value)).strip().upper()
    if not raw or raw.endswith("UNSPECIFIED"):
        return None
    return _SOS_SENSITIVITY_MAP.get(raw)


def _lower_type(value: Any) -> Any:
    if isinstance(value, str):
        return value.lower()
    if isinstance(value, list):
        return [v.lower() if isinstance(v, str) else v for v in value]
    return value


# Keywords whose values are JSON data rather than schemas.
_DATA_KEYWORDS = frozenset({"const", "default", "enum", "example", "examples"})
# Keywords whose values map names (not keywords) to schemas.
_NAMED_SCHEMAS_KEYWORDS = frozenset({"properties", "patternProperties"})
# Keywords dropped from the output: definition containers (inlined instead).
_DROPPED_KEYWORDS = frozenset({"$defs", "definitions"})


def normalize_json_schema(schema: Any) -> Any:
    """Returns a copy of a tool's JSON schema in the form the server accepts.

    tau2 tool schemas come from pydantic and may use `$defs`/`$ref`; other
    sources may use OpenAPI-style upper-case types. This:
    - inlines local `$ref`s (any `#/...` JSON pointer, so `$defs` nested below
      the root resolve too) and drops refs that can't be resolved or are
      recursive;
    - drops `$defs`/`definitions` containers, and boolean
      `additionalProperties`: the server rejects `true`, and `false` is its
      default. An `additionalProperties` schema (a `dict[str, T]` value type) is
      kept;
    - lower-cases `type` values (`OBJECT` -> `object`).
    Property names under `properties` are never treated as keywords, and data
    values (`enum`, `default`, ...) are copied as is.

    Args:
        schema: A JSON schema (dict) or any other JSON value.
    """
    if not isinstance(schema, Mapping):
        return schema
    root = schema

    def _lookup(ref: str) -> Optional[Mapping[str, Any]]:
        node: Any = root
        for token in ref[2:].split("/"):
            token = urllib.parse.unquote(token).replace("~1", "/").replace("~0", "~")
            if isinstance(node, Mapping) and token in node:
                node = node[token]
            elif isinstance(node, list) and token.isdigit() and int(token) < len(node):
                node = node[int(token)]
            else:
                return None
        return node if isinstance(node, Mapping) else None

    def _schema(node: Any, seen: tuple[str, ...]) -> Any:
        if isinstance(node, list):
            return [_schema(item, seen) for item in node]
        if not isinstance(node, Mapping):
            return node
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/") and ref not in seen:
            target = _lookup(ref)
            if target is not None:
                merged = {**target, **{k: v for k, v in node.items() if k != "$ref"}}
                return _schema(merged, seen + (ref,))
        result = {}
        for key, value in node.items():
            if key == "$ref" or key in _DROPPED_KEYWORDS:
                continue
            if key == "additionalProperties" and isinstance(value, bool):
                continue
            if key == "type":
                result[key] = _lower_type(value)
            elif key in _DATA_KEYWORDS:
                result[key] = copy.deepcopy(value)
            elif key in _NAMED_SCHEMAS_KEYWORDS and isinstance(value, Mapping):
                result[key] = {name: _schema(sub, seen) for name, sub in value.items()}
            else:
                result[key] = _schema(value, seen)
        return result

    return _schema(schema, ())


def get_field(obj: Any, *names: str) -> Any:
    """Returns the first present attribute or key of `obj` among `names`."""
    for name in names:
        if isinstance(obj, Mapping):
            if obj.get(name) is not None:
                return obj[name]
        elif getattr(obj, name, None) is not None:
            return getattr(obj, name)
    return None


def _to_plain(value: Any) -> Any:
    """Converts pydantic models (google-genai types) to plain JSON values."""
    if hasattr(value, "model_dump"):
        return value.model_dump(exclude_none=True, mode="json")
    return value


def system_instruction_text(system_instruction: Any) -> str:
    """Returns the text of a google-genai `system_instruction` value."""
    if system_instruction is None:
        return ""
    if isinstance(system_instruction, str):
        return system_instruction
    parts = get_field(system_instruction, "parts") or []
    texts = [get_field(part, "text") for part in parts]
    return "\n\n".join(t for t in texts if t)


def tools_from_declarations(tools: Optional[Iterable[Any]]) -> list[dict[str, Any]]:
    """Converts google-genai `Tool`s to Live Interactions function tools.

    Args:
        tools: `LiveConnectConfig.tools`: `types.Tool`s (or dicts) whose
            `function_declarations` carry `parameters_json_schema` (JSON Schema, as
            tau2's GeminiLiveProvider sends them) or `parameters`.

    Returns:
        `[{"type": "function", "name", "description", "parameters"}]`.
    """
    result = []
    for tool in tools or []:
        for decl in get_field(tool, "function_declarations") or []:
            name = get_field(decl, "name")
            if not name:
                continue
            params = get_field(decl, "parameters_json_schema", "parametersJsonSchema")
            if params is None:
                params = get_field(decl, "parameters")
            function: dict[str, Any] = {"type": "function", "name": name}
            description = get_field(decl, "description")
            if description:
                function["description"] = description
            if params is not None:
                function["parameters"] = normalize_json_schema(_to_plain(params))
            result.append(function)
    return result


def build_create(
    *,
    model: Optional[str],
    system_instruction: str = "",
    tools: Optional[list[dict[str, Any]]] = None,
    thinking_level: Optional[str] = None,
    input_mime_type: Optional[str] = None,
    voice: Optional[str] = None,
    speech_language: Optional[str] = None,
    vad_mode: Optional[str] = None,
    start_of_speech_sensitivity: Any = None,
    enable_input_transcription: bool = False,
    transcription_language_codes: Optional[Iterable[str]] = None,
    store: Optional[bool] = None,
) -> dict[str, Any]:
    """Builds the `interaction.create` frame (a ModelInteraction).

    Args:
        model: Model name; `models/` is prepended if missing.
        system_instruction: System instruction text.
        tools: Function tools from `tools_from_declarations`.
        thinking_level: "minimal", "low", "medium" or "high". Defaults to "low".
        input_mime_type: Mime type of `input.audio.append` audio, e.g.
            "audio/pcm;rate=8000".
        voice: Optional prebuilt voice name.
        speech_language: Optional BCP-47 speech output language code paired with
            `voice`.
        vad_mode: Optional voice activity detection mode ("auto" or "manual").
        start_of_speech_sensitivity: Optional start-of-speech sensitivity ("high"
            or "low", or `types.StartSensitivity` enum). Ignored when `vad_mode`
            is "manual".
        enable_input_transcription: Whether to include `transcription_config` even
            when no language hints are given (enables auto-detect ASR).
        transcription_language_codes: Optional BCP-47 language hint list for input
            audio transcription.
        store: Optional explicit `store` flag (e.g. `False` for stateless
            continuous-audio live sessions). Omitted when `None`.
    """
    generation_config: dict[str, Any] = {
        "thinking_level": (thinking_level or DEFAULT_THINKING_LEVEL).lower(),
    }
    normalized_vad = (vad_mode or "").strip().lower() or None
    normalized_sos = normalize_start_of_speech_sensitivity(start_of_speech_sensitivity)
    if input_mime_type or normalized_vad or normalized_sos:
        resolved_vad = normalized_vad or "auto"
        audio_config: dict[str, Any] = {"vad_mode": resolved_vad}
        if input_mime_type:
            audio_config["input_streams"] = [
                {"id": INPUT_STREAM_ID, "mime_type": input_mime_type}
            ]
        # Manual VAD disables automatic activity detection; omit auto-VAD knobs.
        if resolved_vad != "manual" and normalized_sos:
            audio_config["start_of_speech_sensitivity"] = normalized_sos
        generation_config["audio_config"] = audio_config

    if voice:
        speaker: dict[str, Any] = {"voice": voice}
        if speech_language:
            speaker["language"] = speech_language
        generation_config["speech_config"] = {"speakers": [speaker]}

    codes = [
        str(code).strip()
        for code in (transcription_language_codes or ())
        if str(code).strip()
    ]
    if codes:
        generation_config["transcription_config"] = {"language_codes": codes}
    elif enable_input_transcription:
        generation_config["transcription_config"] = {}

    frame: dict[str, Any] = {
        "event_type": "interaction.create",
        "model": normalize_model(model),
        "generation_config": generation_config,
    }
    if store is not None:
        frame["store"] = bool(store)
    if system_instruction:
        frame["system_instruction"] = system_instruction
    if tools:
        frame["tools"] = tools
    return frame


def build_connect(
    interaction_id: str, next_output_seq_num: Optional[int] = None
) -> dict[str, Any]:
    """Builds the `interaction.connect` frame that reattaches to a session."""
    frame: dict[str, Any] = {
        "event_type": "interaction.connect",
        "id": interaction_id,
    }
    if next_output_seq_num is not None:
        frame["next_output_seq_num"] = next_output_seq_num
    return frame


def build_audio_start(
    mime_type: str, stream_id: str = INPUT_STREAM_ID
) -> dict[str, Any]:
    """Builds an `input.audio.start` frame."""
    frame: dict[str, Any] = {
        "event_type": "input.audio.start",
        "mime_type": mime_type,
    }
    if stream_id:
        frame["stream_id"] = stream_id
    return frame


def build_audio_append(data: bytes, stream_id: str = INPUT_STREAM_ID) -> dict[str, Any]:
    """Builds an `input.audio.append` frame."""
    frame: dict[str, Any] = {"event_type": "input.audio.append"}
    if stream_id:
        frame["stream_id"] = stream_id
    frame["data"] = base64.b64encode(data).decode("ascii")
    return frame


def build_audio_stop(stream_id: str = INPUT_STREAM_ID) -> dict[str, Any]:
    """Builds an `input.audio.stop` frame."""
    frame: dict[str, Any] = {"event_type": "input.audio.stop"}
    if stream_id:
        frame["stream_id"] = stream_id
    return frame


def build_function_result(call_id: str, name: str, response: Any) -> dict[str, Any]:
    """Builds a `function_result` frame.

    Args:
        call_id: The `call_id` of the `function_invocation`.
        name: The function name.
        response: tau2's response payload, `{"output": ...}` or `{"error": ...}`.
    """
    response = _to_plain(response)
    is_error = isinstance(response, Mapping) and bool(response.get("error"))
    return {
        "event_type": "function_result",
        "call_id": call_id,
        "name": name,
        "is_error": is_error,
        "result": response if response is not None else {},
    }


def build_complete() -> dict[str, Any]:
    """Builds the `interaction.complete` frame."""
    return {"event_type": "interaction.complete"}


@dataclasses.dataclass
class WireEvent:
    """A server event, reduced to what the tau2 Gemini provider needs.

    Attributes:
        kind: One of "created", "connected", "step_start", "audio",
            "output_transcript", "input_transcript", "speech_started",
            "function_invocation", "step_stop", "playback_interruption",
            "usage", "output_audio_start", "output_audio_append",
            "output_audio_end", "transcript_start", "transcript_delta",
            "transcript_stop", "status_update", "reconnection_required",
            "cancelled", "completed", "error".
        seq_num: Server event sequence number, when present.
        index: Step index for step events.
        step_type: `step.type` for "step_start".
        role: `step.role` for "step_start" (content steps), when present.
        data: Audio bytes for "audio" / "output_audio_append".
        sample_rate: Audio sample rate for "audio" / "output_audio_*", when present.
        text: Transcript text, or the error message.
        call_id: Call ID for "function_invocation".
        name: Function name for "function_invocation".
        arguments: Function arguments for "function_invocation".
        interaction_id: Interaction ID for "created" / "status_update".
        status_code: Status code for "completed"/"error" (0 or "" when OK).
        usage: Normalized token usage dict for "step_stop", "usage", or
            "completed" when present.
        stream_id: Stream ID for "output_audio_*" / "transcript_start" /
            "playback_interruption", when present.
        transcript_id: Transcript ID for "transcript_*", when present.
        source: Speaker source ("user" or "model") for "transcript_start".
        status: Lower-case interaction status for "status_update" (e.g.
            "in_progress", "requires_action", "idle").
    """

    kind: str
    seq_num: Optional[int] = None
    index: Optional[int] = None
    step_type: Optional[str] = None
    role: Optional[str] = None
    data: Optional[bytes] = None
    sample_rate: Optional[int] = None
    text: Optional[str] = None
    call_id: Optional[str] = None
    name: Optional[str] = None
    arguments: Optional[dict[str, Any]] = None
    interaction_id: Optional[str] = None
    status_code: Any = None
    usage: Optional[dict[str, Any]] = None
    stream_id: Optional[str] = None
    transcript_id: Optional[str] = None
    source: Optional[str] = None
    status: Optional[str] = None


_MIME_RATE_RE = re.compile(r"(?:^|;)\s*rate\s*=\s*(\d+)", re.IGNORECASE)


def _sample_rate_from_mime_type(mime_type: Any) -> Optional[int]:
    """Extracts a positive integer sample rate from a MIME type parameter."""
    if not isinstance(mime_type, str):
        return None
    match = _MIME_RATE_RE.search(mime_type)
    if not match:
        return None
    rate = int(match.group(1))
    return rate if rate > 0 else None


def _seq_num(msg: Mapping[str, Any]) -> Optional[int]:
    value = msg.get("seq_num")
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _int_field(mapping: Mapping[str, Any], *names: str) -> Optional[int]:
    for name in names:
        if name in mapping and mapping[name] is not None:
            value = mapping[name]
            if isinstance(value, bool):
                continue
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
    return None


def _parse_modality_tokens(entries: Any) -> Optional[list[dict[str, Any]]]:
    """Normalizes a list of Interactions or Gemini modality token entries."""
    if not isinstance(entries, list):
        return None
    parsed: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        modality = entry.get("modality")
        token_count = _int_field(entry, "tokens", "token_count", "tokenCount")
        if modality is None and token_count is None:
            continue
        modality_str = (
            str(modality).strip().upper().split(".")[-1]
            if modality is not None
            else None
        )
        parsed.append({"modality": modality_str, "token_count": token_count})
    return parsed or None


def parse_usage(raw: Any) -> Optional[dict[str, Any]]:
    """Normalizes an Interactions `Usage` or Gemini `usage_metadata` dict.

    Args:
        raw: Raw `Usage` or `usage_metadata` mapping from a server frame.

    Returns:
        A dict keyed by Gemini `UsageMetadata` field names, or None when `raw`
        is not a mapping or carries no token counts.
    """
    if not isinstance(raw, Mapping):
        return None
    prompt_tokens = _int_field(
        raw,
        "total_input_tokens",
        "totalInputTokens",
        "prompt_token_count",
        "promptTokenCount",
    )
    response_tokens = _int_field(
        raw,
        "total_output_tokens",
        "totalOutputTokens",
        "response_token_count",
        "responseTokenCount",
        "candidates_token_count",
        "candidatesTokenCount",
    )
    cached_tokens = _int_field(
        raw,
        "total_cached_tokens",
        "totalCachedTokens",
        "cached_content_token_count",
        "cachedContentTokenCount",
    )
    thought_tokens = _int_field(
        raw,
        "total_thought_tokens",
        "totalThoughtTokens",
        "thoughts_token_count",
        "thoughtsTokenCount",
    )
    total_tokens = _int_field(
        raw,
        "total_tokens",
        "totalTokens",
        "total_token_count",
        "totalTokenCount",
    )
    prompt_details = _parse_modality_tokens(
        get_field(
            raw,
            "input_tokens_by_modality",
            "inputTokensByModality",
            "prompt_tokens_details",
            "promptTokensDetails",
        )
    )
    response_details = _parse_modality_tokens(
        get_field(
            raw,
            "output_tokens_by_modality",
            "outputTokensByModality",
            "response_tokens_details",
            "responseTokensDetails",
            "candidates_tokens_details",
            "candidatesTokensDetails",
        )
    )
    result: dict[str, Any] = {}
    if prompt_tokens is not None:
        result["prompt_token_count"] = prompt_tokens
    if response_tokens is not None:
        result["response_token_count"] = response_tokens
    if cached_tokens is not None:
        result["cached_content_token_count"] = cached_tokens
    if thought_tokens is not None:
        result["thoughts_token_count"] = thought_tokens
    if total_tokens is not None:
        result["total_token_count"] = total_tokens
    if prompt_details is not None:
        result["prompt_tokens_details"] = prompt_details
    if response_details is not None:
        result["response_tokens_details"] = response_details
    return result or None


def _extract_usage(msg: Mapping[str, Any], *keys: str) -> Optional[dict[str, Any]]:
    for key in keys:
        parsed = parse_usage(msg.get(key))
        if parsed is not None:
            return parsed
    return None


def _parse_delta(
    delta: Mapping[str, Any], index: Optional[int], seq: Optional[int]
) -> list[WireEvent]:
    """Parses a `step.delta` payload."""
    delta_type = delta.get("type")
    events = []
    if delta_type == "audio":
        if delta.get("data"):
            events.append(
                WireEvent(
                    kind="audio",
                    seq_num=seq,
                    index=index,
                    data=base64.b64decode(delta["data"]),
                    sample_rate=delta.get("sample_rate"),
                )
            )
        if delta.get("transcript"):
            events.append(
                WireEvent(
                    kind="output_transcript",
                    seq_num=seq,
                    index=index,
                    text=delta["transcript"],
                )
            )
    elif delta_type == "text" and delta.get("text"):
        events.append(
            WireEvent(
                kind="output_transcript",
                seq_num=seq,
                index=index,
                text=delta["text"],
            )
        )
    elif delta_type == "transcription":
        # Accept both lower-case and upper-case enum strings.
        activity = (delta.get("voice_activity") or {}).get("type") or ""
        if activity.upper() in ("SPEECH_STARTED", "START_OF_SPEECH", "ACTIVITY_START"):
            events.append(WireEvent(kind="speech_started", seq_num=seq, index=index))
        transcription_type = (delta.get("transcription_type") or "").upper()
        if delta.get("text") and transcription_type in ("", "FINAL"):
            events.append(
                WireEvent(
                    kind="input_transcript",
                    seq_num=seq,
                    index=index,
                    text=delta["text"],
                )
            )
    return events


def parse_frame(msg: Any) -> list[WireEvent]:
    """Parses one server JSON frame (already `json.loads`-ed) into events.

    Unknown frames and fields this client does not use (such as thought
    summaries or tool-call step echoes that duplicate `function_invocation`)
    yield no events.

    Args:
        msg: The decoded frame.
    """
    if not isinstance(msg, Mapping):
        return []
    if isinstance(msg.get("events"), list):
        events = []
        for sub in msg["events"]:
            events.extend(parse_frame(sub))
        return events

    event_type = msg.get("event_type") or ""
    seq = _seq_num(msg)
    index = msg.get("index")

    if event_type == "interaction.created":
        return [
            WireEvent(
                kind="created",
                seq_num=seq,
                interaction_id=msg.get("interaction_id") or msg.get("id"),
            )
        ]
    if event_type in ("interaction.connected", "interaction.reconnected"):
        return [WireEvent(kind="connected", seq_num=seq)]
    if event_type == "step.start":
        step = msg.get("step") or {}
        return [
            WireEvent(
                kind="step_start",
                seq_num=seq,
                index=index,
                step_type=step.get("type"),
                role=step.get("role"),
            )
        ]
    if event_type == "step.delta":
        return _parse_delta(msg.get("delta") or {}, index, seq)
    is_sub_interaction = bool(
        msg.get("sub_interaction_id") or msg.get("subInteractionId")
    )
    if event_type == "step.stop":
        usage = (
            None
            if is_sub_interaction
            else _extract_usage(msg, "step_usage", "stepUsage")
        )
        return [WireEvent(kind="step_stop", seq_num=seq, index=index, usage=usage)]
    if event_type == "usage_update":
        if is_sub_interaction:
            return []
        usage = (
            _extract_usage(
                msg,
                "usage_update",
                "usageUpdate",
                "usage_metadata",
                "usageMetadata",
            )
            or parse_usage(msg)
            or _extract_usage(msg, "usage")
        )
        if usage is not None:
            return [WireEvent(kind="usage", seq_num=seq, usage=usage)]
        return []
    if event_type in (
        "playback_interruption",
        "output.interrupted",
        "interaction.interrupted",
    ):
        step_idx = msg.get("source_step_index")
        if step_idx is None:
            step_idx = index
        return [
            WireEvent(
                kind="playback_interruption",
                seq_num=seq,
                index=step_idx,
                stream_id=msg.get("stream_id") or None,
            )
        ]
    if event_type == "output.audio.start":
        return [
            WireEvent(
                kind="output_audio_start",
                seq_num=seq,
                stream_id=msg.get("stream_id") or None,
                sample_rate=_sample_rate_from_mime_type(msg.get("mime_type")),
            )
        ]
    if event_type == "output.audio.append":
        if not msg.get("data"):
            return []
        sample_rate = msg.get("sample_rate")
        if sample_rate is None:
            sample_rate = _sample_rate_from_mime_type(msg.get("mime_type"))
        return [
            WireEvent(
                kind="output_audio_append",
                seq_num=seq,
                stream_id=msg.get("stream_id") or None,
                data=base64.b64decode(msg["data"]),
                sample_rate=sample_rate,
            )
        ]
    if event_type in ("output.audio.end", "output.audio.stop"):
        return [
            WireEvent(
                kind="output_audio_end",
                seq_num=seq,
                stream_id=msg.get("stream_id") or None,
            )
        ]
    if event_type == "output.transcript.start":
        source = (msg.get("source") or "").strip().lower() or None
        return [
            WireEvent(
                kind="transcript_start",
                seq_num=seq,
                transcript_id=msg.get("transcript_id") or None,
                stream_id=msg.get("stream_id") or None,
                source=source,
            )
        ]
    if event_type == "output.transcript.delta":
        transcription_type = (msg.get("transcription_type") or "").upper()
        text = msg.get("text")
        if text and transcription_type in ("", "FINAL"):
            return [
                WireEvent(
                    kind="transcript_delta",
                    seq_num=seq,
                    transcript_id=msg.get("transcript_id") or None,
                    text=text,
                )
            ]
        return []
    if event_type in ("output.transcript.stop", "output.transcript.end"):
        return [
            WireEvent(
                kind="transcript_stop",
                seq_num=seq,
                transcript_id=msg.get("transcript_id") or None,
            )
        ]
    if event_type == "interaction.status_update":
        status = (msg.get("status") or "").strip().lower() or None
        return [
            WireEvent(
                kind="status_update",
                seq_num=seq,
                interaction_id=msg.get("interaction_id") or None,
                status=status,
            )
        ]
    if event_type in (
        "interaction.requires_reconnection",
        "interaction.reconnection_required",
        "reconnection_required",
    ):
        return [WireEvent(kind="reconnection_required", seq_num=seq)]
    if event_type in ("function_invocation", "function_call"):
        arguments = msg.get("arguments")
        return [
            WireEvent(
                kind="function_invocation",
                seq_num=seq,
                call_id=msg.get("call_id") or msg.get("id") or "",
                name=msg.get("name") or "",
                arguments=dict(arguments) if isinstance(arguments, Mapping) else {},
            )
        ]
    if event_type == "interaction.cancelled":
        return [WireEvent(kind="cancelled", seq_num=seq)]
    if event_type == "interaction.completed":
        status = msg.get("status") or {}
        usage = _extract_usage(msg, "usage", "usage_metadata", "usageMetadata")
        if usage is None and isinstance(msg.get("interaction"), Mapping):
            usage = _extract_usage(
                msg["interaction"], "usage", "usage_metadata", "usageMetadata"
            )
        return [
            WireEvent(
                kind="completed",
                seq_num=seq,
                status_code=status.get("code", 0),
                text=status.get("message"),
                usage=usage,
            )
        ]
    if event_type == "error":
        error = msg.get("error") or {}
        return [
            WireEvent(
                kind="error",
                seq_num=seq,
                status_code=error.get("code", ""),
                text=error.get("message") or str(error),
            )
        ]
    return []
