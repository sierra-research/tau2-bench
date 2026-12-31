"""Duck-typed google-genai Live server messages.

`GeminiLiveProvider._parse_response` reads `LiveServerMessage` attributes
(`data`, `tool_call.function_calls`, `server_content.*`, ...). The Live
Interactions session yields these lightweight equivalents so the provider and
adapter work unchanged.
"""

import dataclasses
from typing import Any, Optional


@dataclasses.dataclass
class Transcription:
    text: str = ""


@dataclasses.dataclass
class ServerContent:
    interrupted: bool = False
    turn_complete: bool = False
    output_transcription: Optional[Transcription] = None
    input_transcription: Optional[Transcription] = None


@dataclasses.dataclass
class FunctionCall:
    id: str = ""
    name: str = ""
    args: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class ToolCall:
    function_calls: list[FunctionCall] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class ModalityTokenCount:
    modality: Optional[str] = None
    token_count: Optional[int] = None


@dataclasses.dataclass
class UsageMetadata:
    prompt_token_count: Optional[int] = None
    response_token_count: Optional[int] = None
    cached_content_token_count: Optional[int] = None
    thoughts_token_count: Optional[int] = None
    total_token_count: Optional[int] = None
    prompt_tokens_details: Optional[list[ModalityTokenCount]] = None
    response_tokens_details: Optional[list[ModalityTokenCount]] = None


@dataclasses.dataclass
class VoiceActivity:
    voice_activity_type: Optional[str] = None


@dataclasses.dataclass
class LiveServerMessage:
    """Subset of `google.genai.types.LiveServerMessage` used by tau2."""

    data: Optional[bytes] = None
    tool_call: Optional[ToolCall] = None
    server_content: Optional[ServerContent] = None
    voice_activity: Optional[VoiceActivity] = None
    go_away: Any = None
    session_resumption_update: Any = None
    usage_metadata: Optional[UsageMetadata] = None
