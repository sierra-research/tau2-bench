"""DigiSelf wire events, translated into the typed events the digiself adapter uses.

DigiSelf's Speech to Speech API speaks a subset of OpenAI's Realtime events (GA
names) on one WebSocket per call. Every audio and transcript delta carries the
``response_id`` of the reply it belongs to, so the adapter keys utterances by
it. Only the fields the adapter needs are kept; anything else is passed through
as ``DigiSelfOther`` so it still counts as provider activity.

A tool call is reported twice by the server, in
``response.function_call_arguments.done`` and in the ``response.output_item.done``
of its ``function_call`` item. Both become a ``DigiSelfToolCall``; the adapter
dispatches each ``call_id`` once.
"""

import base64
import binascii
from typing import Any, Optional

from loguru import logger
from pydantic import BaseModel, ConfigDict

SESSION_CREATED = "session.created"
SESSION_UPDATED = "session.updated"
# While the agent is silent these mark the caller's speech. While the agent is
# speaking, speech_started is sent only once the server has decided that the
# caller's words stop the reply.
SPEECH_STARTED = "input_audio_buffer.speech_started"
SPEECH_STOPPED = "input_audio_buffer.speech_stopped"
INPUT_TRANSCRIPT = "conversation.item.input_audio_transcription.completed"
RESPONSE_CREATED = "response.created"
RESPONSE_DONE = "response.done"
# A piece of the reply's text.
TRANSCRIPT_DELTA = "response.output_audio_transcript.delta"
# The reply's text; for a reply that was cut short, exactly what was spoken.
TRANSCRIPT_DONE = "response.output_audio_transcript.done"
AUDIO_DELTA = "response.output_audio.delta"
AUDIO_DONE = "response.output_audio.done"
TOOL_CALL = "response.function_call_arguments.done"
OUTPUT_ITEM_DONE = "response.output_item.done"
ERROR = "error"

FUNCTION_CALL_ITEM = "function_call"
COMPLETED = "completed"


class DigiSelfEvent(BaseModel):
    """One server event. ``type`` is the wire type (tick activity reads it)."""

    model_config = ConfigDict(frozen=True)

    type: str
    response_id: Optional[str] = None


class DigiSelfSession(DigiSelfEvent):
    """session.created (at connect) or session.updated (the call is ready)."""

    session_id: Optional[str] = None


class DigiSelfSpeech(DigiSelfEvent):
    """The caller started or stopped speaking; ``audio_ms`` is the server's
    position in the caller audio it has received."""

    item_id: Optional[str] = None
    audio_ms: Optional[int] = None


class DigiSelfInputTranscript(DigiSelfEvent):
    """Text of the caller's words that a reply answers (may arrive again for
    the same ``item_id``)."""

    item_id: Optional[str] = None
    transcript: str = ""


class DigiSelfResponseCreated(DigiSelfEvent):
    pass


class DigiSelfResponseDone(DigiSelfEvent):
    """End of a reply: ``completed``, or ``cancelled`` when it was cut short
    or taken back.

    ``transcript`` is the text of the reply's message item in the response, the
    server's last word on what the reply said: for a reply cut short the part
    that was spoken, for one taken back nothing (None when the response carries
    no such item).
    """

    status: Optional[str] = None
    transcript: Optional[str] = None


class DigiSelfAudioDelta(DigiSelfEvent):
    """Agent speech: PCM16 mono at the session's output rate."""

    audio: bytes = b""


class DigiSelfAudioDone(DigiSelfEvent):
    pass


class DigiSelfTranscriptDelta(DigiSelfEvent):
    text: str = ""


class DigiSelfTranscriptDone(DigiSelfEvent):
    transcript: str = ""


class DigiSelfToolCall(DigiSelfEvent):
    call_id: Optional[str] = None
    name: Optional[str] = None
    arguments: Any = None


class DigiSelfError(DigiSelfEvent):
    """A server error; a fatal one is followed by the socket closing."""

    error_type: Optional[str] = None
    code: Optional[str] = None
    message: Optional[str] = None

    def describe(self) -> str:
        return f"{self.code or self.error_type or 'error'}: {self.message or ''}"


class DigiSelfOther(DigiSelfEvent):
    pass


def _decode_audio(delta: Any) -> bytes:
    try:
        return base64.b64decode(delta or "")
    except (binascii.Error, TypeError, ValueError):
        logger.warning("DigiSelf: dropping an audio delta that is not valid base64")
        return b""


def _string(value: Any) -> Optional[str]:
    """A scalar as text; anything else (missing, object, list) is None."""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return None


def _milliseconds(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def _object(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _message_transcript(output: Any) -> Optional[str]:
    """The transcript of the first message item of a response's ``output``."""
    for item in output if isinstance(output, list) else []:
        if _object(item).get("type") != "message":
            continue
        for part in _object(item).get("content") or []:
            transcript = _object(part).get("transcript")
            if isinstance(transcript, str):
                return transcript
    return None


def parse_digiself_event(data: dict) -> DigiSelfEvent:
    """Translate one decoded DigiSelf JSON message."""
    kind = _string(data.get("type")) or "unknown"
    response = _object(data.get("response"))
    response_id = _string(data.get("response_id"))

    if kind in (SESSION_CREATED, SESSION_UPDATED):
        session = _object(data.get("session"))
        return DigiSelfSession(
            type=kind,
            session_id=_string(session.get("id")) or _string(data.get("session_id")),
        )
    if kind in (SPEECH_STARTED, SPEECH_STOPPED):
        position = "audio_start_ms" if kind == SPEECH_STARTED else "audio_end_ms"
        return DigiSelfSpeech(
            type=kind,
            item_id=_string(data.get("item_id")),
            audio_ms=_milliseconds(data.get(position)),
        )
    if kind == INPUT_TRANSCRIPT:
        return DigiSelfInputTranscript(
            type=kind,
            item_id=_string(data.get("item_id")),
            transcript=_string(data.get("transcript")) or "",
        )
    if kind == RESPONSE_CREATED:
        return DigiSelfResponseCreated(
            type=kind, response_id=_string(response.get("id"))
        )
    if kind == RESPONSE_DONE:
        return DigiSelfResponseDone(
            type=kind,
            response_id=_string(response.get("id")),
            status=_string(response.get("status")),
            transcript=_message_transcript(response.get("output")),
        )
    if kind == AUDIO_DELTA:
        return DigiSelfAudioDelta(
            type=kind, response_id=response_id, audio=_decode_audio(data.get("delta"))
        )
    if kind == AUDIO_DONE:
        return DigiSelfAudioDone(type=kind, response_id=response_id)
    if kind == TRANSCRIPT_DELTA:
        return DigiSelfTranscriptDelta(
            type=kind, response_id=response_id, text=_string(data.get("delta")) or ""
        )
    if kind == TRANSCRIPT_DONE:
        return DigiSelfTranscriptDone(
            type=kind,
            response_id=response_id,
            transcript=_string(data.get("transcript")) or "",
        )
    if kind == TOOL_CALL:
        return DigiSelfToolCall(
            type=kind,
            response_id=response_id,
            call_id=_string(data.get("call_id")),
            name=_string(data.get("name")),
            arguments=data.get("arguments"),
        )
    if kind == OUTPUT_ITEM_DONE:
        item = _object(data.get("item"))
        if item.get("type") == FUNCTION_CALL_ITEM:
            return DigiSelfToolCall(
                type=kind,
                response_id=response_id,
                call_id=_string(item.get("call_id")),
                name=_string(item.get("name")),
                arguments=item.get("arguments"),
            )
    if kind == ERROR:
        error = _object(data.get("error"))
        return DigiSelfError(
            type=kind,
            error_type=_string(error.get("type")),
            code=_string(error.get("code")),
            message=_string(error.get("message")),
        )
    return DigiSelfOther(type=kind, response_id=response_id)
