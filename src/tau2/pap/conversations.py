"""Transport-independent Poppy 1.0 conversation state and request handling."""

import base64
import hashlib
import json
import secrets
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Optional, Protocol

from pydantic import BaseModel, ConfigDict

from tau2.data_model.message import UserMessage
from tau2.pap.runner import TurnRunner


class ConversationError(Exception):
    """Return a Poppy error code with its HTTP status."""

    def __init__(self, status: int, code: str):
        super().__init__(code)
        self.status = status
        self.code = code


@dataclass(frozen=True)
class SessionIdentity:
    """Verified Session claims needed for conversation ownership."""

    client_id: str
    user_id: str
    session_id: str


class SessionValidator(Protocol):
    """Validate a Session header and return its trusted claims."""

    def validate(self, header: str) -> SessionIdentity:
        """Validate one Poppy-Session header."""
        ...


class UnverifiedSessionValidator:
    """Decode Session claims for local development without authenticating them."""

    def validate(self, header: str) -> SessionIdentity:
        try:
            encoded = header.split(".")[1]
            claims = json.loads(
                base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
            )
            return SessionIdentity(
                client_id=claims["iss"],
                user_id=claims["sub"],
                session_id=claims["sid"],
            )
        except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError):
            raise ConversationError(400, "invalid_session") from None


class PoppyMessage(BaseModel):
    """A message event payload."""

    model_config = ConfigDict(extra="ignore")

    id: str
    role: str
    author: dict
    text: Optional[str] = None
    data: Optional[dict] = None
    context: Optional[dict] = None
    as_of_request: Optional[str] = None


class PoppyEvent(BaseModel):
    """One stable entry in a conversation's ordered event log."""

    id: str
    type: str
    created_at: str
    message: Optional[PoppyMessage] = None
    state: Optional[dict] = None


@dataclass
class StoredResponse:
    """The original response retained for request-ID deduplication."""

    status: int
    body: dict


@dataclass
class ConversationRecord:
    """Mutable state for one owned conversation."""

    conversation_id: str
    client_id: str
    user_id: str
    runner: TurnRunner
    events: list[PoppyEvent] = field(default_factory=list)
    requests: dict[str, tuple[str, StoredResponse]] = field(default_factory=dict)
    working: bool = False
    handoff: str = "none"
    responder: str = "agent"
    closed: bool = False


class ConversationStore:
    """Own Poppy event logs without coupling them to an HTTP framework."""

    def __init__(self, runner_factory: Callable[[], TurnRunner]):
        self.runner_factory = runner_factory
        self.records: dict[str, ConversationRecord] = {}
        self.accepted_starts: dict[tuple[str, str], tuple[str, StoredResponse]] = {}
        self.lock = threading.RLock()

    @staticmethod
    def _body_hash(body: dict) -> str:
        serialized = json.dumps(body, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode()).hexdigest()

    def _dedupe(
        self,
        record: ConversationRecord,
        path: str,
        request_id: str,
        body: dict,
    ) -> Optional[StoredResponse]:
        key = f"{path}:{request_id}"
        body_hash = self._body_hash(body)
        if key in record.requests:
            previous_hash, response = record.requests[key]
            if previous_hash != body_hash:
                raise ConversationError(409, "request_id_conflict")
            return response
        record.requests[key] = (body_hash, StoredResponse(0, {}))
        return None

    def _finish(
        self,
        record: ConversationRecord,
        path: str,
        request_id: str,
        response: StoredResponse,
    ) -> StoredResponse:
        body_hash, _ = record.requests[f"{path}:{request_id}"]
        record.requests[f"{path}:{request_id}"] = (body_hash, response)
        return response

    def _get(
        self, conversation_id: str, identity: SessionIdentity
    ) -> ConversationRecord:
        record = self.records.get(conversation_id)
        if (
            record is None
            or record.client_id != identity.client_id
            or record.user_id != identity.user_id
        ):
            raise ConversationError(404, "conversation_not_found")
        return record

    @staticmethod
    def _event_id() -> str:
        return f"evt_{secrets.token_urlsafe(8)}"

    def _append_message(
        self,
        record: ConversationRecord,
        request_id: str,
        role: str,
        author: dict,
        text: Optional[str],
        data: Optional[dict],
        context: Optional[dict],
        as_of_request: Optional[str] = None,
    ) -> None:
        message_id = request_id if role == "user" else f"msg_{secrets.token_urlsafe(8)}"
        record.events.append(
            PoppyEvent(
                id=self._event_id(),
                type="message",
                created_at=datetime.now(timezone.utc).isoformat(),
                message=PoppyMessage(
                    id=message_id,
                    role=role,
                    author=author,
                    text=text,
                    data=data,
                    context=context,
                    as_of_request=as_of_request,
                ),
            )
        )

    @staticmethod
    def _message(body: dict) -> tuple[str, dict, str, Optional[dict], Optional[dict]]:
        message = body.get("message")
        if not isinstance(message, dict):
            raise ConversationError(400, "invalid_request")
        author = message.get("author")
        text = message.get("text")
        if (
            not isinstance(author, dict)
            or author.get("type") not in {"agent", "human"}
            or not isinstance(text, str)
            or not text.strip()
        ):
            raise ConversationError(400, "invalid_request")
        data = message.get("data")
        context = message.get("context")
        return text, author, data, context

    def start(
        self,
        identity: SessionIdentity,
        body: dict,
        wait: Optional[int] = None,
        cursor: Optional[str] = None,
    ) -> StoredResponse:
        """Start a conversation and record its first user and agent messages."""
        request_id = body.get("id")
        if not isinstance(request_id, str) or not request_id:
            raise ConversationError(400, "invalid_request")
        text, author, data, context = self._message(body)
        with self.lock:
            start_key = (identity.user_id, request_id)
            body_hash = self._body_hash(body)
            if start_key in self.accepted_starts:
                previous_hash, response = self.accepted_starts[start_key]
                if previous_hash != body_hash:
                    raise ConversationError(409, "request_id_conflict")
                return response
            conversation_id = f"cnv_{secrets.token_urlsafe(8)}"
            record = ConversationRecord(
                conversation_id,
                identity.client_id,
                identity.user_id,
                self.runner_factory(),
            )
            self.records[conversation_id] = record
            duplicate = self._dedupe(record, "conversations", request_id, body)
            if duplicate is not None:
                return duplicate
            self._append_message(
                record, request_id, "user", author, text, data, context
            )
            response = record.runner.respond(UserMessage(role="user", content=text))
            self._append_message(
                record,
                request_id,
                "company",
                {"type": "agent"},
                response.content,
                None,
                None,
                as_of_request=request_id,
            )
            result = StoredResponse(201, {"conversation_id": conversation_id})
            self._finish(record, "conversations", request_id, result)
            self.accepted_starts[start_key] = (body_hash, result)
            if wait is not None:
                return StoredResponse(
                    201, self.events(identity, conversation_id, cursor).body
                )
            return result

    def send(
        self,
        identity: SessionIdentity,
        conversation_id: str,
        body: dict,
        wait: Optional[int] = None,
        cursor: Optional[str] = None,
    ) -> StoredResponse:
        """Append one user message and the agent's reply."""
        request_id = body.get("id")
        if not isinstance(request_id, str) or not request_id:
            raise ConversationError(400, "invalid_request")
        text, author, data, context = self._message(body)
        with self.lock:
            record = self._get(conversation_id, identity)
            if record.closed:
                raise ConversationError(409, "conversation_closed")
            duplicate = self._dedupe(
                record, f"{conversation_id}/messages", request_id, body
            )
            if duplicate is not None:
                return duplicate
            self._append_message(
                record, request_id, "user", author, text, data, context
            )
            response = record.runner.respond(UserMessage(role="user", content=text))
            self._append_message(
                record,
                request_id,
                "company",
                {"type": "agent"},
                response.content,
                None,
                None,
                as_of_request=request_id,
            )
            result = StoredResponse(202, {"conversation_id": conversation_id})
            self._finish(record, f"{conversation_id}/messages", request_id, result)
            if wait is not None:
                return StoredResponse(
                    202, self.events(identity, conversation_id, cursor).body
                )
            return result

    def events(
        self,
        identity: SessionIdentity,
        conversation_id: str,
        cursor: Optional[str] = None,
    ) -> StoredResponse:
        """Read all events after a cursor with the complete conversation state."""
        with self.lock:
            record = self._get(conversation_id, identity)
            start = 0
            if cursor is not None:
                positions = [
                    index
                    for index, event in enumerate(record.events)
                    if event.id == cursor
                ]
                if not positions:
                    raise ConversationError(410, "cursor_expired")
                start = positions[0] + 1
            events = record.events[start:]
            next_cursor = events[-1].id if events else cursor
            return StoredResponse(
                200,
                {
                    "conversation_id": conversation_id,
                    "events": [
                        event.model_dump(mode="json", exclude_none=True)
                        for event in events
                    ],
                    "cursor": next_cursor,
                    "has_more": False,
                    "working": record.working,
                    "handoff": record.handoff,
                    "responder": record.responder,
                    "closed": record.closed,
                },
            )

    def close(
        self, identity: SessionIdentity, conversation_id: str, body: dict
    ) -> StoredResponse:
        """Close a conversation once and retain an idempotent response."""
        request_id = body.get("id")
        if not isinstance(request_id, str) or not request_id:
            raise ConversationError(400, "invalid_request")
        with self.lock:
            record = self._get(conversation_id, identity)
            duplicate = self._dedupe(
                record, f"{conversation_id}/close", request_id, body
            )
            if duplicate is not None:
                return duplicate
            if not record.closed:
                record.closed = True
                record.events.append(
                    PoppyEvent(
                        id=self._event_id(),
                        type="state",
                        created_at=datetime.now(timezone.utc).isoformat(),
                        state={"closed": True},
                    )
                )
            result = StoredResponse(202, {"conversation_id": conversation_id})
            self._finish(record, f"{conversation_id}/close", request_id, result)
            return result
