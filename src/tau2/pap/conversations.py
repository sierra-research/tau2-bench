"""Transport-independent Poppy 1.0 conversation state and request handling."""

import base64
import hashlib
import json
import secrets
import threading
import time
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
    pending: list[tuple[str, str]] = field(default_factory=list)
    worker_active: bool = False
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
        self.condition = threading.Condition(self.lock)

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
        self.condition.notify_all()

    def _queue(self, record: ConversationRecord, request_id: str, text: str) -> None:
        record.pending.append((request_id, text))
        record.working = True
        if record.worker_active:
            return
        record.worker_active = True
        threading.Thread(
            target=self._drain,
            args=(record,),
            name=f"poppy-{record.conversation_id}",
            daemon=True,
        ).start()

    def _drain(self, record: ConversationRecord) -> None:
        while True:
            with self.condition:
                if record.closed or not record.pending:
                    record.working = False
                    record.worker_active = False
                    self.condition.notify_all()
                    return
                request_id, text = record.pending.pop(0)
            try:
                response = record.runner.respond(UserMessage(role="user", content=text))
            except Exception as error:  # noqa: BLE001
                with self.condition:
                    if not record.closed:
                        record.events.append(
                            PoppyEvent(
                                id=self._event_id(),
                                type="error",
                                created_at=datetime.now(timezone.utc).isoformat(),
                                state={
                                    "error": "agent_turn_failed",
                                    "exception": type(error).__name__,
                                },
                            )
                        )
                        self.condition.notify_all()
                continue
            with self.condition:
                if not record.closed:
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
        with self.condition:
            start_key = (identity.user_id, request_id)
            body_hash = self._body_hash(body)
            if start_key in self.accepted_starts:
                previous_hash, response = self.accepted_starts[start_key]
                if previous_hash != body_hash:
                    raise ConversationError(409, "request_id_conflict")
                if wait is None:
                    return response
                return StoredResponse(
                    response.status,
                    self.events(
                        identity, response.body["conversation_id"], cursor, wait
                    ).body,
                )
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
            result = StoredResponse(201, {"conversation_id": conversation_id})
            self._finish(record, "conversations", request_id, result)
            self.accepted_starts[start_key] = (body_hash, result)
            self._queue(record, request_id, text)
            if wait is not None:
                return StoredResponse(
                    201, self.events(identity, conversation_id, cursor, wait).body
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
        with self.condition:
            record = self._get(conversation_id, identity)
            if record.closed:
                raise ConversationError(409, "conversation_closed")
            duplicate = self._dedupe(
                record, f"{conversation_id}/messages", request_id, body
            )
            if duplicate is not None:
                if wait is None:
                    return duplicate
                return StoredResponse(
                    duplicate.status,
                    self.events(identity, conversation_id, cursor, wait).body,
                )
            self._append_message(
                record, request_id, "user", author, text, data, context
            )
            result = StoredResponse(202, {"conversation_id": conversation_id})
            self._finish(record, f"{conversation_id}/messages", request_id, result)
            self._queue(record, request_id, text)
            if wait is not None:
                return StoredResponse(
                    202, self.events(identity, conversation_id, cursor, wait).body
                )
            return result

    def _events(
        self,
        identity: SessionIdentity,
        conversation_id: str,
        cursor: Optional[str],
    ) -> StoredResponse:
        record = self._get(conversation_id, identity)
        start = 0
        if cursor is not None:
            positions = [
                index for index, event in enumerate(record.events) if event.id == cursor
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
                    event.model_dump(mode="json", exclude_none=True) for event in events
                ],
                "cursor": next_cursor,
                "has_more": False,
                "working": record.working,
                "handoff": record.handoff,
                "responder": record.responder,
                "closed": record.closed,
            },
        )

    def events(
        self,
        identity: SessionIdentity,
        conversation_id: str,
        cursor: Optional[str] = None,
        wait: Optional[int] = None,
    ) -> StoredResponse:
        """Read events, optionally waiting for new events or work to settle."""
        with self.condition:
            result = self._events(identity, conversation_id, cursor)
            if wait is None or wait == 0:
                return result
            deadline = time.monotonic() + wait
            was_working = result.body["working"]
            while True:
                if result.body["events"] or (
                    was_working and not result.body["working"]
                ):
                    return result
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return result
                self.condition.wait(remaining)
                result = self._events(identity, conversation_id, cursor)

    def close(
        self, identity: SessionIdentity, conversation_id: str, body: dict
    ) -> StoredResponse:
        """Close a conversation once and retain an idempotent response."""
        request_id = body.get("id")
        if not isinstance(request_id, str) or not request_id:
            raise ConversationError(400, "invalid_request")
        with self.condition:
            record = self._get(conversation_id, identity)
            duplicate = self._dedupe(
                record, f"{conversation_id}/close", request_id, body
            )
            if duplicate is not None:
                return duplicate
            if not record.closed:
                record.closed = True
                record.pending.clear()
                record.working = False
                record.events.append(
                    PoppyEvent(
                        id=self._event_id(),
                        type="state",
                        created_at=datetime.now(timezone.utc).isoformat(),
                        state={"closed": True},
                    )
                )
                self.condition.notify_all()
            result = StoredResponse(202, {"conversation_id": conversation_id})
            self._finish(record, f"{conversation_id}/close", request_id, result)
            return result
