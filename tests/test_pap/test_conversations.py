import base64
import json
import threading

from fastapi.testclient import TestClient

from tau2.agent.llm_agent import LLMAgentState
from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
from tau2.domains.airline.environment import get_environment
from tau2.pap.conversations import ConversationStore, UnverifiedSessionValidator
from tau2.pap.runner import HalfDuplexTurnRunner
from tau2.pap.server import create_app


class EchoRunner:
    def respond(self, message):
        return AssistantMessage(role="assistant", content=f"Echo: {message.content}")


class BlockingRunner(EchoRunner):
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def respond(self, message):
        self.started.set()
        self.release.wait(timeout=2)
        return super().respond(message)


def session(user="user-1"):
    claims = {"iss": "https://client.example", "sub": user, "sid": "session-1"}
    encoded = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    return f"header.{encoded}.signature"


def headers(user="user-1"):
    return {"Poppy-Version": "1.0", "Poppy-Session": session(user)}


def request(text, request_id="req-1"):
    return {"id": request_id, "message": {"author": {"type": "agent"}, "text": text}}


def client():
    return TestClient(
        create_app(ConversationStore(EchoRunner), UnverifiedSessionValidator())
    )


def test_conversation_lifecycle_and_deduplication():
    app = client()
    started = app.post(
        "/poppy/conversations?wait=5", json=request("Hello"), headers=headers()
    )
    assert started.status_code == 201
    conversation_id = started.json()["conversation_id"]

    duplicate = app.post(
        "/poppy/conversations", json=request("Hello"), headers=headers()
    )
    assert duplicate.status_code == 201
    assert duplicate.json()["conversation_id"] == conversation_id
    conflict = app.post(
        "/poppy/conversations", json=request("Changed"), headers=headers()
    )
    assert conflict.status_code == 409
    assert conflict.json()["error"] == "request_id_conflict"

    events = app.get(
        f"/poppy/conversations/{conversation_id}/events", headers=headers()
    )
    assert events.status_code == 200
    page = events.json()
    assert [event["message"]["role"] for event in page["events"]] == ["user", "company"]
    assert page["events"][1]["message"]["as_of_request"] == "req-1"
    assert page["working"] is False
    assert page["closed"] is False
    first_cursor = page["cursor"]

    sent = app.post(
        f"/poppy/conversations/{conversation_id}/messages?wait=5&cursor={first_cursor}",
        json=request("Next", "req-2"),
        headers=headers(),
    )
    assert sent.status_code == 202
    assert sent.json()["events"][-1]["message"]["text"] == "Next"
    assert sent.json()["working"] is True
    settled = app.get(
        f"/poppy/conversations/{conversation_id}/events"
        f"?wait=5&cursor={sent.json()['cursor']}",
        headers=headers(),
    )
    assert settled.json()["events"][-1]["message"]["text"] == "Echo: Next"
    assert settled.json()["working"] is False
    remaining = app.get(
        f"/poppy/conversations/{conversation_id}/events?cursor={first_cursor}",
        headers=headers(),
    )
    assert len(remaining.json()["events"]) == 2

    hidden = app.get(
        f"/poppy/conversations/{conversation_id}/events", headers=headers("other")
    )
    assert hidden.status_code == 404
    assert hidden.json()["error"] == "conversation_not_found"
    expired = app.get(
        f"/poppy/conversations/{conversation_id}/events?cursor=evt_missing",
        headers=headers(),
    )
    assert expired.status_code == 410
    assert expired.json()["error"] == "cursor_expired"

    closed = app.post(
        f"/poppy/conversations/{conversation_id}/close",
        json={"id": "close-1"},
        headers=headers(),
    )
    assert closed.status_code == 202
    repeated = app.post(
        f"/poppy/conversations/{conversation_id}/close",
        json={"id": "close-2"},
        headers=headers(),
    )
    assert repeated.status_code == 202
    final = app.get(f"/poppy/conversations/{conversation_id}/events", headers=headers())
    assert final.json()["closed"] is True
    assert sum(event["type"] == "state" for event in final.json()["events"]) == 1
    rejected = app.post(
        f"/poppy/conversations/{conversation_id}/messages",
        json=request("After close", "req-3"),
        headers=headers(),
    )
    assert rejected.status_code == 409
    assert rejected.json()["error"] == "conversation_closed"


def test_slow_turn_accepts_immediately_and_supports_event_polling():
    runner = BlockingRunner()
    app = TestClient(
        create_app(ConversationStore(lambda: runner), UnverifiedSessionValidator())
    )
    try:
        started = app.post(
            "/poppy/conversations", json=request("Hello"), headers=headers()
        )
        assert started.status_code == 201
        conversation_id = started.json()["conversation_id"]
        assert runner.started.wait(timeout=1)

        pending = app.get(
            f"/poppy/conversations/{conversation_id}/events", headers=headers()
        )
        assert pending.status_code == 200
        assert pending.json()["working"] is True
        assert [event["message"]["role"] for event in pending.json()["events"]] == [
            "user"
        ]

        runner.release.set()
        settled = app.get(
            f"/poppy/conversations/{conversation_id}/events"
            f"?cursor={pending.json()['cursor']}&wait=5",
            headers=headers(),
        )
        assert settled.status_code == 200
        assert settled.json()["working"] is False
        assert settled.json()["events"][-1]["message"]["text"] == "Echo: Hello"
    finally:
        runner.release.set()


def test_conversation_reuses_its_runner_across_messages():
    runners = []

    def runner_factory():
        runner = EchoRunner()
        runners.append(runner)
        return runner

    app = TestClient(
        create_app(ConversationStore(runner_factory), UnverifiedSessionValidator())
    )
    started = app.post("/poppy/conversations", json=request("Hello"), headers=headers())
    conversation_id = started.json()["conversation_id"]
    sent = app.post(
        f"/poppy/conversations/{conversation_id}/messages",
        json=request("Next", "req-2"),
        headers=headers(),
    )

    assert sent.status_code == 202
    assert len(runners) == 1


def test_messages_are_processed_in_acceptance_order():
    runner = BlockingRunner()
    runner.release.set()
    app = TestClient(
        create_app(ConversationStore(lambda: runner), UnverifiedSessionValidator())
    )
    started = app.post(
        "/poppy/conversations?wait=5", json=request("Hello"), headers=headers()
    )
    conversation_id = started.json()["conversation_id"]
    cursor = started.json()["cursor"]
    initial = app.get(
        f"/poppy/conversations/{conversation_id}/events?cursor={cursor}&wait=5",
        headers=headers(),
    ).json()
    assert initial["working"] is False
    cursor = initial["cursor"]
    runner.release.clear()
    try:
        for text, request_id in (("Second", "req-2"), ("Third", "req-3")):
            accepted = app.post(
                f"/poppy/conversations/{conversation_id}/messages",
                json=request(text, request_id),
                headers=headers(),
            )
            assert accepted.status_code == 202

        runner.release.set()
        replies = []
        for _ in range(2):
            page = app.get(
                f"/poppy/conversations/{conversation_id}/events?cursor={cursor}&wait=5",
                headers=headers(),
            ).json()
            replies.extend(
                event["message"]["text"]
                for event in page["events"]
                if event.get("message", {}).get("role") == "company"
            )
            cursor = page["cursor"]
            if not page["working"]:
                break
        assert replies == ["Echo: Second", "Echo: Third"]
        assert page["working"] is False
    finally:
        runner.release.set()


def test_close_during_a_slow_turn_stops_working_without_a_late_reply():
    runner = BlockingRunner()
    store = ConversationStore(lambda: runner)
    app = TestClient(create_app(store, UnverifiedSessionValidator()))
    try:
        started = app.post(
            "/poppy/conversations", json=request("Hello"), headers=headers()
        )
        conversation_id = started.json()["conversation_id"]
        assert runner.started.wait(timeout=1)
        closed = app.post(
            f"/poppy/conversations/{conversation_id}/close",
            json={"id": "close-1"},
            headers=headers(),
        )
        assert closed.status_code == 202
        page = app.get(
            f"/poppy/conversations/{conversation_id}/events", headers=headers()
        ).json()
        assert page["closed"] is True
        assert page["working"] is False

        runner.release.set()
        with store.condition:
            assert store.condition.wait_for(
                lambda: not store.records[conversation_id].worker_active, timeout=1
            )
        final = app.get(
            f"/poppy/conversations/{conversation_id}/events", headers=headers()
        ).json()
        assert [
            event["message"]["role"]
            for event in final["events"]
            if event["type"] == "message"
        ] == ["user"]
    finally:
        runner.release.set()


def test_version_and_session_are_required():
    app = client()
    unsupported = app.post(
        "/poppy/conversations",
        json=request("Hello"),
        headers={"Poppy-Version": "0.2", "Poppy-Session": session()},
    )
    assert unsupported.status_code == 400
    assert unsupported.json()["error"] == "version_unsupported"
    missing = app.post(
        "/poppy/conversations", json=request("Hello"), headers={"Poppy-Version": "1.0"}
    )
    assert missing.status_code == 400
    assert missing.json()["error"] == "invalid_session"


class SearchAgent:
    def __init__(self, environment):
        self.environment = environment
        self.tools = environment.get_tools()
        self.domain_policy = environment.get_policy()

    def get_init_state(self):
        return LLMAgentState(system_messages=[], messages=[])

    def generate_next_message(self, message, state):
        state.messages.append(message)
        if isinstance(message, UserMessage):
            response = AssistantMessage(
                role="assistant",
                tool_calls=[
                    ToolCall(
                        id="search-1",
                        name="search_direct_flight",
                        arguments={
                            "origin": "PHL",
                            "destination": "LGA",
                            "date": "2024-05-16",
                        },
                    )
                ],
            )
        else:
            response = AssistantMessage(
                role="assistant", content="Flight search complete"
            )
        state.messages.append(response)
        return response, state


def test_half_duplex_runner_executes_real_environment_tools():
    environment = get_environment()
    runner = HalfDuplexTurnRunner(SearchAgent(environment), environment)

    response = runner.respond(UserMessage(role="user", content="Find a flight"))

    assert response.content == "Flight search complete"
    assert any(
        message.role == "tool" and not message.error
        for message in runner.state.messages
    )
