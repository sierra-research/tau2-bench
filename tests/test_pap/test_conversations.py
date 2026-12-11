import base64
import json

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
    started = app.post("/poppy/conversations", json=request("Hello"), headers=headers())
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
        f"/poppy/conversations/{conversation_id}/messages?wait=0",
        json=request("Next", "req-2"),
        headers=headers(),
    )
    assert sent.status_code == 202
    assert sent.json()["events"][-1]["message"]["text"] == "Echo: Next"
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
