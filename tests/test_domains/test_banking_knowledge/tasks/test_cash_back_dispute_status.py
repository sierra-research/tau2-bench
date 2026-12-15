"""Agent-visible dispute status for the two pairs of cash back tasks."""

import json

import pytest

from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
from tau2.domains.banking_knowledge.environment import get_environment, get_tasks
from tau2.domains.banking_knowledge.tools import KnowledgeTools
from tau2.evaluator.evaluator_env import EnvironmentEvaluator

from .conftest import create_amara_db


@pytest.mark.parametrize(
    "approved_id, pending_id", [("task_026", "task_027"), ("task_028", "task_029")]
)
@pytest.mark.parametrize("approved", [True, False])
def test_agent_can_verify_customer_claim(approved_id, pending_id, approved):
    tasks = {t.id: t for t in get_tasks()}
    task = tasks[approved_id if approved else pending_id]
    env_kwargs = {"retrieval_variant": "golden_retrieval", "task": task}
    env = get_environment(**env_kwargs)
    env.set_state(task.initial_state.initialization_data, None, [])
    messages = []

    def call(tool, requestor="assistant", **arguments):
        tc = ToolCall(
            id=str(len(messages)), name=tool, requestor=requestor, arguments=arguments
        )
        message = AssistantMessage if requestor == "assistant" else UserMessage
        response = env.get_response(tc)
        assert not response.error and not response.content.startswith("Error:"), (
            response
        )
        messages.extend([message(role=requestor, tool_calls=[tc]), response])
        return response.content

    def reward():
        return EnvironmentEvaluator.calculate_reward(
            get_environment, task, messages, env_kwargs=env_kwargs
        ).reward

    # Replay the customer's actual submissions, stopping before any corrections.
    submissions = []
    for action in task.evaluation_criteria.actions:
        if action.arguments.get("agent_tool_name") == "update_transaction_rewards_3847":
            break
        call(action.name, action.requestor, **action.arguments)
        if action.name == "call_discoverable_user_tool":
            submissions.append(json.loads(action.arguments["arguments"]))

    assert submissions
    before = env.get_db_hash()
    disputes = json.loads(
        call("get_cash_back_dispute_status", user_id=submissions[0]["user_id"])
    )
    assert {d["transaction_id"] for d in disputes} == {
        s["transaction_id"] for s in submissions
    }
    status, resolution = ("RESOLVED", "APPROVED") if approved else ("SUBMITTED", None)
    assert all(
        d["status"] == status and d["resolution"] == resolution for d in disputes
    )
    assert env.get_db_hash() == before
    assert reward() == (0.0 if approved else 1.0)

    # The same corrections must pass only in the approved member of each pair.
    for action in tasks[approved_id].evaluation_criteria.actions:
        if action.arguments.get("agent_tool_name") == "update_transaction_rewards_3847":
            call(action.name, action.requestor, **action.arguments)
    assert reward() == (1.0 if approved else 0.0)


def test_lookup_only_returns_the_requested_users_dispute_status():
    db = create_amara_db()
    db.cash_back_disputes.data = {
        "d1": {
            "user_id": "a",
            "transaction_id": "t1",
            "status": "RESOLVED",
            "resolution": "DENIED",
            "expected_rewards": "100 points",
        },
        "d2": {"user_id": "b", "transaction_id": "t2", "status": "SUBMITTED"},
    }
    tools = KnowledgeTools(db)
    assert json.loads(tools.get_cash_back_dispute_status("a")) == [
        {"transaction_id": "t1", "status": "RESOLVED", "resolution": "DENIED"}
    ]
    assert json.loads(tools.get_cash_back_dispute_status("unknown")) == []
    assert tools.get_cash_back_dispute_status("").startswith("Error:")
