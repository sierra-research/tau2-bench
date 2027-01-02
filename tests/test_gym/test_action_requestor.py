"""JSON tool call actions run on the side of the gym player who sent them."""

import json

import pytest

import tau2.agent.llm_agent as llm_agent_module
import tau2.user.user_simulator as user_simulator_module
from tau2.data_model.message import AssistantMessage
from tau2.gym.gym_agent import AgentGymEnv, UserGymEnv
from tau2.utils.tools import parse_action_string

TASK_ID = "update_task_with_user_tools"


@pytest.mark.parametrize(
    "action, requestor",
    [
        ('{"name": "check_notifications", "arguments": {}}', "user"),
        (
            '{"name": "check_notifications", "arguments": {}, "requestor": "assistant"}',
            "user",
        ),
        (
            '{"name": "dismiss_notification", "arguments": {}, "requestor": "user"}',
            "assistant",
        ),
    ],
)
def test_json_tool_call_uses_the_callers_requestor(action, requestor):
    message = parse_action_string(action, requestor=requestor)
    assert message.role == requestor
    assert message.tool_calls[0].requestor == requestor


def _tool_messages(info):
    return [
        m
        for m in json.loads(info["simulation_run"]).get("messages", [])
        if m.get("role") == "tool"
    ]


def _reply(text):
    def fake_generate(*args, **kwargs):
        return AssistantMessage(role="assistant", content=text)

    return fake_generate


def test_user_gym_json_tool_call_reaches_the_user_tools(monkeypatch):
    monkeypatch.setattr(llm_agent_module, "generate", _reply("How can I help?"))
    env = UserGymEnv(domain="mock", task_id=TASK_ID, agent_llm="stub")
    env.reset()
    env.step(
        '{"name": "dismiss_notification", "arguments": {"notification_id": "notif_1"}}'
    )
    _, _, _, _, info = env.step("###STOP###")

    tool_message = _tool_messages(info)[0]
    assert tool_message["requestor"] == "user"
    assert not tool_message["error"], tool_message["content"]
    reward_info = json.loads(info["simulation_run"])["reward_info"]
    assert [check["met"] for check in reward_info["env_assertions"]] == [True]


def test_agent_gym_json_tool_call_cannot_use_the_user_tools(monkeypatch):
    monkeypatch.setattr(user_simulator_module, "generate", _reply("Okay."))
    env = AgentGymEnv(domain="mock", task_id=TASK_ID, user_llm="stub")
    env.reset()
    env.step(
        '{"name": "dismiss_notification", "arguments": {"notification_id": "notif_1"}, '
        '"requestor": "user"}'
    )
    _, _, _, _, info = env.step('{"name": "done", "arguments": {}}')

    tool_message = _tool_messages(info)[0]
    assert tool_message["requestor"] == "assistant"
    assert tool_message["error"]
    reward_info = json.loads(info["simulation_run"])["reward_info"]
    assert [check["met"] for check in reward_info["env_assertions"]] == [False]
