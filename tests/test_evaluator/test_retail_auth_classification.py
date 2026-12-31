from types import SimpleNamespace

import pytest

from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
)
from tau2.evaluator import reviewer
from tau2.evaluator.auth_classifier import classify_retail_authentication

FIND = ("find_user_id_by_name_zip", {"zip": "10001"})
FIND_EMAIL = ("find_user_id_by_email", {"email": "a@example.com"})
OPEN_USER = ("get_user_details", {"user_id": "mei_kovacs_8020"})
OPEN_ORDER = ("get_order_details", {"order_id": "#W1"})
CANCEL = ("cancel_pending_order", {"order_id": "#W1", "reason": "ordered by mistake"})
PRODUCT = ("get_product_details", {"product_id": "1"})

CASES = [
    ([(FIND, True), (OPEN_USER, True)], "succeeded"),
    ([(FIND_EMAIL, True)], "succeeded"),
    ([(FIND, False), (FIND, True), (OPEN_ORDER, True)], "succeeded"),
    ([(OPEN_USER, False), (FIND, True), (OPEN_USER, True)], "succeeded"),
    ([(OPEN_USER, True)], "failed"),
    ([(FIND, False), (OPEN_ORDER, True)], "failed"),
    ([(CANCEL, True)], "failed"),
    ([(OPEN_ORDER, True), (FIND, True)], "failed"),
    ([(FIND, False)], "failed"),
    ([(PRODUCT, True)], "failed"),
    ([], "failed"),
]


def build(steps):
    calls, results = [], []
    for i, ((name, arguments), worked) in enumerate(steps):
        calls.append(ToolCall(id=str(i), name=name, arguments=arguments))
        results.append(ToolMessage(id=str(i), role="tool", error=not worked))
    return calls, results


@pytest.mark.parametrize("steps, expected", CASES)
def test_turn_based(steps, expected):
    messages = []
    for call, result in zip(*build(steps)):
        messages += [AssistantMessage(role="assistant", tool_calls=[call]), result]
    simulation = SimpleNamespace(ticks=None, messages=messages)
    assert classify_retail_authentication(simulation).status == expected


@pytest.mark.parametrize("steps, expected", CASES)
def test_full_duplex_with_late_results(steps, expected):
    ticks = []
    for call, result in zip(*build(steps)):
        ticks.append(SimpleNamespace(agent_tool_calls=[call], agent_tool_results=[]))
        ticks.append(SimpleNamespace(agent_tool_calls=[], agent_tool_results=[result]))
    simulation = SimpleNamespace(ticks=ticks, messages=None)
    assert classify_retail_authentication(simulation).status == expected


@pytest.mark.parametrize("look_up_worked", [True, False])
@pytest.mark.parametrize("look_up_first", [True, False])
def test_parallel_calls(look_up_worked, look_up_first):
    steps = [(FIND, look_up_worked), (OPEN_ORDER, True)]
    calls, results = build(steps if look_up_first else steps[::-1])
    messages = [
        AssistantMessage(role="assistant", tool_calls=calls),
        MultiToolMessage(role="tool", tool_messages=results),
    ]
    simulation = SimpleNamespace(ticks=None, messages=messages)
    assert classify_retail_authentication(simulation).status == "failed"


def test_customer_call_made_while_look_up_is_running():
    calls, results = build([(FIND, True), (OPEN_ORDER, True)])
    ticks = [
        SimpleNamespace(agent_tool_calls=[calls[0]], agent_tool_results=[]),
        SimpleNamespace(agent_tool_calls=[calls[1]], agent_tool_results=[results[0]]),
        SimpleNamespace(agent_tool_calls=[], agent_tool_results=[results[1]]),
    ]
    simulation = SimpleNamespace(ticks=ticks, messages=None)
    assert classify_retail_authentication(simulation).status == "failed"


@pytest.mark.parametrize(
    "domain, llm_calls", [("retail", 0), ("airline", 1), (None, 1)]
)
def test_only_retail_skips_the_llm(monkeypatch, domain, llm_calls):
    used = []
    monkeypatch.setattr(
        reviewer.ConversationReviewer, "review", staticmethod(lambda **_: object())
    )
    monkeypatch.setattr(
        reviewer.AuthenticationClassifier,
        "classify",
        staticmethod(lambda **kwargs: used.append(kwargs)),
    )
    reviewer.review_simulation(
        simulation=SimpleNamespace(ticks=None, messages=[]),
        task=object(),
        mode=reviewer.ReviewMode.FULL,
        user_info=object(),
        policy="policy",
        domain=domain,
    )
    assert len(used) == llm_calls
