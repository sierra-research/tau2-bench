"""Exercise both reference cards with successful Retail tool calls."""

import pytest

from experiments.retail_exchange.replay import compare, corrected_task
from tau2.data_model.message import AssistantMessage, ToolCall
from tau2.data_model.simulation import DBCheck, RewardInfo, SimulationRun
from tau2.domains.retail.environment import get_environment, get_tasks

MASTERCARD = "credit_card_8105988"
VISA = "credit_card_3951670"


@pytest.fixture
def task():
    return next(task for task in get_tasks() if task.id == "98")


def test_customer_and_reference_agree_on_the_other_card(task):
    before = task.model_dump()
    candidate = corrected_task(task)
    db = get_environment().tools.db
    request = candidate.user_scenario.instructions.reason_for_call
    assert "Visa ending in 6791 for both exchanges" in request
    assert "credit_card_" not in request
    for action in candidate.evaluation_criteria.actions:
        if action.name == "exchange_delivered_order_items":
            order = db.orders[action.arguments["order_id"]]
            assert order.payment_history[0].payment_method_id == MASTERCARD
            card = db.users[order.user_id].payment_methods[
                action.arguments["payment_method_id"]
            ]
            assert (card.brand, card.last_four) == ("visa", "6791")
    assert (
        candidate.evaluation_criteria.actions[-1]
        == task.evaluation_criteria.actions[-1]
    )
    assert task.model_dump() == before


@pytest.mark.parametrize(
    "cards, expected",
    [
        ((MASTERCARD, MASTERCARD), (True, False)),
        ((VISA, VISA), (False, True)),
        ((VISA, MASTERCARD), (False, False)),
        ((MASTERCARD, VISA), (False, False)),
    ],
)
def test_both_exchanges_must_use_the_requested_card(task, cards, expected):
    simulation = _record_exchanges(task, cards, expected[0])
    assert compare(simulation, task, corrected_task(task)) == expected


def test_reject_a_stale_baseline(task):
    simulation = _record_exchanges(task, (VISA, VISA), recorded=True)
    with pytest.raises(ValueError, match="reproduce"):
        compare(simulation, task, corrected_task(task))


def _record_exchanges(task, cards, recorded):
    env = get_environment()
    messages = []
    methods = iter(cards)
    for action in task.evaluation_criteria.actions:
        args = action.arguments.copy()
        if action.name == "exchange_delivered_order_items":
            args["payment_method_id"] = next(methods)
        call = ToolCall(id=action.action_id, name=action.name, arguments=args)
        response = env.get_response(call)
        assert not response.error
        messages.extend([AssistantMessage.text("", tool_calls=[call]), response])

    return SimulationRun(
        id="exchange",
        task_id=task.id,
        start_time="2026-01-01T00:00:00",
        end_time="2026-01-01T00:00:01",
        duration=1,
        termination_reason="user_stop",
        messages=messages,
        reward_info=RewardInfo(
            reward=float(recorded),
            db_check=DBCheck(db_match=recorded, db_reward=float(recorded)),
        ),
    )


def test_reject_a_different_reference(task):
    task.evaluation_criteria.actions[0].arguments["payment_method_id"] = VISA
    with pytest.raises(ValueError, match="original payment method"):
        corrected_task(task)
