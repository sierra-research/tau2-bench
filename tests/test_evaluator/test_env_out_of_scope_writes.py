"""DB writes outside the reference trajectory must not pass ENV_ASSERTION-only tasks.

Telecom tasks are scored on env assertions only, so the DB hash check is not
in their reward basis. Without a guard, a run that solves the task and also
suspends a line or refuels 100 GB scores 1.0 (issue #459).
"""

from functools import partial

import pytest

from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
from tau2.domains.telecom.environment import get_environment, get_tasks
from tau2.evaluator.evaluator_env import EnvironmentEvaluator
from tau2.evaluator.policy_actions import policy_allowed_actions
from tau2.scripts.recombine_rewards import recombine_reward

MMS_TASK = "[mms_issue]bad_network_preference|break_app_both_permissions[PERSONA:Easy]"
REFUEL_TASK = "[mobile_data_issue]data_mode_off|data_usage_exceeded[PERSONA:None]"


@pytest.fixture(scope="module")
def telecom_tasks():
    return {task.id: task for task in get_tasks("base")}


def _score(task, calls, environment=get_environment):
    env = environment()
    env.set_state(
        initialization_data=task.initial_state.initialization_data,
        initialization_actions=task.initial_state.initialization_actions,
        message_history=[],
    )
    messages = []
    for i, (requestor, name, arguments) in enumerate(calls):
        tool_call = ToolCall(
            id=f"call_{i}", name=name, arguments=arguments, requestor=requestor
        )
        message_cls = AssistantMessage if requestor == "assistant" else UserMessage
        messages.append(message_cls(role=requestor, tool_calls=[tool_call]))
        messages.append(env.get_response(tool_call))
    return EnvironmentEvaluator.calculate_reward(
        environment_constructor=environment,
        task=task,
        full_trajectory=messages,
    )


def _gold_calls(task):
    return [
        (action.requestor, action.name, action.arguments)
        for action in task.evaluation_criteria.actions
    ]


def test_reference_trajectory_passes(telecom_tasks):
    reward_info = _score(telecom_tasks[MMS_TASK], _gold_calls(telecom_tasks[MMS_TASK]))
    assert reward_info.reward == 1.0
    assert reward_info.db_check.out_of_scope_writes == []


@pytest.mark.parametrize(
    "extra_call, expected_paths",
    [
        (
            (
                "assistant",
                "suspend_line",
                {"customer_id": "C1001", "line_id": "L1001", "reason": "none"},
            ),
            ["lines[0].status", "lines[0].suspension_start_date"],
        ),
        (
            (
                "assistant",
                "refuel_data",
                {"customer_id": "C1001", "line_id": "L1002", "gb_amount": 100},
            ),
            ["lines[1].data_refueling_gb"],
        ),
    ],
)
def test_extra_write_fails_env_assertion_task(
    telecom_tasks, extra_call, expected_paths
):
    task = telecom_tasks[MMS_TASK]
    reward_info = _score(task, [extra_call] + _gold_calls(task))
    # The env assertions themselves still hold ...
    assert all(check.met for check in reward_info.env_assertions)
    # ... but the unrequested write is now scored.
    assert reward_info.reward == 0.0
    assert reward_info.reward_breakdown["ENV_ASSERTION"] == 0.0
    for path in expected_paths:
        assert path in reward_info.db_check.out_of_scope_writes


def test_alternative_path_to_reference_writes_still_passes(telecom_tasks):
    # Same writes as the reference trajectory, in another order, with an int
    # amount and extra read-only lookups.
    task = telecom_tasks[REFUEL_TASK]
    calls = [
        ("assistant", "get_customer_by_id", {"customer_id": "C1001"}),
        ("assistant", "get_data_usage", {"customer_id": "C1001", "line_id": "L1002"}),
        (
            "assistant",
            "refuel_data",
            {"customer_id": "C1001", "line_id": "L1002", "gb_amount": 2},
        ),
        ("user", "toggle_data", {}),
    ]
    reward_info = _score(task, calls)
    assert reward_info.reward == 1.0
    assert reward_info.db_check.out_of_scope_writes == []


def test_get_out_of_scope_writes_ignores_fields_written_by_reference():
    from tau2.evaluator.evaluator_env import get_out_of_scope_writes

    initial = {"a.x": 1, "a.y": 1, "b[0].z": 1}
    gold = {"a.x": 2, "a.y": 1, "b[0].z": 1}
    predicted = {"a.x": 3, "a.y": 1, "b[0].z": 1, "b[1].z": 5}
    # a.x is written by the reference (value differences are left to the env
    # assertions); the appended b[1] record is not.
    assert get_out_of_scope_writes(initial, gold, predicted) == ["b[1].z"]
    assert get_out_of_scope_writes(initial, gold, None) == []


def test_recombine_keeps_gate_for_env_assertion_basis():
    reward_info = {
        "db_check": {
            "db_match": False,
            "db_reward": 0.0,
            "out_of_scope_writes": ["lines[0].status"],
        },
        "env_assertions": [{"reward": 1.0}],
    }
    assert recombine_reward(reward_info, ["ENV_ASSERTION"])[0] == 0.0
    # With DB in the basis the DB check already scores the write.
    reward, breakdown = recombine_reward(reward_info, ["DB", "ENV_ASSERTION"])
    assert reward == 0.0
    assert breakdown == {"DB": 0.0, "ENV_ASSERTION": 1.0}


LOCKED_SIM_TASK = (
    "[service_issue]lock_sim_card_pin|overdue_bill_suspension[PERSONA:Easy]"
)


@pytest.fixture(scope="module")
def all_telecom_tasks():
    return {task.id: task for task in get_tasks("full")}


def _policy_calls(task):
    actions = policy_allowed_actions(
        "telecom", task.initial_state.initialization_actions
    )
    return [(action.requestor, action.name, action.arguments) for action in actions]


def test_locked_sim_tasks_allow_paying_and_resuming_before_transfer(
    all_telecom_tasks,
):
    # The reference trajectory only transfers. The policy also lets the agent
    # take the overdue payment and resume the line first, so those writes are
    # not out of scope; transferring alone still passes.
    task = all_telecom_tasks[LOCKED_SIM_TASK]
    assert [name for _, name, _ in _policy_calls(task)] == [
        "send_payment_request",
        "make_payment",
        "resume_line",
    ]
    transfer_only = _score(task, _gold_calls(task))
    assert transfer_only.reward == 1.0
    assert transfer_only.db_check.out_of_scope_writes == []

    pay_and_resume = _score(task, _policy_calls(task) + _gold_calls(task))
    assert pay_and_resume.db_check.out_of_scope_writes == []
    assert pay_and_resume.reward == 1.0


def test_policy_allowed_actions_do_not_allow_other_writes(all_telecom_tasks):
    task = all_telecom_tasks[LOCKED_SIM_TASK]
    extra = (
        "assistant",
        "refuel_data",
        {"customer_id": "C1001", "line_id": "L1002", "gb_amount": 100},
    )
    reward_info = _score(task, _policy_calls(task) + [extra] + _gold_calls(task))
    assert reward_info.reward == 0.0
    # the refuel and the charge it adds to the bill are both reported
    assert "lines[1].data_refueling_gb" in reward_info.db_check.out_of_scope_writes


def test_workflow_policy_variant_allows_pay_and_resume(all_telecom_tasks):
    # telecom-workflow runs the same tasks under the same main policy
    task = all_telecom_tasks[LOCKED_SIM_TASK]
    workflow_env = partial(get_environment, policy_type="workflow")
    assert workflow_env().domain_name == "telecom-workflow"
    reward_info = _score(
        task, _policy_calls(task) + _gold_calls(task), environment=workflow_env
    )
    assert reward_info.db_check.out_of_scope_writes == []
    assert reward_info.reward == 1.0


def test_no_resume_allowed_when_the_contract_has_ended():
    from tau2.data_model.tasks import EnvFunctionCall

    setup = [
        EnvFunctionCall(
            env_type="assistant",
            func_name="suspend_line_for_overdue_bill",
            arguments={
                "customer_id": "C1001",
                "line_id": "L1002",
                "new_bill_id": "B1234321",
                "contract_ended": True,
            },
        )
    ]
    names = [a.name for a in policy_allowed_actions("telecom", setup)]
    assert names == ["send_payment_request", "make_payment"]


def test_get_out_of_scope_writes_accepts_fields_written_by_allowed_actions():
    from tau2.evaluator.evaluator_env import get_out_of_scope_writes

    initial = {"a.x": 1, "b.y": 1, "c.z": 1}
    gold = {"a.x": 2, "b.y": 1, "c.z": 1}
    allowed = {"a.x": 2, "b.y": 2, "c.z": 1}
    predicted = {"a.x": 2, "b.y": 2, "c.z": 2}
    assert get_out_of_scope_writes(initial, gold, predicted) == ["b.y", "c.z"]
    assert get_out_of_scope_writes(initial, gold, predicted, allowed) == ["c.z"]
