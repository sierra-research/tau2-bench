"""Reward tests for the telecom domain: gold and broken runs.

The four checks are described in tests/test_domains/reward_replay.py.

Runs on the 114-task base split. The full 2,285-task set is covered by the
slow-marked test at the end of this file.
"""

import pytest

from tau2.data_model.tasks import RewardType
from tau2.registry import registry
from tests.test_domains.reward_replay import (
    accepted_and_changed_db,
    action_reward,
    agent_write_indices,
    deterministic_reward,
    drop,
    gold_actions,
    initial_environment,
    with_argument,
)

DOMAIN = "telecom"
TASKS = {task.id: task for task in registry.get_tasks_loader(DOMAIN)("base")}
_ENV = initial_environment(DOMAIN, next(iter(TASKS.values())))
WRITES = {task_id: agent_write_indices(_ENV, task) for task_id, task in TASKS.items()}

# Known failures: xfail(strict=True), so fixing the data or the evaluator makes
# the test fail until the entry is removed.
KNOWN_GOLD: dict = {}
KNOWN_DROP: dict = {}
KNOWN_WRONG: dict = {}
KNOWN_NOTHING: dict = {}
NOT_APPLICABLE_DROP: dict = {}

# (task id, action index, argument, a value the tool accepts that gold does not use)
WRONG_ARGUMENTS = [
    (
        "[mobile_data_issue]data_usage_exceeded|user_abroad_roaming_enabled_off[PERSONA:Easy]",
        0,
        "gb_amount",
        1.0,
    ),
    (
        "[mobile_data_issue]airplane_mode_on|data_saver_mode_on|user_abroad_roaming_disabled_on[PERSONA:None]",
        2,
        "line_id",
        "L1003",
    ),
]


def _params(cases, known):
    return [
        pytest.param(
            case,
            id=str(case),
            marks=[pytest.mark.xfail(strict=True, reason=known[case])]
            if case in known
            else [],
        )
        for case in cases
    ]


@pytest.mark.parametrize("task_id", _params(list(TASKS), KNOWN_GOLD))
def test_gold_replay_scores_one(task_id):
    task = TASKS[task_id]
    assert deterministic_reward(DOMAIN, task, gold_actions(task)) == 1.0


@pytest.mark.parametrize(
    "case",
    _params(
        [
            (task_id, index)
            for task_id, indexes in WRITES.items()
            for index in indexes
            if (task_id, index) not in NOT_APPLICABLE_DROP
        ],
        KNOWN_DROP,
    ),
)
def test_dropping_one_agent_write_scores_zero(case):
    task_id, index = case
    task = TASKS[task_id]
    assert deterministic_reward(DOMAIN, task, drop(gold_actions(task), index)) == 0.0


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            case,
            id=f"{case[0]}-{case[1]}-{case[2]}",
            marks=[pytest.mark.xfail(strict=True, reason=KNOWN_WRONG[case[:2]])]
            if case[:2] in KNOWN_WRONG
            else [],
        )
        for case in WRONG_ARGUMENTS
    ],
)
def test_valid_but_wrong_argument_scores_zero(case):
    task_id, index, argument, value = case
    task = TASKS[task_id]
    actions = with_argument(gold_actions(task), index, argument, value)
    accepted, response = accepted_and_changed_db(DOMAIN, task, actions, index)
    assert accepted, f"the changed call must succeed and change the DB: {response}"
    assert deterministic_reward(DOMAIN, task, actions) == 0.0


@pytest.mark.parametrize(
    "task_id",
    _params([task_id for task_id, indexes in WRITES.items() if indexes], KNOWN_NOTHING),
)
def test_doing_nothing_scores_zero_when_gold_writes(task_id):
    assert deterministic_reward(DOMAIN, TASKS[task_id], []) == 0.0


@pytest.mark.parametrize(
    "task_id",
    [
        task_id
        for task_id, task in TASKS.items()
        if RewardType.ACTION in task.evaluation_criteria.reward_basis
        and task.evaluation_criteria.actions
    ],
)
def test_action_check_alone_needs_every_reference_action(task_id):
    """The environment checks fail on the same runs, so they would hide a broken action check."""
    task = TASKS[task_id]
    actions = gold_actions(task)
    assert action_reward(DOMAIN, task, actions) == 1.0
    for index in WRITES[task_id]:
        assert action_reward(DOMAIN, task, drop(actions, index)) == 0.0
    assert action_reward(DOMAIN, task, []) == 0.0


@pytest.mark.slow
def test_full_task_set_gold_replays_and_doing_nothing_fails():
    """Gold replay and do-nothing over every telecom task, not just the base split."""
    failures = []
    for task in registry.get_tasks_loader(DOMAIN)(None):
        if deterministic_reward(DOMAIN, task, gold_actions(task)) != 1.0:
            failures.append(("gold", task.id))
        if agent_write_indices(_ENV, task) and deterministic_reward(DOMAIN, task, []):
            failures.append(("nothing", task.id))
    assert failures == []


# A task whose reward needs two independent outcomes: MMS works (user side,
# fixed by granting the messaging app the SMS permission at index 3) and the
# agent refuels the right amount (index 4). Each broken run must fail on its
# own assertion, so neither check can hide behind the other.
MMS_AND_REFUEL_TASK = "[mms_issue]bad_wifi_calling|break_apn_mms_setting|break_app_sms_permission|data_usage_exceeded[PERSONA:Hard]"
GRANT_SMS_PERMISSION, REFUEL = 3, 4


def _only_assertion(task, func_name):
    """The task graded on the one env assertion with this function name."""
    narrowed = task.model_copy(deep=True)
    criteria = narrowed.evaluation_criteria
    criteria.env_assertions = [
        a for a in criteria.env_assertions if a.func_name == func_name
    ]
    assert len(criteria.env_assertions) == 1, func_name
    return narrowed


@pytest.mark.parametrize(
    "mms_works,gb_amount",
    [
        pytest.param(True, None, id="gold"),
        pytest.param(True, 1.0, id="wrong_amount_only"),
        # More than requested must fail too: an "at least the requested
        # amount" check would wrongly pass this run.
        pytest.param(True, 3.0, id="too_much_amount_only"),
        pytest.param(False, None, id="mms_broken_only"),
        pytest.param(False, 1.0, id="both_broken"),
    ],
)
def test_mms_and_refuel_amount_are_both_required(mms_works, gb_amount):
    task = TASKS[MMS_AND_REFUEL_TASK]
    actions = gold_actions(task)
    assert actions[GRANT_SMS_PERMISSION].name == "grant_app_permission"
    assert actions[REFUEL].name == "refuel_data"
    amount_right = gb_amount is None
    if not amount_right:
        actions = with_argument(actions, REFUEL, "gb_amount", gb_amount)
    if not mms_works:
        actions = drop(actions, GRANT_SMS_PERMISSION)

    mms = _only_assertion(task, "assert_can_send_mms")
    amount = _only_assertion(task, "assert_data_refueling_amount")
    assert deterministic_reward(DOMAIN, mms, actions) == float(mms_works)
    assert deterministic_reward(DOMAIN, amount, actions) == float(amount_right)
    assert deterministic_reward(DOMAIN, task, actions) == float(
        mms_works and amount_right
    )
