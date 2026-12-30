"""Reward tests for the banking_knowledge domain: gold and broken runs.

The four checks are described in tests/test_domains/reward_replay.py.

Needs the knowledge extra (make test-knowledge); uses the offline bm25
retrieval variant.
"""

import pytest

from tau2.registry import registry
from tests.test_domains.reward_replay import (
    accepted_and_changed_db,
    agent_write_indices,
    deterministic_reward,
    drop,
    gold_actions,
    initial_environment,
    with_argument,
)

DOMAIN = "banking_knowledge"
TASKS = {task.id: task for task in registry.get_tasks_loader(DOMAIN)(None)}
_ENV = initial_environment(DOMAIN, next(iter(TASKS.values())))
WRITES = {task_id: agent_write_indices(_ENV, task) for task_id, task in TASKS.items()}

# Known failures: xfail(strict=True), so fixing the data or the evaluator makes
# the test fail until the entry is removed.
KNOWN_GOLD: dict = {}
_REPORT = (
    "new finding: submit_interest_discrepancy_report_7294 writes to an "
    "interest_discrepancy_reports table that TransactionalDB does not have, so "
    "the report is never stored or graded"
)
KNOWN_DROP: dict = {
    ("task_096", 10): _REPORT,
    ("task_096", 11): _REPORT,
    ("task_097", 14): _REPORT,
    ("task_097", 15): _REPORT,
    ("task_097", 16): _REPORT,
    ("task_097", 17): _REPORT,
}
KNOWN_WRONG: dict = {("task_093", 8): _REPORT}
KNOWN_NOTHING: dict = {}
NOT_APPLICABLE_DROP: dict = {}

# (task id, action index, argument, a value the tool accepts that gold does not use)
WRONG_ARGUMENTS = [
    (
        "task_072",
        7,
        "arguments",
        '{"account_id": "chk_lj82d4f1a9", "amount": 15.00, "credit_type": "fee_refund"}',
    ),
    (
        "task_045",
        14,
        "arguments",
        '{"user_id": "224959b99e", "credit_card_account_id": "cc_224959b99e_bsilver", '
        '"amount": 25.0, "reason": "retention_offer"}',
    ),
    ("task_005", 2, "new_email", "kenji.tanaka@yahoo.com"),
    (
        "task_093",
        8,
        "arguments",
        '{"account_id": "sav_sp93k4m7n2_silver", "user_id": "sp93k4m7n2", '
        '"expected_apy": 5.275, "actual_apy": 4.0, "amount_difference": 133.00}',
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
