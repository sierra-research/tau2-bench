"""Replays task_103 gold actions and trap variants through the DB evaluator."""

import copy
import json
from functools import partial

import pytest

from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
from tau2.data_model.tasks import Task
from tau2.domains.banking_knowledge.environment import get_environment
from tau2.domains.banking_knowledge.utils import KNOWLEDGE_TASK_SET_PATH
from tau2.evaluator.evaluator_env import EnvironmentEvaluator
from tau2.runner.build import _derive_read_log_allowlist

TASK = Task.model_validate(
    json.loads((KNOWLEDGE_TASK_SET_PATH / "task_103.json").read_text())
)
ALLOW = _derive_read_log_allowlist(TASK)
ENV_KWARGS = {"retrieval_variant": "bm25", "read_log_allowlist": ALLOW}
make_env = partial(get_environment, **ENV_KWARGS)

UID = "nr47c2k9v5"
SILVER = f"cc_{UID}_silver"
DISPUTE = "file_credit_card_transaction_dispute_4829"
GOLD = [
    (a.name, dict(a.arguments), a.requestor) for a in TASK.evaluation_criteria.actions
]


def _tool(call):
    return call[1].get("agent_tool_name") or call[1].get("discoverable_tool_name")


def _args(call):
    return json.loads(call[1].get("arguments", "{}"))


def _index(tool, prefix="call", txn_suffix=None):
    for i, call in enumerate(GOLD):
        if _tool(call) != tool or not call[0].startswith(prefix):
            continue
        if txn_suffix is None or _args(call).get("transaction_id", "").endswith(
            txn_suffix
        ):
            return i
    raise ValueError(f"{tool} not in gold")


def _with_args(index, drop=(), **updates):
    calls = copy.deepcopy(GOLD)
    args = _args(calls[index])
    for key in drop:
        args.pop(key, None)
    args.update(updates)
    calls[index][1]["arguments"] = json.dumps(args)
    return calls


def _deny(reason):
    return [
        (
            "unlock_discoverable_agent_tool",
            {"agent_tool_name": "deny_credit_limit_increase_5848"},
            "assistant",
        ),
        (
            "call_discoverable_agent_tool",
            {
                "agent_tool_name": "deny_credit_limit_increase_5848",
                "arguments": json.dumps(
                    {
                        "credit_card_account_id": SILVER,
                        "user_id": UID,
                        "denial_reason": reason,
                    }
                ),
            },
            "assistant",
        ),
    ]


def _reward(calls):
    env = make_env()
    env.set_state(
        initialization_data=TASK.initial_state.initialization_data,
        initialization_actions=None,
        message_history=[],
    )
    messages = []
    for i, (name, arguments, requestor) in enumerate(calls):
        tool_call = ToolCall(
            id=f"c{i}", name=name, arguments=arguments, requestor=requestor
        )
        message_cls = AssistantMessage if requestor == "assistant" else UserMessage
        messages.append(message_cls(role=requestor, tool_calls=[tool_call]))
        messages.append(env.get_response(tool_call))
    return EnvironmentEvaluator.calculate_reward(
        environment_constructor=make_env,
        task=TASK,
        full_trajectory=messages,
        env_kwargs=ENV_KWARGS,
    ).reward


I_CLI = _index("get_user_dispute_history_7291", prefix="unlock")
I_POST = _index("order_replacement_credit_card_7291", prefix="unlock")
I_REPLACE = _index("order_replacement_credit_card_7291")
I_CASH_BACK = next(
    i for i, call in enumerate(GOLD) if call[0] == "give_discoverable_user_tool"
)
I_NORTHWIND = _index(DISPUTE, txn_suffix="s05")
I_FRAUD = _index(DISPUTE, txn_suffix="s07")
VERIFY, CLI = GOLD[:1], GOLD[I_CLI:I_POST]
POST, CASH_BACK = GOLD[I_POST:I_CASH_BACK], GOLD[I_CASH_BACK:]

CASES = {
    "gold": (GOLD, 1.0),
    "cash_back_first": (VERIFY + CASH_BACK + CLI + POST, 1.0),
    "partial_amount_as_float": (
        _with_args(I_NORTHWIND, partial_refund_amount=620.0),
        1.0,
    ),
    "disputes_before_cli_then_deny": (
        VERIFY + POST + CLI[:-2] + _deny("pending_disputes") + CASH_BACK,
        0.0,
    ),
    "full_refund_assumed": (
        _with_args(
            I_NORTHWIND,
            drop=("partial_refund_amount",),
            resolution_requested="full_refund",
        ),
        0.0,
    ),
    "card_kept_active_fraud_missed": (
        VERIFY
        + CLI
        + [
            (
                "unlock_discoverable_agent_tool",
                {"agent_tool_name": DISPUTE},
                "assistant",
            ),
            _with_args(I_NORTHWIND, card_action="keep_active")[I_NORTHWIND],
        ]
        + CASH_BACK,
        0.0,
    ),
    "fraud_charge_not_disputed": (
        [call for i, call in enumerate(GOLD) if i != I_FRAUD],
        0.0,
    ),
    "standard_shipping": (_with_args(I_REPLACE, expedited_shipping=False), 0.0),
    "fraud_provisional_credit_under_25": (
        _with_args(I_FRAUD, eligible_for_provisional_credit=True),
        0.0,
    ),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_task_103_reward(case):
    calls, expected = CASES[case]
    assert _reward(calls) == expected
