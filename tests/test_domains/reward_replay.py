"""Shared helpers for the per-domain reward tests (test_reward_<domain>.py).

Each domain test replays scripted tool-call trajectories through the real
environment and scores them with the deterministic evaluators, the same way
tests/test_domains/test_intake/test_reward_intake.py does for intake:

1. **Gold replay**: the task's reference actions score 1.0.
2. **Drop one write**: the reference actions minus one agent write score 0.0.
3. **Valid but wrong argument**: one agent write with a different argument
   value that the tool accepts and that changes the database scores 0.0.
4. **Do nothing**: an empty trajectory scores 0.0 when the reference has an
   agent write.

Only the deterministic reward components are computed (DB and ENV_ASSERTION
via EnvironmentEvaluator, plus ACTION when it is in the reward basis). The
NL_ASSERTION and COMMUNICATE judges call a model and are not run here, so a
1.0 below means "the deterministic part of the reward passes".
"""

import json
from copy import deepcopy
from functools import partial
from typing import Any, Callable, Optional

from tau2.data_model.message import (
    AssistantMessage,
    Message,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.data_model.tasks import Action, RewardType, Task
from tau2.environment.environment import Environment
from tau2.environment.toolkit import MUTATES_STATE_ATTR, get_tool_types
from tau2.evaluator.evaluator_action import ActionEvaluator
from tau2.evaluator.evaluator_env import EnvironmentEvaluator
from tau2.registry import registry
from tau2.runner.build import _derive_read_log_allowlist


def env_constructor(domain: str, task: Task) -> Callable[..., Environment]:
    """The environment constructor a live run would grade this task with."""
    constructor = registry.get_env_constructor(domain)
    if domain == "banking_knowledge":
        # Offline retrieval variant; grading only depends on the DB, and the
        # read-log allowlist matches what the runner passes for live grading.
        return partial(
            constructor,
            retrieval_variant="bm25",
            read_log_allowlist=_derive_read_log_allowlist(task),
        )
    return constructor


def initial_environment(domain: str, task: Task) -> Environment:
    env = env_constructor(domain, task)()
    state = task.initial_state
    env.set_state(
        initialization_data=state.initialization_data if state else None,
        initialization_actions=state.initialization_actions if state else None,
        message_history=list(state.message_history or []) if state else [],
    )
    return env


def replay(
    domain: str, task: Task, actions: list[Action]
) -> tuple[Environment, list[Message]]:
    """Run the actions as tool calls and return the environment and messages."""
    env = initial_environment(domain, task)
    messages: list[Message] = []
    for index, action in enumerate(actions):
        call = ToolCall(
            id=f"call_{index}",
            name=action.name,
            arguments=deepcopy(action.arguments),
            requestor=action.requestor,
        )
        message_cls = UserMessage if action.requestor == "user" else AssistantMessage
        messages.append(
            message_cls(role=action.requestor, content=None, tool_calls=[call])
        )
        messages.append(env.get_response(call))
    return env, messages


def deterministic_reward(domain: str, task: Task, actions: list[Action]) -> float:
    """Reward from the DB, ENV_ASSERTION and ACTION checks for these actions."""
    _, messages = replay(domain, task, actions)
    state = task.initial_state
    history = list(state.message_history or []) if state else []
    reward = EnvironmentEvaluator.calculate_reward(
        environment_constructor=env_constructor(domain, task),
        task=task,
        full_trajectory=history + messages,
    ).reward
    if RewardType.ACTION in task.evaluation_criteria.reward_basis:
        reward *= _action_reward(domain, task, messages)
    return reward


def _action_reward(domain: str, task: Task, messages: list[Message]) -> float:
    env = initial_environment(domain, task)
    tool_types = get_tool_types(env.tools)
    if env.user_tools is not None:
        tool_types.update(get_tool_types(env.user_tools))
    return ActionEvaluator.calculate_reward(
        task=task, full_trajectory=messages, tool_types=tool_types
    ).reward


def action_reward(domain: str, task: Task, actions: list[Action]) -> float:
    """The action check alone, which the other checks can otherwise mask."""
    _, messages = replay(domain, task, actions)
    return _action_reward(domain, task, messages)


def gold_actions(task: Task) -> list[Action]:
    return [
        action.model_copy(deep=True)
        for action in task.evaluation_criteria.actions or []
    ]


def _is_agent_write(env: Environment, action: Action) -> bool:
    if action.requestor != "assistant" or not env.tools.has_tool(action.name):
        return False
    if not env.tools.tool_mutates_state(action.name):
        return False
    if action.name == "call_discoverable_agent_tool":
        # banking_knowledge: the wrapper is a WRITE tool, but only calls to
        # discoverable tools that mutate state are writes.
        tool = env.tools.get_discoverable_tools().get(
            action.arguments.get("agent_tool_name")
        )
        return tool is not None and getattr(tool, MUTATES_STATE_ATTR, False)
    return True


def agent_write_indices(env: Environment, task: Task) -> list[int]:
    """Indexes of reference actions that are agent writes, for drop-one checks.

    Left out: user-side actions (performed by the user simulator, not the
    agent under test), and an action whose exact duplicate (same tool,
    requestor and arguments) is also in the reference, since dropping one copy
    of a repeated call need not change the outcome.
    """
    actions = task.evaluation_criteria.actions or []

    def key(action: Action) -> tuple:
        return (
            action.requestor,
            action.name,
            json.dumps(action.arguments, sort_keys=True),
        )

    counts: dict[tuple, int] = {}
    for action in actions:
        counts[key(action)] = counts.get(key(action), 0) + 1
    return [
        index
        for index, action in enumerate(actions)
        if _is_agent_write(env, action) and counts[key(action)] == 1
    ]


def with_argument(
    actions: list[Action], index: int, argument: str, value: Any
) -> list[Action]:
    changed = [action.model_copy(deep=True) for action in actions]
    assert argument in changed[index].arguments, (index, argument)
    assert changed[index].arguments[argument] != value, "not a change"
    changed[index].arguments[argument] = deepcopy(value)
    return changed


def accepted_and_changed_db(
    domain: str, task: Task, actions: list[Action], index: int
) -> tuple[bool, Optional[str]]:
    """Whether the call at index succeeded and the final DB differs from gold."""
    env, messages = replay(domain, task, actions)
    result: ToolMessage = messages[2 * index + 1]
    gold_env, _ = replay(domain, task, gold_actions(task))
    changed = (env.get_db_hash(), env.get_user_db_hash()) != (
        gold_env.get_db_hash(),
        gold_env.get_user_db_hash(),
    )
    return (not result.error and changed), result.content


def drop(actions: list[Action], index: int) -> list[Action]:
    return actions[:index] + actions[index + 1 :]
