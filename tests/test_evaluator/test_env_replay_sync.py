"""Regression tests for gold-replay tool sync and strict_replay forwarding."""

import pytest

from tau2.data_model.message import (
    AssistantMessage,
    Tick,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.data_model.semantic_communication import CommunicateScoring
from tau2.data_model.simulation import SimulationRun, TerminationReason
from tau2.data_model.tasks import (
    Action,
    EvaluationCriteria,
    RewardType,
    Task,
    UserScenario,
)
from tau2.domains.telecom.environment import (
    get_environment as get_telecom_environment,
)
from tau2.domains.telecom.environment import get_tasks as get_telecom_tasks
from tau2.environment.db import DB
from tau2.environment.environment import Environment
from tau2.environment.toolkit import ToolKitBase, ToolType, is_tool
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tau2.evaluator.evaluator_env import (
    EnvironmentEvaluator,
    FullDuplexEnvironmentEvaluator,
)
from tau2.orchestrator.modes import CommunicationMode


class _AgentDB(DB):
    bill_status: str = "overdue"


class _UserDB(DB):
    pending_bill_request: bool = False
    paid: bool = False


class _AgentTools(ToolKitBase):
    db: _AgentDB

    @is_tool(ToolType.WRITE)
    def request_payment(self) -> str:
        """Send a payment request to the user."""
        self.db.bill_status = "awaiting_payment"
        return "payment_requested"


class _UserTools(ToolKitBase):
    db: _UserDB

    @is_tool(ToolType.WRITE)
    def pay_bill(self) -> str:
        """Pay an active payment request."""
        if not self.db.pending_bill_request:
            return "no_payment_request"
        self.db.paid = True
        return "bill_paid"


class _SyncingEnvironment(Environment):
    """Minimal dual-DB environment whose state transitions require sync_tools()."""

    def __init__(self, solo_mode: bool = False):
        super().__init__(
            domain_name="sync_test",
            policy="",
            tools=_AgentTools(_AgentDB()),
            user_tools=_UserTools(_UserDB()),
            solo_mode=solo_mode,
        )

    def sync_tools(self):
        if self.user_tools.db.paid:
            self.tools.db.bill_status = "paid"
            self.user_tools.db.pending_bill_request = False
        elif self.tools.db.bill_status == "awaiting_payment":
            self.user_tools.db.pending_bill_request = True


def _make_sync_task() -> Task:
    return Task(
        id="sync_payment_task",
        user_scenario=UserScenario(instructions="Pay the overdue bill."),
        evaluation_criteria=EvaluationCriteria(
            actions=[
                Action(
                    action_id="a1",
                    requestor="assistant",
                    name="request_payment",
                    arguments={},
                ),
                Action(
                    action_id="a2",
                    requestor="user",
                    name="pay_bill",
                    arguments={},
                ),
            ],
            reward_basis=[RewardType.DB],
        ),
    )


def _run_golden_half_duplex(env: Environment, task: Task) -> list:
    init_data = task.initial_state.initialization_data if task.initial_state else None
    init_actions = (
        task.initial_state.initialization_actions if task.initial_state else None
    )
    init_msgs = (
        list(task.initial_state.message_history)
        if task.initial_state and task.initial_state.message_history
        else []
    )
    env.set_state(init_data, init_actions, init_msgs)
    trajectory = list(init_msgs)
    for idx, action in enumerate(task.evaluation_criteria.actions or []):
        tc = ToolCall(
            id=f"tc_{idx}",
            name=action.name,
            arguments=action.arguments,
            requestor=action.requestor,
        )
        if action.requestor == "assistant":
            trajectory.append(AssistantMessage(role="assistant", tool_calls=[tc]))
        else:
            trajectory.append(UserMessage(role="user", tool_calls=[tc]))
        trajectory.append(env.get_response(tc))
    return trajectory


def _run_golden_full_duplex(env: Environment, task: Task) -> list[Tick]:
    init_data = task.initial_state.initialization_data if task.initial_state else None
    init_actions = (
        task.initial_state.initialization_actions if task.initial_state else None
    )
    init_msgs = (
        list(task.initial_state.message_history)
        if task.initial_state and task.initial_state.message_history
        else []
    )
    env.set_state(init_data, init_actions, init_msgs)
    ticks: list[Tick] = []
    for idx, action in enumerate(task.evaluation_criteria.actions or []):
        tc = ToolCall(
            id=f"tc_{idx}",
            name=action.name,
            arguments=action.arguments,
            requestor=action.requestor,
        )
        tm = env.get_response(tc)
        if action.requestor == "assistant":
            ticks.append(
                Tick(
                    tick_id=idx,
                    timestamp=f"2026-01-01T00:00:{idx:02d}",
                    agent_tool_calls=[tc],
                    agent_tool_results=[tm],
                )
            )
        else:
            ticks.append(
                Tick(
                    tick_id=idx,
                    timestamp=f"2026-01-01T00:00:{idx:02d}",
                    user_tool_calls=[tc],
                    user_tool_results=[tm],
                )
            )
    return ticks


def test_environment_evaluator_syncs_gold_tools_between_actions():
    """Gold replay must invoke sync_tools() after each golden action (half-duplex)."""
    task = _make_sync_task()
    trajectory = _run_golden_half_duplex(_SyncingEnvironment(), task)

    reward_info = EnvironmentEvaluator.calculate_reward(
        environment_constructor=_SyncingEnvironment,
        task=task,
        full_trajectory=trajectory,
    )

    assert reward_info.db_check is not None
    assert reward_info.db_check.db_match is True
    assert reward_info.db_check.db_reward == 1.0
    assert reward_info.reward == 1.0


def test_full_duplex_environment_evaluator_syncs_gold_tools_between_actions():
    """Gold replay must invoke sync_tools() after each golden action (full-duplex)."""
    task = _make_sync_task()
    ticks = _run_golden_full_duplex(_SyncingEnvironment(), task)

    reward_info = FullDuplexEnvironmentEvaluator.calculate_reward(
        environment_constructor=_SyncingEnvironment,
        task=task,
        full_trajectory=ticks,
    )

    assert reward_info.db_check is not None
    assert reward_info.db_check.db_match is True
    assert reward_info.db_check.db_reward == 1.0
    assert reward_info.reward == 1.0


def test_environment_evaluator_still_fails_when_predicted_skips_payment():
    """Fixing gold sync must still score incomplete trajectories as DB mismatch."""
    task = _make_sync_task()
    env = _SyncingEnvironment()
    tc = ToolCall(
        id="tc_0", name="request_payment", arguments={}, requestor="assistant"
    )
    tm = env.get_response(tc)
    incomplete_trajectory = [
        AssistantMessage(role="assistant", tool_calls=[tc]),
        tm,
    ]

    reward_info = EnvironmentEvaluator.calculate_reward(
        environment_constructor=_SyncingEnvironment,
        task=task,
        full_trajectory=incomplete_trajectory,
    )

    assert reward_info.db_check is not None
    assert reward_info.db_check.db_match is False
    assert reward_info.reward == 0.0


@pytest.mark.parametrize(
    "task_id",
    [
        "[service_issue]airplane_mode_on|overdue_bill_suspension[PERSONA:None]",
        "[mobile_data_issue]data_usage_exceeded|user_abroad_roaming_enabled_off[PERSONA:Easy]",
    ],
)
def test_telecom_golden_trajectory_matches_gold_db_both_modes(task_id: str):
    """Official telecom golden trajectories must pass db_check in half- and full-duplex."""
    task = next(t for t in get_telecom_tasks("base") if t.id == task_id)

    half_duplex_traj = _run_golden_half_duplex(get_telecom_environment(), task)
    hd_reward = EnvironmentEvaluator.calculate_reward(
        environment_constructor=get_telecom_environment,
        task=task,
        full_trajectory=half_duplex_traj,
    )
    assert hd_reward.db_check is not None
    assert hd_reward.db_check.db_match is True
    assert hd_reward.db_check.db_reward == 1.0

    full_duplex_ticks = _run_golden_full_duplex(get_telecom_environment(), task)
    fd_reward = FullDuplexEnvironmentEvaluator.calculate_reward(
        environment_constructor=get_telecom_environment,
        task=task,
        full_trajectory=full_duplex_ticks,
    )
    assert fd_reward.db_check is not None
    assert fd_reward.db_check.db_match is True
    assert fd_reward.db_check.db_reward == 1.0


@pytest.mark.parametrize(
    "eval_type",
    [
        EvaluationType.ALL_IGNORE_BASIS,
        EvaluationType.ALL_WITH_NL_ASSERTIONS_IGNORE_BASIS,
    ],
)
def test_evaluate_simulation_forwards_strict_replay_in_ignore_basis_modes(
    eval_type: EvaluationType,
):
    """ALL_IGNORE_BASIS and ALL_WITH_NL_ASSERTIONS_IGNORE_BASIS must forward strict_replay."""
    task = Task(
        id="strict_replay_ignore_basis",
        user_scenario=UserScenario(instructions="Create a task."),
        evaluation_criteria=EvaluationCriteria(
            actions=[
                Action(
                    action_id="create_1",
                    requestor="assistant",
                    name="create_task",
                    arguments={"user_id": "user_1", "title": "Important Meeting"},
                )
            ],
            reward_basis=[RewardType.DB],
        ),
    )
    drifted_messages = [
        AssistantMessage(
            role="assistant",
            tool_calls=[
                ToolCall(
                    id="tc_1",
                    name="create_task",
                    arguments={"user_id": "user_1", "title": "Important Meeting"},
                )
            ],
        ),
        ToolMessage(
            id="tc_1",
            role="tool",
            content='{"task_id": "task_2", "title": "Important Meeting (legacy format)", "description": null, "status": "pending"}',
        ),
        AssistantMessage(role="assistant", content="Done."),
    ]
    sim = SimulationRun(
        id="sim_drifted",
        task_id=task.id,
        start_time="2026-01-01T00:00:00",
        end_time="2026-01-01T00:00:01",
        duration=1.0,
        termination_reason=TerminationReason.USER_STOP,
        messages=drifted_messages,
    )

    with pytest.raises(ValueError):
        evaluate_simulation(
            simulation=sim,
            task=task,
            evaluation_type=eval_type,
            solo_mode=False,
            domain="mock",
            mode=CommunicationMode.HALF_DUPLEX,
            strict_replay=True,
            communicate_scoring=CommunicateScoring(scorer="substring"),
        )

    reward_info = evaluate_simulation(
        simulation=sim,
        task=task,
        evaluation_type=eval_type,
        solo_mode=False,
        domain="mock",
        mode=CommunicationMode.HALF_DUPLEX,
        strict_replay=False,
        communicate_scoring=CommunicateScoring(scorer="substring"),
    )
    assert reward_info.reward == 1.0
    assert reward_info.db_check is not None
    assert reward_info.db_check.db_match is True
