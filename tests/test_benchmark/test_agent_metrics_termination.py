"""Regression tests for infrastructure-error termination counts."""

import pytest

from tau2.data_model.simulation import (
    AgentInfo,
    Info,
    Results,
    RewardInfo,
    SimulationRun,
    TerminationReason,
    UserInfo,
)
from tau2.data_model.tasks import EvaluationCriteria, Task, UserScenario
from tau2.environment.environment import EnvironmentInfo
from tau2.metrics.agent_metrics import compute_metrics


@pytest.mark.parametrize(
    "reasons",
    [
        [],
        [TerminationReason.INFRASTRUCTURE_ERROR],
        [TerminationReason.INFRASTRUCTURE_ERROR] * 3,
        [TerminationReason.INFRASTRUCTURE_ERROR, TerminationReason.USER_STOP],
        [TerminationReason.USER_STOP],
    ],
    ids=["empty", "one-infra", "all-infra", "mixed", "normal"],
)
def test_infrastructure_error_termination_count(reasons):
    info = Info(
        git_commit="test",
        num_trials=max(1, len(reasons)),
        max_steps=10,
        max_errors=2,
        user_info=UserInfo(implementation="test"),
        agent_info=AgentInfo(implementation="test"),
        environment_info=EnvironmentInfo(domain_name="mock", policy="test"),
    )
    task = Task(
        id="t0",
        user_scenario=UserScenario(instructions="test"),
        evaluation_criteria=EvaluationCriteria(),
    )
    simulations = [
        SimulationRun(
            id=f"sim-{i}",
            task_id=task.id,
            start_time="2026-01-01T00:00:00",
            end_time="2026-01-01T00:00:01",
            duration=1.0,
            trial=i,
            termination_reason=reason,
            messages=[],
            reward_info=(
                None
                if reason == TerminationReason.INFRASTRUCTURE_ERROR
                else RewardInfo(reward=1.0)
            ),
            agent_cost=(
                None if reason == TerminationReason.INFRASTRUCTURE_ERROR else 0.0
            ),
        )
        for i, reason in enumerate(reasons)
    ]
    results = Results(info=info, tasks=[task], simulations=simulations)

    metrics = compute_metrics(results)

    expected = reasons.count(TerminationReason.INFRASTRUCTURE_ERROR)
    assert metrics.infra_error_count == expected
    assert metrics.total_simulations == len(reasons) - expected
    assert metrics.termination_infrastructure_error == expected
