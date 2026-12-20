"""Keep infrastructure failures out of the pass^k denominator."""

import pytest

from tau2.data_model.simulation import (
    Info,
    Results,
    RewardInfo,
    SimulationRun,
    TerminationReason,
)
from tau2.metrics.agent_metrics import compute_metrics, get_metrics_df
from tau2.runner.controller import make_infra_failure_sim
from tau2.scripts.leaderboard.prepare_submission import get_metrics


class StringResults(Results):
    def to_df(self):
        # Exercise string comparison on pandas 2.x without requiring pyarrow.
        return super().to_df().astype({"termination_reason": "string[python]"})


@pytest.mark.parametrize("results_cls", [Results, StringResults])
@pytest.mark.parametrize("has_reward", [False, True])
def test_exclude_infrastructure_trials(base_task, results_cls, has_reward):
    trials = [
        SimulationRun(
            id=f"trial-{i}",
            trial=i,
            task_id=base_task.id,
            start_time="start",
            end_time="end",
            duration=1,
            termination_reason=TerminationReason.USER_STOP,
            reward_info=RewardInfo(reward=reward),
            agent_cost=0.25,
        )
        for i, reward in enumerate([1.0, 0.0])
    ]
    failed = make_infra_failure_sim(base_task.id, trial=2, seed=42, error="offline")
    if has_reward:
        failed.reward_info = RewardInfo(reward=1.0)
        failed.agent_cost = 10.0
    results = results_cls(
        info=Info(
            git_commit="test",
            num_trials=3,
            max_steps=10,
            max_errors=1,
            user_info={"implementation": "user_simulator"},
            agent_info={"implementation": "llm_agent"},
            environment_info={"domain_name": "mock", "policy": "test"},
        ),
        tasks=[base_task],
        simulations=[*trials, failed],
    )
    metrics = compute_metrics(results)
    assert metrics.total_simulations == 2
    assert metrics.infra_error_count == 1
    assert metrics.avg_reward == 0.5
    assert metrics.avg_agent_cost == 0.25
    assert metrics.pass_hat_ks == {1: 0.5, 2: 0.0}

    frame, max_k = get_metrics_df(results)
    assert frame.simulation_id.tolist() == ["trial-0", "trial-1"]
    assert max_k == 2

    _, domains, _, _ = get_metrics([results])
    exported = domains["mock"]
    assert exported.pass_1 == 50.0
    assert exported.pass_2 == 0.0
    assert exported.pass_3 is None
    assert exported.cost == 0.25
