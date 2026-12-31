"""Offline coverage of agent metrics for empty and partially scored runs."""

import pytest

from tau2.data_model.simulation import (
    Results,
    RewardInfo,
    SimulationRun,
    TerminationReason,
    TextRunConfig,
)
from tau2.metrics.agent_metrics import (
    compute_metrics,
    get_metrics_df,
    get_tasks_pass_hat_k,
    prepare_dfs,
)
from tau2.runner.controller import make_infra_failure_sim
from tau2.runner.helpers import get_info


@pytest.fixture(params=["no_tasks", "no_simulations", "infra_only"])
def empty_results(request, base_task):
    tasks = [] if request.param == "no_tasks" else [base_task]
    simulations = []
    if request.param == "infra_only":
        simulations.append(make_infra_failure_sim(base_task.id, 0, 0, "offline"))
    return Results(
        info=get_info(TextRunConfig(domain="mock", num_trials=1)),
        tasks=tasks,
        simulations=simulations,
    )


def test_empty_metrics_df(empty_results):
    df, max_k = get_metrics_df(empty_results)
    assert df.empty
    assert max_k == 0
    assert df["success"].dtype == bool
    assert {"termination_reason", "task_id", "task_num_actions"} <= set(df)


def test_empty_tasks_pass_hat_k(empty_results):
    tasks = get_tasks_pass_hat_k(empty_results)
    assert tasks.empty
    assert tasks.index.name == "task_id"
    assert "task_num_actions" in tasks
    assert not any(column.startswith("pass^") for column in tasks)


def test_prepare_empty_dfs(empty_results):
    df, tasks = prepare_dfs(empty_results)
    assert df.empty and tasks.empty
    assert "num_actions" in tasks
    assert "task_id" in tasks.reset_index()


def test_compute_empty_metrics(empty_results):
    metrics = compute_metrics(empty_results)
    assert metrics.avg_reward == metrics.avg_agent_cost == 0
    assert metrics.pass_hat_ks == {}
    assert metrics.total_simulations == metrics.total_tasks == 0
    assert metrics.infra_error_count == len(empty_results.simulations)


@pytest.mark.parametrize("with_infra_error", [False, True])
def test_scored_metrics(base_task, with_infra_error):
    simulations = [
        SimulationRun(
            id=str(trial),
            task_id=base_task.id,
            trial=trial,
            start_time="start",
            end_time="end",
            duration=1,
            agent_cost=0.25,
            termination_reason=TerminationReason.USER_STOP,
            reward_info=RewardInfo(reward=reward),
        )
        for trial, reward in enumerate([1, 0])
    ]
    tasks = [base_task]
    if with_infra_error:
        tasks.append(base_task.model_copy(update={"id": "infra"}))
        simulations.append(make_infra_failure_sim("infra", 0, 0, "offline"))
    results = Results(
        info=get_info(TextRunConfig(domain="mock", num_trials=2)),
        tasks=tasks,
        simulations=simulations,
    )

    df, max_k = get_metrics_df(results)
    assert max_k == 2
    assert df["success"].tolist() == [True, False]
    prepared, per_task = prepare_dfs(results)
    assert prepared.equals(df)
    assert per_task.index.tolist() == [base_task.id]
    assert per_task.loc[base_task.id, "num_actions"] == df["task_num_actions"].iloc[0]
    metrics = compute_metrics(results)
    assert metrics.pass_hat_ks == {1: 0.5, 2: 0.0}
    assert metrics.avg_reward == 0.5
    assert metrics.avg_agent_cost == 0.25
    assert metrics.total_simulations == 2
    assert metrics.total_tasks == 1
    assert metrics.infra_error_count == int(with_infra_error)
