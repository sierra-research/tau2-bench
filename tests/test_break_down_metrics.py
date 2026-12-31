from tau2.data_model.simulation import Info, Results
from tau2.metrics.break_down_metrics import result_reward_analysis
from tau2.runner.controller import make_infra_failure_sim


def _results(simulations):
    info = Info(
        git_commit="test",
        num_trials=1,
        max_steps=10,
        max_errors=2,
        agent_info={"implementation": "fixture"},
        user_info={"implementation": "fixture"},
        environment_info={"domain_name": "mock", "policy": "fixture"},
    )
    return Results(info=info, tasks=[], simulations=simulations)


def test_result_reward_analysis_skips_unscored_runs():
    failed = make_infra_failure_sim("fixture-task", trial=0, seed=0, error="boom")
    assert failed.reward_info is None
    df = result_reward_analysis(_results([failed]))
    assert df.empty
