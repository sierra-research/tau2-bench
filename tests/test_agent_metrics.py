from tau2.data_model.simulation import (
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


def test_termination_counts_cover_all_evaluated_runs():
    reasons = [
        TerminationReason.USER_STOP,
        TerminationReason.AGENT_STOP,
        TerminationReason.MAX_STEPS,
        TerminationReason.AGENT_ERROR,
        TerminationReason.TIMEOUT,
        TerminationReason.CONTEXT_WINDOW_EXCEEDED,
        TerminationReason.UNEXPECTED_ERROR,
    ]
    results = Results(
        info=Info(
            git_commit="abc123",
            num_trials=len(reasons),
            max_steps=100,
            max_errors=10,
            user_info=UserInfo(implementation="user_simulator"),
            agent_info={"implementation": "llm_agent"},
            environment_info=EnvironmentInfo(domain_name="mock", policy="test"),
        ),
        tasks=[
            Task(
                id="task",
                user_scenario=UserScenario(instructions="test"),
                evaluation_criteria=EvaluationCriteria(),
            )
        ],
        simulations=[
            SimulationRun(
                id=str(i),
                task_id="task",
                trial=i,
                start_time="start",
                end_time="end",
                duration=1,
                termination_reason=reason,
                messages=[],
                reward_info=RewardInfo(reward=float(i == 0)),
            )
            for i, reason in enumerate(reasons)
        ],
    )

    metrics = compute_metrics(results)
    assert metrics.avg_reward == 1 / len(reasons)
    assert metrics.termination_user_stop == metrics.termination_agent_stop == 1
    assert metrics.termination_max_steps == 1
    assert metrics.termination_error == 4
