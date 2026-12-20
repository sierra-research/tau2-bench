"""First-critical attribution must be independent of review list order."""

from itertools import permutations

import pytest
from rich.console import Console

from tau2.data_model.simulation import Results, TerminationReason
from tau2.metrics.agent_metrics import AgentMetrics, compute_metrics
from tau2.utils.display import ConsoleDisplay


def agent(turn=None, *, tick=None):
    return dict(
        source="agent",
        severity="critical",
        reasoning="a",
        turn_idx=turn,
        tick_start=tick,
    )


def user(turn=None, *, tick=None):
    return dict(
        source="user",
        severity="critical_hindered",
        reasoning="u",
        turn_idx=turn,
        tick_start=tick,
    )


@pytest.mark.parametrize(
    ("errors", "expected"),
    [
        ([], "none"),
        ([dict(agent(), severity="minor")], "none"),
        ([agent(), agent()], "agent"),
        ([user(), user()], "user"),
        ([agent(0), user(1)], "agent"),
        ([user(tick=0), agent(tick=2)], "user"),
        ([agent(1), user(1)], "ambiguous"),
        ([agent(tick=0), user(tick=0)], "ambiguous"),
        ([user(), agent()], "ambiguous"),
        ([agent(1), user()], "ambiguous"),
        ([agent(tick=4), user(1)], "ambiguous"),
        ([agent(1), agent(1), user(2)], "agent"),
        ([agent(2), user(1), user()], "user"),
        ([agent(2), user(1), agent()], "ambiguous"),
        ([agent(0), user(1), agent(1)], "agent"),
    ],
)
def test_first_critical_source(base_task, errors, expected):
    results = Results.model_validate(
        {
            "info": {
                "git_commit": "test",
                "num_trials": 1,
                "max_steps": 10,
                "max_errors": 1,
                "agent_info": {"implementation": "test"},
                "user_info": {"implementation": "test"},
                "environment_info": {"domain_name": "mock", "policy": "test"},
            },
            "tasks": [base_task],
            "simulations": [
                {
                    "id": "s",
                    "task_id": base_task.id,
                    "start_time": "start",
                    "end_time": "end",
                    "duration": 1,
                    "termination_reason": TerminationReason.USER_STOP,
                    "reward_info": {"reward": 1},
                    "agent_cost": 0,
                    "review": {"errors": errors, "has_errors": bool(errors)},
                }
            ],
        }
    )
    review = results.simulations[0].review
    for order in permutations(review.errors):
        review.errors = list(order)
        before = review.model_dump_json()
        metrics = compute_metrics(results)
        assert metrics.sims_by_first_critical_source == {expected: 1}
        assert review.model_dump_json() == before


def test_ambiguous_source_round_trip_and_display(monkeypatch):
    metrics = AgentMetrics(
        avg_reward=1,
        avg_agent_cost=0,
        pass_hat_ks={1: 1},
        total_simulations=2,
        sims_by_first_critical_source={"ambiguous": 1, "none": 1},
    )
    saved = AgentMetrics.model_validate_json(metrics.model_dump_json())
    console = Console(width=160, color_system=None)
    monkeypatch.setattr(ConsoleDisplay, "console", console)
    with console.capture() as output:
        ConsoleDisplay.display_agent_metrics(saved)
    assert "1 ambiguous" in output.get()
    assert "1 none" in output.get()
