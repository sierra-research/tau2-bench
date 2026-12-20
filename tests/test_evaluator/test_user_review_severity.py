"""Keep the two review paths and their severity counts consistent."""

import json
from collections import Counter
from itertools import permutations
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import pandas as pd
import pytest
from rich.console import Console

from tau2.data_model.simulation import Results, TerminationReason, UserOnlyReview
from tau2.evaluator.review_llm_judge import _parse_review_response
from tau2.evaluator.review_llm_judge_user_only import _parse_user_only_review_response
from tau2.metrics import agent_metrics
from tau2.utils.display import ConsoleDisplay


class TestUserReviewSeverity(TestCase):
    def test_user_only_round_trip(self):
        for severity, critical in [
            ("minor", False),
            ("critical_helped", True),
            ("critical_hindered", True),
            ("critical", True),
            (None, False),
        ]:
            with self.subTest(severity=severity):
                raw = json.dumps({"errors": [{"severity": severity, "tick_start": 12}]})
                summary, user, serious, found, errors = (
                    _parse_user_only_review_response(raw)
                )
                self.assertEqual((user, serious, found), (True, critical, True))
                review = UserOnlyReview(
                    summary=summary,
                    user_error=user,
                    critical_user_error=serious,
                    has_errors=found,
                    errors=errors,
                )
                saved = UserOnlyReview.model_validate_json(review.model_dump_json())
                self.assertEqual(saved.errors[0].severity, severity)
                self.assertEqual(saved.errors[0].tick_start, 12)

    def test_unknown_severity_remains_unspecified(self):
        raw = '{"errors":[{"severity":"unrecognized"}]}'
        _, _, serious, _, errors = _parse_user_only_review_response(raw)
        self.assertFalse(serious)
        self.assertIsNone(errors[0].severity)

    def test_legacy_critical_in_combined_review_respects_role(self):
        for role in ("user", "agent"):
            with self.subTest(role=role):
                raw = json.dumps({"errors": [{"source": role, "severity": "critical"}]})
                _, _, _, serious, _, errors = _parse_review_response(raw)
                self.assertEqual(serious, role == "user")
                self.assertEqual(errors[0].severity, "critical")

    def test_legacy_critical_is_not_downgraded_by_a_later_minor_error(self):
        review = UserOnlyReview.model_validate_json(
            '{"has_errors":true,"errors":[{"reasoning":"a","severity":"critical"},'
            '{"reasoning":"b","severity":"minor"}]}'
        )
        sim = SimpleNamespace(
            task_id="t",
            termination_reason=TerminationReason.USER_STOP,
            reward_info=None,
            auth_classification=None,
            info=None,
            review=None,
            user_only_review=review,
        )
        frame = pd.DataFrame({"reward": [1.0], "agent_cost": [0.0]})
        with patch.object(agent_metrics, "prepare_dfs", return_value=(frame, frame)):
            metrics = agent_metrics.compute_metrics(SimpleNamespace(simulations=[sim]))
        self.assertEqual(metrics.sims_by_max_user_severity, {"critical": 1})
        self.assertEqual(metrics.sims_with_critical_user_errors, 1)
        self.assertEqual(metrics.sims_by_first_critical_source, {"user": 1})


@pytest.mark.parametrize("field", ["review", "user_only_review"])
@pytest.mark.parametrize(
    ("severities", "bucket"),
    [
        (("critical_helped", "critical"), "critical_helped"),
        (("critical_hindered", "critical"), "critical_hindered"),
        (("critical_helped", "critical_hindered"), "critical_mixed"),
        (("critical_helped", "critical_hindered", "critical"), "critical_mixed"),
        (
            ("critical_helped", "critical_hindered", "critical_hindered"),
            "critical_mixed",
        ),
        (("critical", "minor", None), "critical"),
        (("minor", None), "minor"),
        ((None,), "unknown"),
        ((), "none"),
    ],
)
def test_user_severity_is_order_independent(base_task, field, severities, bucket):
    errors = [
        dict(reasoning="test", severity=sev, turn_idx=i, error_tags=["other"])
        for i, sev in enumerate(severities)
    ]
    if field == "review":
        for error in errors:
            error["source"] = "user"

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
                    field: {"errors": errors, "has_errors": bool(errors)},
                }
            ],
        }
    )
    review = getattr(results.simulations[0], field)
    counts = Counter(s or "unknown" for s in severities)
    critical = bucket.startswith("critical")
    for order in permutations(review.errors):
        review.errors = list(order)
        metrics = agent_metrics.compute_metrics(results)
        assert metrics.sims_by_max_user_severity == {bucket: 1}
        assert metrics.sims_with_critical_user_errors == int(critical)
        assert metrics.sims_by_first_critical_source == {
            "user" if critical else "none": 1
        }
        assert metrics.user_errors_by_severity == counts
        assert metrics.user_error_tags_by_severity.get("other", {}) == counts
        assert review.errors == list(order)


def test_mixed_is_a_simulation_bucket_only(monkeypatch):
    raw = '{"errors":[{"source":"user","severity":"critical_mixed"}]}'
    for parse in (_parse_review_response, _parse_user_only_review_response):
        assert parse(raw)[-1][0].severity is None

    metrics = agent_metrics.AgentMetrics(
        avg_reward=1,
        avg_agent_cost=0,
        pass_hat_ks={1: 1},
        total_simulations=1,
        user_errors_by_severity={"critical_helped": 1, "critical_hindered": 1},
        sims_by_max_user_severity={"critical_mixed": 1},
    )
    console = Console(width=160, color_system=None)
    monkeypatch.setattr(ConsoleDisplay, "console", console)
    with console.capture() as output:
        ConsoleDisplay.display_agent_metrics(metrics)
    assert "1 critical mixed" in output.get()
    assert "critical mixed=" not in output.get()
