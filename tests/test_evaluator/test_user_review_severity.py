"""Keep the two review paths and their severity counts consistent."""

import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from tau2.data_model.simulation import TerminationReason, UserOnlyReview
from tau2.evaluator.review_llm_judge import _parse_review_response
from tau2.evaluator.review_llm_judge_user_only import _parse_user_only_review_response
from tau2.metrics import agent_metrics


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
