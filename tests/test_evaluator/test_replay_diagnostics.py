"""Distinguish a strict replay error from a changed database in the DB warning."""

import logging
from unittest.mock import Mock

import pytest

from tau2.environment.environment import Environment
from tau2.evaluator import evaluator_env

WARNING = (
    "The replayed database differs from the live database; the DB "
    "check grades the live database."
)


def _environment(agent: str, user: str | None) -> Environment:
    """Return an environment exposing exactly the two recorded hash values."""
    env = Mock(spec=Environment)
    env.get_db_hash.return_value = agent
    env.get_user_db_hash.return_value = user
    return env


@pytest.fixture
def db_logs(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> pytest.LogCaptureFixture:
    """Capture only the DB comparison, independently of Loguru's global sinks."""
    logger = logging.getLogger(__name__)
    caplog.set_level(logging.WARNING, logger=logger.name)
    monkeypatch.setattr(evaluator_env, "logger", logger)
    return caplog


class TestCheckDb:
    """Preserve the combined diagnostic while narrowing the DB-specific warning."""

    class TestPassingCases:
        @pytest.mark.parametrize("error", [None, "tool response mismatch"])
        @pytest.mark.parametrize("user", [None, "user"])
        def test_matching_hashes(
            self, db_logs: pytest.LogCaptureFixture, error: str | None, user: str | None
        ) -> None:
            target = _environment("a", user)
            replay = _environment("a", user)
            check, info = evaluator_env.check_db(target, replay, "a", user, error)
            stored, _ = evaluator_env.check_db(target, replay, None, None, None)
            assert check.db_reward == stored.db_reward == 1.0
            assert info == {
                "replay_divergence": error is not None,
                "replay_error": error,
            }
            assert db_logs.messages == []

        def test_no_live_hashes(self, db_logs: pytest.LogCaptureFixture) -> None:
            check, info = evaluator_env.check_db(
                _environment("gold", None),
                _environment("other", None),
                None,
                None,
                None,
            )
            assert check.db_reward == 0.0
            assert info is None
            assert db_logs.messages == []

    class TestFailingCases:
        @pytest.mark.parametrize("error", [None, "tool response mismatch"])
        @pytest.mark.parametrize("agent,user", [("other", "u"), ("a", "other")])
        @pytest.mark.parametrize("gold,grade", [("a", 1.0), ("other", 0.0)])
        def test_different_hashes(
            self,
            db_logs: pytest.LogCaptureFixture,
            error: str | None,
            agent: str,
            user: str,
            gold: str,
            grade: float,
        ) -> None:
            target = _environment(gold, "u")
            replay = _environment(agent, user)
            check, info = evaluator_env.check_db(target, replay, "a", "u", error)
            stored, _ = evaluator_env.check_db(target, replay, None, None, None)
            assert check.db_reward == grade
            assert stored.db_reward == float((agent, user) == (gold, "u"))
            assert info == {"replay_divergence": True, "replay_error": error}
            assert db_logs.messages == [WARNING]
