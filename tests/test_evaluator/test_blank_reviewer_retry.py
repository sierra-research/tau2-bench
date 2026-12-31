from types import SimpleNamespace

import pytest
from agentprobe.testing import probe, script

from tau2.evaluator.hallucination_reviewer import FullDuplexHallucinationReviewer


def review(question):
    task = SimpleNamespace(user_scenario=question)
    result = FullDuplexHallucinationReviewer.review(
        task, [], review_model="gpt-4o-mini"
    )
    return result.summary


@pytest.mark.parametrize(
    "first", ["{bad", "", "  "], ids=["malformed-control", "empty", "spaces"]
)
def test_reviewer_retries_invalid_reply(first, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    with probe() as p:
        model = p.model(
            script.reply(first),
            script.reply(
                '{"reasoning":"checked","hallucinations":[],"summary":"clear"}'
            ),
        )
        with p.intercept(model):
            run = p.run(review, "Look up order 42.")
        run.assert_no_crash()
        assert run.answer == "clear"
        assert len(model.calls) == 2
