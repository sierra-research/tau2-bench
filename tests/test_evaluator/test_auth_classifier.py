import json
from types import SimpleNamespace

import pytest

from tau2.data_model.message import UserMessage
from tau2.evaluator import auth_classifier


@pytest.mark.parametrize(
    "prefix",
    [
        "",
        "Tool output: {redacted}",
        'Lookup: {"matched": false}',
        'Lookup: {"status": "active"}',
        'Lookup: {"status": "failed"}',
        'Lookup: {"result": {"status": "failed", "reasoning": "tool"}}',
    ],
)
@pytest.mark.parametrize("status", ["succeeded", "failed"])
def test_authentication_verdict_with_quoted_tool_payload(monkeypatch, prefix, status):
    reasoning = 'The lookup returned {"matched": false}.'
    reply = json.dumps({"status": status, "reasoning": reasoning})
    if prefix:
        reply = f"{prefix}\n```json\n{reply}\n```"

    def judge(**kwargs):
        assert "Check my account" in kwargs["messages"][-1].content
        return SimpleNamespace(content=reply, cost=0.01)

    monkeypatch.setattr(auth_classifier, "generate", judge)
    result = auth_classifier.AuthenticationClassifier.classify(
        [UserMessage(role="user", content="Check my account")]
    )
    assert result.status == status
    assert result.reasoning == reasoning
    assert result.cost == 0.01


def test_unparseable_authentication_reply():
    assert (
        auth_classifier._parse_classification_response("no verdict")[0] == "not_needed"
    )


def test_authentication_reply_with_invalid_reasoning():
    reply = json.dumps({"status": "succeeded", "reasoning": {"verified": True}})
    status, reasoning = auth_classifier._parse_classification_response(reply)
    assert status == "not_needed"
    assert isinstance(reasoning, str)


def test_authentication_reply_without_reasoning():
    reply = '{"status": "failed"}'
    assert auth_classifier._parse_classification_response(reply) == ("failed", "")
