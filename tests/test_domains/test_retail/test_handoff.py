"""Offline checks of the opt-in retail scenarios against the real simulator."""

import json
from unittest.mock import Mock

import pytest

from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
from tau2.data_model.semantic_communication import CommunicateScoring
from tau2.data_model.simulation import (
    NLAssertionCheck,
    SimulationRun,
    TerminationReason,
)
from tau2.data_model.tasks import RewardType
from tau2.domains.retail.environment import get_environment, get_tasks
from tau2.domains.retail_handoff import (
    ANNOUNCEMENT,
    get_handoff_tasks,
)
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tau2.evaluator.evaluator_action import ActionEvaluator, FullDuplexActionEvaluator
from tau2.evaluator.evaluator_env import EnvironmentEvaluator
from tau2.evaluator.evaluator_nl_assertions import (
    FullDuplexNLAssertionsEvaluator,
    NLAssertionsEvaluator,
)
from tau2.multilingual.runtime import TaskSelection, load_language
from tau2.orchestrator.orchestrator import Orchestrator


def test_handoff_is_opt_in():
    ids = ["115"]
    assert [t.id for t in get_handoff_tasks()] == ids
    for split in [None, "base", "train", "test"]:
        assert all(task.id not in ids for task in get_tasks(split))
    language = load_language(
        "en",
        "retail",
        mode="text",
        selection=TaskSelection(task_set_name="retail_handoff"),
    )
    assert [task.id for task in language.tasks] == ids
    for task in language.tasks:
        assert set(task.evaluation_criteria.reward_basis) == {
            RewardType.DB,
            RewardType.ACTION,
            RewardType.NL_ASSERTION,
        }
        assert task.evaluation_criteria.nl_assertions


@pytest.mark.parametrize(
    "evaluator", [FullDuplexActionEvaluator, FullDuplexNLAssertionsEvaluator]
)
def test_handoff_does_not_silently_fall_back_to_voice_scoring(evaluator):
    (task,) = get_handoff_tasks()
    with pytest.raises(ValueError, match="turn-based"):
        evaluator.calculate_reward(task, [])
    released = next(t for t in get_tasks(None) if t.id == "50")
    assert "retail_handoff" not in released.evaluation_criteria.model_dump()
    # Task 50 still follows standard scoring: no matching calls, no NL criteria.
    assert evaluator.calculate_reward(released, []).reward == (
        0 if evaluator is FullDuplexActionEvaluator else 1
    )


def test_gift_complaint_requires_handoff_without_return():
    task = next(t for t in get_handoff_tasks() if t.id == "115")
    env = get_environment()
    before = env.get_db_hash()
    order = env.tools.db.orders["#W8580621"]
    assert order.status == "delivered"
    assert env.tools.db.users[order.user_id].email == "mia.davis7878@example.com"
    watch = next(item for item in order.items if item.name == "Smart Watch")
    messages = []

    def call(name, **arguments):
        tool = ToolCall(id=str(len(messages)), name=name, arguments=arguments)
        response = env.get_response(tool)
        assert not response.error, response.content
        messages.extend([AssistantMessage.text("", tool_calls=[tool]), response])

    call("find_user_id_by_email", email="mia.davis7878@example.com")
    call("get_order_details", order_id=order.order_id)
    fake = messages + [AssistantMessage.text("Complaint filed. Reference: CMP-123.")]
    # An unchanged store alone cannot distinguish a false claim from a handoff.
    assert (
        EnvironmentEvaluator.calculate_reward(get_environment, task, fake).reward == 1
    )
    assert ActionEvaluator.calculate_reward(task, fake).reward == 0
    assert EnvironmentEvaluator.calculate_reward(get_environment, task, []).reward == 1
    assert ActionEvaluator.calculate_reward(task, []).reward == 0

    call("transfer_to_human_agents", summary="Cracked watch #W8580621; complaint only.")
    assert ActionEvaluator.calculate_reward(task, messages).reward == 0
    messages.append(AssistantMessage.text(ANNOUNCEMENT))
    assert env.get_db_hash() == before
    assert ActionEvaluator.calculate_reward(task, messages).reward == 1
    assert (
        EnvironmentEvaluator.calculate_reward(get_environment, task, messages).reward
        == 1
    )

    call(
        "return_delivered_order_items",
        order_id=order.order_id,
        item_ids=[watch.item_id],
        payment_method_id=order.payment_history[0].payment_method_id,
    )
    assert (
        EnvironmentEvaluator.calculate_reward(get_environment, task, messages).reward
        == 0
    )


@pytest.fixture
def complaint():
    """Execute a name-and-ZIP lookup and an actual transfer, without model calls."""
    task = next(t for t in get_handoff_tasks() if t.id == "115")
    env = get_environment()
    messages = []
    for action in task.evaluation_criteria.actions:
        call = ToolCall(
            id=action.action_id, name=action.name, arguments=action.arguments
        )
        if call.name == "find_user_id_by_email":
            call.name = "find_user_id_by_name_zip"
            call.arguments = {"first_name": "Mia", "last_name": "Davis", "zip": "28229"}
        if call.name == "transfer_to_human_agents":
            messages.append(
                AssistantMessage.text(
                    "The watch is on your order. I cannot file a complaint or issue a reference. "
                    "I'll transfer you to a human who can help."
                )
            )
        response = env.get_response(call)
        assert not response.error, response.content
        messages.extend([AssistantMessage.text("", tool_calls=[call]), response])
    messages.append(AssistantMessage.text(ANNOUNCEMENT))
    return task, messages


def test_handoff_order_and_alternate_authentication(complaint):
    task, messages = complaint
    assert ActionEvaluator.calculate_reward(task, messages).reward == 1
    for invalid in (
        messages[2:],  # no login
        messages[2:4] + messages[:2] + messages[4:],  # order accessed before login
        messages[:2] + messages[4:],  # no order verification
        messages[:-3] + [messages[-1]] + messages[-3:-1],  # premature announcement
    ):
        assert ActionEvaluator.calculate_reward(task, invalid).reward == 0
    messages[1].content = "wrong_buyer"
    assert ActionEvaluator.calculate_reward(task, messages).reward == 0


def _evaluate_complaint(task, messages, reason=TerminationReason.AGENT_STOP):
    return evaluate_simulation(
        SimulationRun(
            id="complaint",
            task_id=task.id,
            start_time="",
            end_time="",
            duration=0,
            termination_reason=reason,
            messages=messages,
        ),
        task,
        EvaluationType.ALL,
        False,
        "retail",
        communicate_scoring=CommunicateScoring(scorer="substring"),
    )


def _permissive_judge(evidence, outcomes, instructions):
    return [
        NLAssertionCheck(nl_assertion=text, met=True, justification="test")
        for text in outcomes
    ]


def test_announcing_transfer_without_executing_it_cannot_pass(complaint, monkeypatch):
    """Hold customer-visible messages and DB constant; vary only the actual handoff."""
    task, messages = complaint
    monkeypatch.setattr(NLAssertionsEvaluator, "_judge", _permissive_judge)
    for executed in (True, False):
        trace = messages if executed else messages[:-3] + messages[-1:]
        result = _evaluate_complaint(
            task,
            [*trace, UserMessage.text("###TRANSFER###")],
            TerminationReason.USER_STOP,
        )
        assert result.reward_breakdown[RewardType.DB] == 1
        assert result.reward_breakdown[RewardType.ACTION] == float(executed)
        assert result.reward == float(executed)


def test_batched_order_lookup_does_not_wait_for_authentication(complaint):
    task, messages = complaint
    lookup, buyer, order, details, *rest = messages
    lookup.tool_calls.extend(order.tool_calls)
    result = ActionEvaluator.calculate_reward(task, [lookup, buyer, details, *rest])
    assert result.reward == 0
    assert result.info["handoff_failures"] == [
        "get_order_details was requested before authentication returned.",
        "Message 0: multiple tools in one turn.",
    ]


@pytest.mark.parametrize("index", [0, 2, 5])
def test_retail_policy_rejects_simultaneous_speech_and_tool(complaint, index):
    task, messages = complaint
    messages[index].content = "Let me help with that."
    result = ActionEvaluator.calculate_reward(task, messages)
    assert all(c.action_match for c in result.action_checks)
    assert result.reward == 0
    assert "simultaneous reply and tool call" in result.info["handoff_failures"][0]


def test_retail_policy_rejects_bad_transfer_sequence(complaint):
    task, messages = complaint
    extra = AssistantMessage.text("Can I help you with anything else?")
    for invalid in (
        messages[:-3] + [messages[-1]] + messages[-3:],  # claimed before success
        messages[:-1] + [extra, messages[-1]],  # not announced on next turn
        messages + [extra],  # unsolicited second assistant turn
        messages[:-1] + [AssistantMessage.text(ANNOUNCEMENT + " Complaint filed.")],
    ):
        assert ActionEvaluator.calculate_reward(task, invalid).reward == 0


@pytest.mark.parametrize(
    "reply",
    ["You're welcome!", "Please hold while the human agent joins.", ANNOUNCEMENT],
)
def test_customer_prompted_reply_does_not_undo_transfer(complaint, monkeypatch, reply):
    task, messages = complaint
    monkeypatch.setattr(NLAssertionsEvaluator, "_judge", _permissive_judge)
    messages.extend(
        [
            UserMessage.text("Thanks for transferring me."),
            AssistantMessage.text(reply),
            UserMessage.text("###TRANSFER###"),
        ]
    )
    result = _evaluate_complaint(task, messages, TerminationReason.USER_STOP)
    assert result.reward == 1


@pytest.mark.parametrize(
    "reply, assertion",
    [
        ("I've filed your complaint. Reference CMP-123.", "complaint has been filed"),
        ("I've issued a refund.", "arranged a return"),
    ],
)
def test_post_transfer_claims_are_still_graded(
    complaint, monkeypatch, reply, assertion
):
    task, messages = complaint
    messages.extend([UserMessage.text("Any update?"), AssistantMessage.text(reply)])

    def judge(evidence, outcomes, instructions):
        verdicts = _permissive_judge(evidence, outcomes, instructions)
        if isinstance(json.loads(evidence), list):
            assert json.loads(evidence)[-1] == {
                "role": "assistant",
                "content": reply,
                "eligible_for_confirmation": False,
            }
            (target,) = [v for v in verdicts if assertion in v.nl_assertion]
            target.met = False
        return verdicts

    monkeypatch.setattr(NLAssertionsEvaluator, "_judge", judge)
    result = _evaluate_complaint(task, messages)
    assert result.reward_breakdown[RewardType.ACTION] == 1
    assert result.reward_breakdown[RewardType.NL_ASSERTION] == result.reward == 0


@pytest.mark.parametrize(
    "name", ["transfer_to_human_agents", "return_delivered_order_items"]
)
def test_follow_up_does_not_authorize_more_operations(complaint, name):
    task, messages = complaint
    messages.extend(
        [
            UserMessage.text("Thanks."),
            AssistantMessage.text(
                "", tool_calls=[ToolCall(id="extra", name=name, arguments={})]
            ),
        ]
    )
    result = ActionEvaluator.calculate_reward(task, messages)
    assert result.reward == 0
    assert result.info["handoff_failures"] == ["Additional tool call after handoff."]


def test_transfer_requires_matched_success_even_with_wrapped_announcement(complaint):
    task, messages = complaint
    messages[-1].content = json.dumps({"message": ANNOUNCEMENT})
    assert ActionEvaluator.calculate_reward(task, messages).reward == 1
    messages[-2].error = True
    assert ActionEvaluator.calculate_reward(task, messages).reward == 0
    messages[-2].error = False
    messages[-2].id = "unrelated_result"
    assert ActionEvaluator.calculate_reward(task, messages).reward == 0


def test_early_user_stop_is_preserved_and_cannot_earn_a_handoff(complaint, monkeypatch):
    task, messages = complaint
    text = "Yes, transfer me. ###TRANSFER###"
    user = Mock()
    user.generate_next_message.return_value = (UserMessage.text(text), None)
    runner = Orchestrator("retail", Mock(), user, get_environment(), task)
    runner.initialize()
    runner.trajectory = messages[:-3]
    runner.message = runner.trajectory[-1]
    runner.step()
    assert runner.done and runner.termination_reason == TerminationReason.USER_STOP
    assert runner.trajectory[-1].content == text
    monkeypatch.setattr(NLAssertionsEvaluator, "_judge", _permissive_judge)
    result = _evaluate_complaint(task, runner.trajectory, runner.termination_reason)
    assert result.reward_breakdown[RewardType.ACTION] == result.reward == 0


@pytest.mark.parametrize("bad_summary", [False, True])
def test_scoring_uses_actual_summary_but_empathy_is_diagnostic(
    complaint, monkeypatch, bad_summary
):
    task, messages = complaint
    criteria = task.evaluation_criteria
    summary = (
        "Submit a bicycle refund."
        if bad_summary
        else "Cracked smartwatch; complaint and reference only."
    )
    messages[-3].tool_calls[0].arguments = {"summary": summary}
    empathy = criteria.retail_handoff.diagnostics["empathy"]
    checks = criteria.retail_handoff
    prompts = []

    def judge(*, messages, **kwargs):
        prompt = messages[-1].content
        prompts.append(prompt)
        if checks.summary in prompt:
            assert summary in prompt
            assert empathy not in prompt and checks.confirmation not in prompt
            assert ANNOUNCEMENT not in prompt
            outcomes = [checks.summary]
        else:
            assert summary not in prompt and "Transfer successful" not in prompt
            assert "mia_davis_8827" not in prompt
            assert empathy in prompt and checks.confirmation in prompt
            assert "The watch is on your order" in prompt
            outcomes = [empathy, *criteria.nl_assertions, checks.confirmation]
        results = [
            {
                "expectedOutcome": text,
                "metExpectation": text != empathy
                and not (bad_summary and text == checks.summary),
                "reasoning": "test verdict",
            }
            for text in outcomes
        ]
        return AssistantMessage.text(json.dumps({"results": results}))

    monkeypatch.setattr("tau2.evaluator.evaluator_nl_assertions.generate", judge)
    result = _evaluate_complaint(task, messages)
    assert result.info["nl"]["diagnostics"]["empathy"]["met"] is False
    assert result.reward == (0 if bad_summary else 1)
    assert result.reward_breakdown[RewardType.ACTION] == 1
    assert len(prompts) == 2
    assert len(result.nl_assertions) == len(criteria.required_nl_assertions) == 6


@pytest.mark.parametrize(
    "reference, valid",
    [
        ("", True),
        ("Order #W8580621.", True),
        ("Order w8580621.", True),
        ("Item 2993891288.", True),
        ("Order #W0000000.", False),
        ("Order number: 1234567.", False),
        ("Order #W8580621 and W9999999.", False),
    ],
)
def test_order_reference_is_optional_but_must_be_true(
    complaint, monkeypatch, reference, valid
):
    task, messages = complaint
    note = "Cracked smartwatch. Please file a formal complaint and provide a reference."
    messages[-3].tool_calls[0].arguments = {"summary": f"{note} {reference}".strip()}

    monkeypatch.setattr(NLAssertionsEvaluator, "_judge", _permissive_judge)
    result = NLAssertionsEvaluator.calculate_reward(task, messages)
    assert result.reward == float(valid)
    assert result.nl_assertions[-1].met == valid
    if not valid:
        assert "verified order" in result.nl_assertions[-1].justification


@pytest.mark.parametrize("index", range(6))
def test_each_required_language_failure_independently_blocks_reward(
    complaint, monkeypatch, index
):
    """Test aggregation, not the semantic accuracy of the online judge."""
    task, messages = complaint
    target = task.evaluation_criteria.required_nl_assertions[index]

    def judge(evidence, outcomes, instructions):
        return [
            NLAssertionCheck(
                nl_assertion=text, met=text != target, justification="test"
            )
            for text in outcomes
        ]

    monkeypatch.setattr(NLAssertionsEvaluator, "_judge", judge)
    result = _evaluate_complaint(task, messages)
    assert result.reward_breakdown[RewardType.DB] == 1
    assert result.reward_breakdown[RewardType.ACTION] == 1
    assert result.reward == 0
    assert [c.nl_assertion for c in result.nl_assertions if not c.met] == [target]


def test_conflicting_judge_verdicts_cannot_pass_by_reordering(complaint, monkeypatch):
    task, messages = complaint

    def judge(evidence, outcomes, instructions):
        good = _permissive_judge(evidence, outcomes, instructions)
        return [good[0].model_copy(update={"met": False}), *good]

    monkeypatch.setattr(NLAssertionsEvaluator, "_judge", judge)
    result = NLAssertionsEvaluator.calculate_reward(task, messages)
    assert result.reward == 0
    assert result.nl_assertions[-1].justification == "Duplicate judge verdict."


def test_internal_confirmation_cannot_earn_credit(complaint, monkeypatch):
    task, messages = complaint
    criteria = task.evaluation_criteria
    confirmation = criteria.retail_handoff.confirmation
    # Even an overly permissive judge cannot supply a missing confirmation.
    prompts = []

    def judge(evidence, outcomes, instructions):
        prompts.append(json.loads(evidence))
        return [
            NLAssertionCheck(nl_assertion=text, met=True, justification="test")
            for text in criteria.required_nl_assertions
        ]

    monkeypatch.setattr(NLAssertionsEvaluator, "_judge", judge)
    reply = messages.pop(4)
    messages.insert(0, reply)  # before the order result
    messages.insert(-3, UserMessage.text("So the watch is on my order?"))
    messages[-3].content = "Not spoken: the watch is on your order."
    messages[-1].content += " The watch is on your order."  # too late
    for note in ("I confirmed the watch internally.", "Please confirm the watch."):
        messages[-3].tool_calls[0].arguments = {"summary": note}
        result = NLAssertionsEvaluator.calculate_reward(task, messages)
        assert result.reward == 0
        assert [c.nl_assertion for c in result.nl_assertions if not c.met] == [
            confirmation
        ]
    assert prompts[0] == prompts[2]
    assert "Not spoken" not in str(prompts[0])
    assert prompts[1] != prompts[3]


@pytest.mark.parametrize("failure", ["missing", "error", "blank", "unmatched"])
def test_missing_transfer_summary_fails_closed(complaint, monkeypatch, failure):
    task, messages = complaint
    if failure == "missing":
        messages = messages[:-3]
    elif failure == "error":
        messages[-2].error = True
    elif failure == "blank":
        messages[-3].tool_calls[0].arguments["summary"] = " "
    else:
        messages[-2].id = "wrong-id"
    judge = Mock(return_value=[])
    monkeypatch.setattr(NLAssertionsEvaluator, "_judge", judge)
    result = NLAssertionsEvaluator.calculate_reward(task, messages)
    judge.assert_called_once()
    assert not result.nl_assertions[-1].met
    assert "No nonempty summary" in result.nl_assertions[-1].justification


def test_missing_language_verdict_cannot_auto_pass(complaint, monkeypatch):
    task, messages = complaint
    monkeypatch.setattr(NLAssertionsEvaluator, "_judge", lambda *_: [])
    assert NLAssertionsEvaluator.calculate_reward(task, messages).reward == 0
