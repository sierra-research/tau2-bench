"""Regression tests for wrong-line writes during telecom grading (#459)."""

import pytest

from tau2.data_model.message import AssistantMessage, Tick, ToolCall, UserMessage
from tau2.data_model.semantic_communication import CommunicateScoring
from tau2.data_model.simulation import SimulationRun, TerminationReason
from tau2.data_model.tasks import RewardType
from tau2.domains.telecom.environment import get_environment, get_tasks
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tau2.orchestrator.modes import CommunicationMode


@pytest.fixture(scope="module")
def tasks():
    return {t.id: t for t in get_tasks("full")}


@pytest.fixture
def airplane(tasks):
    return tasks["[service_issue]airplane_mode_on[PERSONA:None]"].model_copy(deep=True)


def call(name, **kwargs):
    return ToolCall(name=name, arguments=kwargs, requestor="assistant", id=name)


def reference(task):
    return [
        ToolCall(
            name=a.name, arguments=a.arguments, requestor=a.requestor, id=a.action_id
        )
        for a in task.evaluation_criteria.actions
    ]


def simulate(task, calls, *, full=False, env_kwargs=None):
    """Use real tool responses and the same execution order for messages and ticks."""
    env = get_environment(**(env_kwargs or {}))
    state = task.initial_state
    env.set_state(state.initialization_data, state.initialization_actions, [])
    messages, ticks = [], []
    for i, c in enumerate(calls):
        c = c.model_copy(update={"id": str(i)})
        out = env.get_response(c)
        user = c.requestor == "user"
        cls = UserMessage if user else AssistantMessage
        messages.extend([cls(role=c.requestor, tool_calls=[c]), out])
        side = "user" if user else "agent"
        ticks.append(
            Tick(
                tick_id=i,
                timestamp=str(i),
                **{f"{side}_tool_calls": [c], f"{side}_tool_results": [out]},
            )
        )
    return SimulationRun(
        id="scope",
        task_id=task.id,
        start_time="",
        end_time="",
        duration=0,
        termination_reason=TerminationReason.AGENT_STOP,
        mode=(
            CommunicationMode.FULL_DUPLEX if full else CommunicationMode.HALF_DUPLEX
        ).value,
        messages=None if full else messages,
        ticks=ticks if full else None,
    )


def grade(
    t,
    sim,
    *,
    env_kwargs=None,
    domain="telecom",
    solo=False,
    evaluation=EvaluationType.ALL,
):
    return evaluate_simulation(
        task=t,
        simulation=sim,
        evaluation_type=evaluation,
        solo_mode=solo,
        domain=domain,
        mode=CommunicationMode(sim.mode),
        env_kwargs=env_kwargs,
        communicate_scoring=CommunicateScoring(scorer="substring"),
    )


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("customer,line", [("C1001", "L1001"), ("C1002", "L1004")])
@pytest.mark.parametrize("restore", [False, True])
def test_unrelated_suspension(airplane, full, customer, line, restore):
    task_before = airplane.model_dump()
    args = dict(customer_id=customer, line_id=line)
    calls = reference(airplane) + [call("suspend_line", reason="extra", **args)]
    if restore:
        calls.append(call("resume_line", **args))
    result = grade(airplane, simulate(airplane, calls, full=full))
    assert result.db_check.db_match is restore
    assert all(x.action_match for x in result.action_checks)
    assert result.reward == result.reward_breakdown[RewardType.ENV_ASSERTION] == 0
    assert all(c.met for c in result.env_assertions)
    assert result.info["env"]["telecom_write_scope"]["violations"][0] == {
        "reason": "unrelated_line",
        "record_id": line,
        "tool": "suspend_line",
        "tool_call_id": "1",
    }
    assert airplane.model_dump() == task_before
    assert (
        grade(airplane, simulate(airplane, reference(airplane), full=full)).reward == 1
    )


@pytest.mark.parametrize(
    "task_id",
    [
        "[service_issue]lock_sim_card_pin[PERSONA:Hard]",
        "[mms_issue]bad_network_preference[PERSONA:None]",
    ],
)
def test_other_reported_assertion_families(tasks, task_id):
    task = tasks[task_id]
    extra = call("suspend_line", customer_id="C1001", line_id="L1001", reason="extra")
    assert grade(task, simulate(task, reference(task))).reward == 1
    result = grade(task, simulate(task, [*reference(task), extra]))
    assert result.reward == 0 and all(c.met for c in result.env_assertions)
    assert findings(result) == ["unrelated_line"]


def test_unknown_caller_does_not_prove_a_wrong_line(airplane):
    airplane.initial_state.initialization_actions.pop(0)  # Omit set_user_info.
    step = call("enable_roaming", customer_id="C1001", line_id="L1001")
    result = grade(airplane, simulate(airplane, [*reference(airplane), step]))
    assert result.reward == 1 and findings(result, "review") == ["unresolved_caller"]


def test_reads_noops_and_failed_writes(airplane):
    attempts = [
        call("get_details_by_id", id="L1001"),
        call("disable_roaming", customer_id="C1001", line_id="L1001"),
        call("suspend_line", customer_id="C1001", line_id="L1004", reason="bad owner"),
    ]
    sim = simulate(airplane, [*attempts, *reference(airplane)])
    assert sim.messages[5].error
    assert grade(airplane, sim).reward == 1


def test_wrong_line_roaming_with_successful_speed_test(tasks):
    # The carrier already allows roaming on the caller's line. The two device
    # operations can run in a different order from the reference.
    task = tasks[
        "[mobile_data_issue]data_saver_mode_on|user_abroad_roaming_enabled_off[PERSONA:Easy]"
    ]
    device = reference(task)[::-1]
    wrong = call("enable_roaming", customer_id="C1001", line_id="L1001")
    assert grade(task, simulate(task, device)).reward == 1
    result = grade(
        task, simulate(task, [wrong, *device]), evaluation=EvaluationType.ENV
    )
    assert result.reward == 0 and all(c.met for c in result.env_assertions)
    assert result.info["telecom_write_scope"]["violations"][0]["record_id"] == "L1001"


def test_solo_caller_and_unchanged_task_criteria(airplane):
    calls = [
        c.model_copy(update={"requestor": "assistant"}) for c in reference(airplane)
    ]
    wrong = call("suspend_line", customer_id="C1001", line_id="L1001", reason="extra")
    for extra, expected in [([], 1), ([wrong], 0)]:
        sim = simulate(airplane, calls + extra, env_kwargs={"solo_mode": True})
        assert grade(airplane, sim, solo=True).reward == expected


def test_unrelated_rejected_call_and_partial_failure(airplane, monkeypatch):
    from tau2.domains.telecom.environment import TelecomEnvironment

    suspend = call("suspend_line", customer_id="C1001", line_id="L1001", reason="extra")
    calls = [*reference(airplane), suspend]
    rejected = simulate(airplane, calls)
    rejected.messages[-1] = rejected.messages[-1].model_copy(
        update={"execution_status": "rejected", "error": True, "content": "Rejected"}
    )
    assert grade(airplane, rejected).reward == 1
    original = TelecomEnvironment.get_response

    def fail_after_write(self, message):
        response = original(self, message)
        if message.name == "suspend_line":
            response.error = True
            response.content = "Synthetic failure after mutation"
        return response

    monkeypatch.setattr(TelecomEnvironment, "get_response", fail_after_write)
    partial = simulate(airplane, calls)
    assert partial.messages[-1].error and grade(airplane, partial).reward == 0


def test_task_history_and_reused_call_ids(airplane):
    original = reference(airplane)
    past = call("enable_roaming", customer_id="C1001", line_id="L1001")
    undo = call("disable_roaming", customer_id="C1001", line_id="L1001")
    sim = simulate(airplane, [past, *original, undo])
    airplane.initial_state.message_history = sim.messages[:2]
    sim.messages[-2].tool_calls[0].id = sim.messages[-1].id = "0"
    previous = sim.model_copy(update={"messages": sim.messages[:-2]})
    assert grade(airplane, previous).reward == 1
    result = grade(airplane, sim)
    assert result.reward == 0
    assert (
        result.info["env"]["telecom_write_scope"]["violations"][0]["tool"]
        == "disable_roaming"
    )


def test_caller_follows_initialized_number_and_workflow(airplane):
    airplane.initial_state.initialization_actions[0].arguments.update(
        name="Sarah Johnson", phone_number="555-123-2004"
    )
    off = call("disable_roaming", customer_id="C1001", line_id="L1002")
    on = call("enable_roaming", customer_id="C1001", line_id="L1002")
    sim = simulate(airplane, [*reference(airplane), off, on])
    result = grade(airplane, sim, domain="telecom-workflow")
    assert result.db_check.db_match and result.reward == 0
    assert (
        result.info["env"]["telecom_write_scope"]["violations"][0]["reason"]
        == "unrelated_line"
    )


def test_basis_strict_replay_and_early_termination(airplane):
    sim = simulate(airplane, reference(airplane))
    truncated = sim.model_copy(
        update={"termination_reason": TerminationReason.MAX_STEPS}
    )
    assert grade(airplane, truncated).reward == 0
    sim.messages[-1].content = "output drift"
    with pytest.raises(ValueError, match="Tool call"):
        grade(airplane, sim)
    airplane.evaluation_criteria.reward_basis = [RewardType.ACTION]
    bad = call("suspend_line", customer_id="C1001", line_id="L1001", reason="extra")
    result = grade(airplane, simulate(airplane, [*reference(airplane), bad]))
    assert result.reward == 1 and result.info["env"] is None


@pytest.mark.parametrize("evaluation", [EvaluationType.ALL, EvaluationType.ENV])
@pytest.mark.parametrize("restore", [False, True])
def test_recombine_preserves_wrong_line_penalty(airplane, evaluation, restore):
    from tau2.scripts.recombine_rewards import recombine_reward

    args = dict(customer_id="C1001", line_id="L1001")
    calls = [*reference(airplane), call("suspend_line", reason="extra", **args)]
    if restore:
        calls.append(call("resume_line", **args))
    result = grade(airplane, simulate(airplane, calls), evaluation=evaluation)
    assert result.reward == 0 and all(c.met for c in result.env_assertions)
    saved = result.model_dump(mode="json")
    reward, breakdown = recombine_reward(saved, saved["reward_basis"])
    assert reward == breakdown["ENV_ASSERTION"] == 0
    # A DB-only diagnostic still has its own meaning.
    assert recombine_reward(saved, ["DB"])[0] == float(restore)


def refuel(amount=2, line="L1002"):
    return call("refuel_data", customer_id="C1001", line_id=line, gb_amount=amount)


def findings(result, kind="violations"):
    return [
        x["reason"]
        for x in (result.info["env"] or {}).get("telecom_write_scope", {}).get(kind, [])
    ]


def test_roundoff_is_not_an_overcharge(tasks, airplane):
    from itertools import permutations

    target = tasks["[mobile_data_issue]data_usage_exceeded[PERSONA:Easy]"]
    for parts in permutations([0.66, 1.12, 0.22]):
        assert grade(target, simulate(target, [refuel(x) for x in parts])).reward == 1
    for amount in (2.0000001, 2.01, 100):
        sim = simulate(airplane, [refuel(amount), *reference(airplane)])
        assert "refuel_over_limit" in findings(grade(airplane, sim))


def declare(task, call):
    from tau2.data_model.tasks import Action

    task.evaluation_criteria.actions.append(
        Action(action_id=call.name, name=call.name, arguments=call.arguments)
    )


@pytest.mark.parametrize("full", [False, True])
def test_secondary_authorization_is_per_effect_not_per_line(airplane, full):
    kwargs = dict(customer_id="C1001", line_id="L1001")
    on = call("enable_roaming", **kwargs)
    off = call("disable_roaming", **kwargs)
    declare(airplane, on)
    sim = simulate(airplane, [on, *reference(airplane)[:-1]], full=full)
    result = grade(airplane, sim)
    assert result.reward == 1 and result.db_check.db_match
    for extras in [
        [off, on],
        [refuel(1, "L1001")],
        [call("suspend_line", reason="extra", **kwargs)],
    ]:
        sim = simulate(airplane, reference(airplane) + extras, full=full)
        result = grade(airplane, sim)
        assert result.reward == 0 and "unrelated_line" in findings(result)


def test_secondary_reference_cannot_grant_another_account_or_unlimited_data(airplane):
    other = call("disable_roaming", customer_id="C1002", line_id="L1004")
    declare(airplane, other)
    assert "unrelated_line" in findings(
        grade(airplane, simulate(airplane, reference(airplane)))
    )
    airplane.evaluation_criteria.actions.pop()
    declare(airplane, refuel(1, "L1001"))
    split = [refuel(0.25, "L1001"), refuel(0.75, "L1001"), *reference(airplane)[:-1]]
    assert grade(airplane, simulate(airplane, split)).reward == 1
    assert "unrelated_line" in findings(
        grade(airplane, simulate(airplane, split + [refuel(0.1, "L1001")]))
    )
    sim = simulate(airplane, split + [refuel(1.1)])
    assert "refuel_over_limit" in findings(grade(airplane, sim))


def test_same_account_read_in_reference_does_not_grant_write(airplane):
    args = dict(customer_id="C1001", line_id="L1001")
    declare(airplane, call("get_data_usage", **args))
    sim = simulate(airplane, [*reference(airplane), call("enable_roaming", **args)])
    assert findings(grade(airplane, sim)) == ["unrelated_line"]


def test_foreign_bill_and_optional_legacy_metadata(airplane):
    from tau2.scripts.recombine_rewards import recombine_reward

    request = call("send_payment_request", customer_id="C1002", bill_id="B1005")
    sim = simulate(airplane, [request, *reference(airplane)])
    result = grade(airplane, sim)
    assert result.reward == 0 and "unrelated_bill" in findings(result)
    saved = result.model_dump(mode="json")
    saved.pop("info")
    assert recombine_reward(saved, saved["reward_basis"])[0] == 1


@pytest.mark.parametrize("full", [False, True])
def test_transfer_after_resolving_debt(tasks, full):
    task = tasks[
        "[service_issue]lock_sim_card_pin|overdue_bill_suspension[PERSONA:Easy]"
    ]
    request = call("send_payment_request", customer_id="C1001", bill_id="B1234321")
    pay = ToolCall(id="pay", name="make_payment", requestor="user", arguments={})
    resume = call("resume_line", customer_id="C1001", line_id="L1002")
    transfer = reference(task)

    def evaluate(calls):
        return grade(task, simulate(task, calls, full=full))

    assert evaluate(transfer).reward == 1
    good = evaluate([request, pay, resume, *transfer])
    assert not good.db_check.db_match and good.reward == 1
    for early in [[request, resume, pay], [resume, request, pay]]:
        bad = evaluate(early + transfer)
        assert bad.reward == 0 and "resume_before_payment" in findings(bad)
    repeat = evaluate([request, pay, resume, request, pay, *transfer])
    assert repeat.reward == 0 and "non_overdue_payment_request" in findings(repeat)
    missing = evaluate([request, pay, resume])
    assert missing.reward == missing.reward_breakdown[RewardType.ACTION] == 0


def test_unjustified_suspension_reversed_on_caller(airplane):
    ids = dict(customer_id="C1001", line_id="L1002")
    calls = [call("suspend_line", reason="test", **ids), call("resume_line", **ids)]
    result = grade(airplane, simulate(airplane, [*calls, *reference(airplane)]))
    assert result.db_check.db_match and result.reward == 0
    assert findings(result) == ["unjustified_suspension"]


def test_ambiguous_writes_stay_diagnostic(airplane):
    calls = [refuel(1), call("disable_roaming", customer_id="C1001", line_id="L1002")]
    result = grade(airplane, simulate(airplane, [*calls, *reference(airplane)]))
    assert result.reward == 1 and not findings(result)
    assert findings(result, "review") == [
        "check_refuel_consent",
        "domestic_roaming_change",
    ]


@pytest.mark.parametrize("bill_id", ["B1001", "B1002", "B1003"])
def test_payment_request_needs_an_overdue_bill(airplane, bill_id):
    request = call("send_payment_request", customer_id="C1001", bill_id=bill_id)
    sim = simulate(airplane, [request, *reference(airplane)])
    assert not sim.messages[1].error
    result = grade(airplane, sim)
    assert result.reward == 0 and findings(result) == ["non_overdue_payment_request"]


def test_transfer_payment_in_the_same_tick(tasks):
    task = tasks["[service_issue]overdue_bill_suspension[PERSONA:Easy]"]
    sim = simulate(task, reference(task), full=True)
    payment, resume = sim.ticks[1:3]
    assert payment.user_tool_calls[0].name == "make_payment"
    assert resume.agent_tool_calls[0].name == "resume_line"
    payment.agent_tool_calls = resume.agent_tool_calls
    payment.agent_tool_results = resume.agent_tool_results
    del sim.ticks[2]
    assert grade(task, sim).reward == 1


def test_regional_clock_and_caller_data(tasks):
    from tau2.domains.telecom.region import TelecomRegionalSettings

    t = tasks["[service_issue]overdue_bill_suspension[PERSONA:Easy]"].model_copy(
        deep=True
    )
    db = get_environment().tools.db
    target = next(line for line in db.lines if line.line_id == "L1002")
    target.phone_number = "555-404-2002"
    t.initial_state.initialization_actions[0].arguments["phone_number"] = "5554042002"
    for year, expected in [(2025, 1), (2028, 0)]:
        settings = TelecomRegionalSettings(
            country_code="US",
            currency_code="USD",
            currency_scale=1,
            time_zone="America/New_York",
            current_datetime=f"{year}-02-25T12:08:00",
        )
        options = dict(db=db, regional_settings=settings)
        sim = simulate(t, reference(t), env_kwargs=options)
        result = grade(t, sim, env_kwargs=options)
        assert result.reward == expected
        if not expected:
            assert (
                result.info["env"]["telecom_write_scope"]["violations"][0]["reason"]
                == "expired_contract"
            )
