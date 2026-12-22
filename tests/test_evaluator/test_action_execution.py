import pytest
from tau2.data_model.message import (
    AssistantMessage,
    Tick,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.data_model.semantic_communication import CommunicateScoring
from tau2.data_model.simulation import SimulationRun, TerminationReason
from tau2.domains.banking_knowledge.environment import get_tasks
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tau2.evaluator.evaluator_action import ActionEvaluator, FullDuplexActionEvaluator
from tau2.orchestrator.modes import CommunicationMode


@pytest.fixture(scope="module")
def escalation_task():
    return next(task for task in get_tasks() if task.id == "task_004")


@pytest.mark.parametrize("mode", list(CommunicationMode))
@pytest.mark.parametrize(
    ("requestor", "result_status", "error", "reward", "solo_mode", "gold_requestor"),
    [
        ("assistant", "executed", False, 1.0, False, "assistant"),
        ("assistant", "executed", True, 1.0, False, "assistant"),
        ("assistant", "rejected", True, 0.0, False, "assistant"),
        ("user", "executed", False, 0.0, False, "assistant"),
        ("assistant", None, False, 1.0, False, "assistant"),
        ("assistant", "executed", False, 1.0, True, "user"),
        ("assistant", "executed", False, 0.0, False, "user"),
    ],
)
def test_action_reward_matches_the_requestor_and_skips_rejected_calls(
    escalation_task,
    mode,
    requestor,
    result_status,
    error,
    reward,
    solo_mode,
    gold_requestor,
):
    task = escalation_task.model_copy(deep=True)
    action = task.evaluation_criteria.actions[0]
    action.requestor = gold_requestor
    call = ToolCall(
        id="escalation",
        name=action.name,
        arguments=action.arguments,
        requestor=requestor,
    )
    results = (
        []
        if result_status is None
        else [
            ToolMessage(
                id=call.id,
                role="tool",
                content="Trajectory tool result",
                requestor=requestor,
                execution_status=result_status,
                error=error,
            )
        ]
    )
    simulation_args = {}
    if mode == CommunicationMode.HALF_DUPLEX:
        message = (
            AssistantMessage(role="assistant", tool_calls=[call])
            if requestor == "assistant"
            else UserMessage(role="user", tool_calls=[call])
        )
        simulation_args["messages"] = [message, *results]
    else:
        tick_args = (
            {"agent_tool_calls": [call], "agent_tool_results": results}
            if requestor == "assistant"
            else {"user_tool_calls": [call], "user_tool_results": results}
        )
        simulation_args["ticks"] = [Tick(tick_id=0, timestamp="0", **tick_args)]
    simulation = SimulationRun(
        id="replay",
        task_id=task.id,
        start_time="0",
        end_time="1",
        duration=1,
        termination_reason=TerminationReason.USER_STOP,
        **simulation_args,
    )
    result = evaluate_simulation(
        simulation,
        task,
        EvaluationType.ACTION,
        solo_mode=solo_mode,
        domain="banking_knowledge",
        mode=mode,
        env_kwargs={"retrieval_variant": "golden_retrieval", "task": task},
        communicate_scoring=CommunicateScoring(),
    )
    assert result.reward == reward


@pytest.mark.parametrize("mode", list(CommunicationMode))
@pytest.mark.parametrize("rejected_first", [True, False])
def test_reused_call_id_does_not_drop_an_executed_call(mode, rejected_first):
    trajectory = []
    for index, rejected in enumerate([rejected_first, not rejected_first]):
        call = ToolCall(id="", name="skip" if rejected else "run", arguments={})
        result = ToolMessage(
            id=call.id,
            role="tool",
            content="result",
            requestor=call.requestor,
            execution_status="rejected" if rejected else "executed",
            error=rejected,
        )
        if mode == CommunicationMode.HALF_DUPLEX:
            trajectory.extend(
                [AssistantMessage(role="assistant", tool_calls=[call]), result]
            )
        else:
            trajectory.append(
                Tick(
                    tick_id=index,
                    timestamp=str(index),
                    agent_tool_calls=[call],
                    agent_tool_results=[result],
                )
            )

    evaluator = (
        ActionEvaluator
        if mode == CommunicationMode.HALF_DUPLEX
        else FullDuplexActionEvaluator
    )
    assert [call.name for call in evaluator.extract_tool_calls(trajectory)] == ["run"]
