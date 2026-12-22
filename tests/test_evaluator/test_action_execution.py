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
from tau2.orchestrator.modes import CommunicationMode


@pytest.fixture(scope="module")
def escalation_task():
    return next(task for task in get_tasks() if task.id == "task_004")


@pytest.mark.parametrize("mode", list(CommunicationMode))
@pytest.mark.parametrize(
    ("requestor", "result_status", "error", "reward"),
    [
        ("assistant", "executed", False, 1.0),
        ("assistant", "executed", True, 1.0),
        ("assistant", "rejected", True, 0.0),
        ("user", "executed", False, 0.0),
        ("assistant", None, False, 1.0),
    ],
)
def test_action_reward_matches_the_requestor_and_skips_rejected_calls(
    escalation_task, mode, requestor, result_status, error, reward
):
    task = escalation_task
    action = task.evaluation_criteria.actions[0]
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
        solo_mode=False,
        domain="banking_knowledge",
        mode=mode,
        env_kwargs={"retrieval_variant": "golden_retrieval", "task": task},
        communicate_scoring=CommunicateScoring(),
    )
    assert result.reward == reward
