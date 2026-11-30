"""Provider-free replay through the full-duplex scorer on a released task."""

import pytest

from tau2.data_model.message import Tick, ToolCall
from tau2.data_model.semantic_communication import CommunicateScoring
from tau2.data_model.simulation import SimulationRun, TerminationReason
from tau2.data_model.tasks import RewardType
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tau2.multilingual.runtime import language_environment_kwargs, load_language
from tau2.orchestrator.modes import CommunicationMode
from tau2.registry import registry

TASK_ID = "[mobile_data_issue]airplane_mode_on|data_mode_off[PERSONA:None]"


@pytest.mark.parametrize(
    ("tool_names", "expected_reward"),
    [
        (("toggle_airplane_mode", "toggle_data"), 1.0),
        (("toggle_airplane_mode",), 0.0),
    ],
    ids=["both-settings-restored", "data-still-disabled"],
)
def test_full_duplex_telecom_replays_user_actions(tool_names, expected_reward):
    loaded = load_language("en", "telecom", mode="voice")
    task = loaded.task_index[TASK_ID]
    assert task.evaluation_criteria.reward_basis == [RewardType.ENV_ASSERTION]
    env_kwargs = language_environment_kwargs(loaded)
    environment = registry.get_env_constructor("telecom")(**env_kwargs)
    environment.set_state(
        initialization_data=task.initial_state.initialization_data,
        initialization_actions=task.initial_state.initialization_actions,
        message_history=task.initial_state.message_history,
    )

    timestamp = "2026-01-01T00:00:00Z"
    ticks = []
    for tick_id, name in enumerate(tool_names):
        call = ToolCall(id=f"call-{tick_id}", name=name, arguments={}, requestor="user")
        result = environment.get_response(call)
        assert not result.error, result.content
        ticks.append(
            Tick(
                tick_id=tick_id,
                timestamp=timestamp,
                user_tool_calls=[call],
                user_tool_results=[result],
            )
        )

    simulation = SimulationRun(
        id="telecom-replay",
        task_id=task.id,
        timestamp=timestamp,
        start_time=timestamp,
        end_time=timestamp,
        duration=0,
        termination_reason=TerminationReason.USER_STOP,
        ticks=ticks,
    )
    reward = evaluate_simulation(
        simulation=simulation,
        task=task,
        evaluation_type=EvaluationType.ALL,
        solo_mode=False,
        domain="telecom",
        mode=CommunicationMode.FULL_DUPLEX,
        env_kwargs=env_kwargs,
        communicate_scoring=CommunicateScoring(scorer="substring"),
        customer_language="en",
    )

    assert reward.reward == expected_reward
    assert reward.reward_breakdown[RewardType.ENV_ASSERTION] == expected_reward
    checks = {
        check.env_assertion.func_name: check.met for check in reward.env_assertions
    }
    assert checks == {
        "assert_mobile_data_status": bool(expected_reward),
        "assert_internet_speed": bool(expected_reward),
    }
