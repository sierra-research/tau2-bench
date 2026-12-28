"""Tests for rescoring trajectories with tau2.scripts.evaluate_trajectories.

Regression coverage for full-duplex (voice) results: rescoring must detect
the communication mode from the results and use the tick-based evaluators,
instead of silently evaluating simulation.messages with the half-duplex
evaluators (reported in PR #386).
"""

from unittest.mock import patch

import pytest

from tau2.data_model.message import Tick, ToolCall, ToolMessage
from tau2.data_model.run_config import AudioNativeConfig
from tau2.data_model.simulation import (
    Info,
    Results,
    RewardInfo,
    SimulationRun,
    TerminationReason,
    UserInfo,
)
from tau2.data_model.tasks import (
    Action,
    EvaluationCriteria,
    InitialState,
    RewardType,
    Task,
    UserScenario,
)
from tau2.domains.retail import environment as retail
from tau2.environment.environment import Environment, EnvironmentInfo
from tau2.evaluator.evaluator_env import EnvironmentEvaluator
from tau2.orchestrator.modes import CommunicationMode
from tau2.run import get_tasks
from tau2.scripts import evaluate_trajectories as evaluate_trajectories_module
from tau2.scripts.evaluate_trajectories import (
    compute_simulation_rewards,
    get_communication_mode,
)

# ---- Fixtures ----


def _make_info(
    user_implementation: str = "user_simulator",
    audio_native_config: AudioNativeConfig = None,
) -> Info:
    return Info(
        git_commit="abc123",
        num_trials=1,
        max_steps=100,
        max_errors=10,
        user_info=UserInfo(implementation=user_implementation),
        agent_info={"implementation": "llm_agent"},
        environment_info=EnvironmentInfo(domain_name="mock", policy="test policy"),
        audio_native_config=audio_native_config,
    )


def _make_task(task_id: str) -> Task:
    return Task(
        id=task_id,
        user_scenario=UserScenario(instructions="test instruction"),
        evaluation_criteria=EvaluationCriteria(),
    )


def _make_half_duplex_sim(task_id: str) -> SimulationRun:
    return SimulationRun(
        id=f"sim-{task_id}",
        task_id=task_id,
        start_time="2026-01-01T00:00:00",
        end_time="2026-01-01T00:01:00",
        duration=60.0,
        termination_reason=TerminationReason.USER_STOP,
        messages=[],
    )


def _make_full_duplex_sim(task_id: str, ticks: list[Tick] = None) -> SimulationRun:
    """Full-duplex sims store ticks and no messages (see FullDuplexOrchestrator)."""
    return SimulationRun(
        id=f"sim-{task_id}",
        task_id=task_id,
        start_time="2026-01-01T00:00:00",
        end_time="2026-01-01T00:01:00",
        duration=60.0,
        termination_reason=TerminationReason.USER_STOP,
        messages=None,
        ticks=ticks if ticks is not None else [],
        mode=CommunicationMode.FULL_DUPLEX.value,
    )


# ---- Mode detection ----


class TestGetCommunicationMode:
    def test_half_duplex_by_default(self):
        sim = _make_half_duplex_sim("t0")
        results = Results(
            info=_make_info(),
            tasks=[_make_task("t0")],
            simulations=[sim],
        )
        assert get_communication_mode(results, sim) == CommunicationMode.HALF_DUPLEX

    def test_detects_voice_streaming_user_implementation(self):
        results = Results(
            info=_make_info(user_implementation="voice_streaming_user_simulator"),
            tasks=[_make_task("t0")],
            simulations=[],
        )
        assert get_communication_mode(results) == CommunicationMode.FULL_DUPLEX

    def test_detects_audio_native_config(self):
        results = Results(
            info=_make_info(audio_native_config=AudioNativeConfig()),
            tasks=[_make_task("t0")],
            simulations=[],
        )
        assert get_communication_mode(results) == CommunicationMode.FULL_DUPLEX

    def test_detects_full_duplex_simulation_mode(self):
        # Isolate the mode-field signal: no ticks stored (e.g. saved without
        # verbose tick data) and no run-level voice info.
        sim = _make_full_duplex_sim("t0")
        sim.ticks = None
        results = Results(
            info=_make_info(),
            tasks=[_make_task("t0")],
            simulations=[sim],
        )
        assert get_communication_mode(results, sim) == CommunicationMode.FULL_DUPLEX

    def test_detects_ticks_when_mode_missing(self):
        # Older full-duplex trajectories may predate the SimulationRun.mode
        # field and deserialize with the half_duplex default.
        sim = _make_full_duplex_sim("t0")
        sim.mode = CommunicationMode.HALF_DUPLEX.value
        results = Results(
            info=_make_info(),
            tasks=[_make_task("t0")],
            simulations=[sim],
        )
        assert get_communication_mode(results, sim) == CommunicationMode.FULL_DUPLEX

    def test_mixed_results_detected_per_simulation(self):
        full_duplex_sim = _make_full_duplex_sim("t0")
        half_duplex_sim = _make_half_duplex_sim("t1")
        results = Results(
            info=_make_info(),
            tasks=[_make_task("t0"), _make_task("t1")],
            simulations=[full_duplex_sim, half_duplex_sim],
        )
        assert (
            get_communication_mode(results, full_duplex_sim)
            == CommunicationMode.FULL_DUPLEX
        )
        assert (
            get_communication_mode(results, half_duplex_sim)
            == CommunicationMode.HALF_DUPLEX
        )


# ---- Rescoring passes the detected mode to the evaluator ----


class TestComputeSimulationRewardsMode:
    def _capture_mode(self, monkeypatch, results) -> list:
        captured = []

        def fake_evaluate_simulation(**kwargs):
            captured.append(kwargs)
            return RewardInfo(reward=1.0)

        monkeypatch.setattr(
            evaluate_trajectories_module,
            "evaluate_simulation",
            fake_evaluate_simulation,
        )
        compute_simulation_rewards(results)
        return captured

    def test_full_duplex_results_evaluated_in_full_duplex_mode(self, monkeypatch):
        results = Results(
            info=_make_info(user_implementation="voice_streaming_user_simulator"),
            tasks=[_make_task("t0")],
            simulations=[_make_full_duplex_sim("t0")],
        )
        captured = self._capture_mode(monkeypatch, results)
        assert len(captured) == 1
        assert captured[0]["mode"] == CommunicationMode.FULL_DUPLEX

    def test_half_duplex_results_evaluated_in_half_duplex_mode(self, monkeypatch):
        results = Results(
            info=_make_info(),
            tasks=[_make_task("t0")],
            simulations=[_make_half_duplex_sim("t0")],
        )
        captured = self._capture_mode(monkeypatch, results)
        assert len(captured) == 1
        assert captured[0]["mode"] == CommunicationMode.HALF_DUPLEX


# ---- End-to-end: rescoring a full-duplex results file uses tick evaluators ----


class TestFullDuplexRescoring:
    def test_rescoring_full_duplex_results_uses_ticks(self):
        """Regression test for PR #386: rescoring full-duplex results must
        evaluate simulation.ticks. The golden create_task action below only
        exists in the ticks (messages is None, as in real voice trajectories),
        so the half-duplex evaluators cannot produce this reward."""
        task = get_tasks("mock", task_ids=["create_task_1"])[0]
        tick = Tick(
            tick_id=0,
            timestamp="2026-01-01T00:00:30",
            agent_tool_calls=[
                ToolCall(
                    id="call_1",
                    name="create_task",
                    arguments={"user_id": "user_1", "title": "Important Meeting"},
                )
            ],
            agent_tool_results=[
                ToolMessage(
                    id="call_1",
                    role="tool",
                    content='{"task_id": "task_2", "title": "Important Meeting", '
                    '"description": null, "status": "pending"}',
                    requestor="assistant",
                )
            ],
        )
        results = Results(
            info=_make_info(user_implementation="voice_streaming_user_simulator"),
            tasks=[task],
            simulations=[_make_full_duplex_sim(task.id, ticks=[tick])],
        )

        rescored = compute_simulation_rewards(results)

        reward_info = rescored.simulations[0].reward_info
        assert reward_info.reward == 1.0
        assert reward_info.db_check is not None
        assert reward_info.db_check.db_match is True
        # The tick-based action evaluator matched the create_task call.
        assert reward_info.action_checks is not None
        assert all(check.action_match for check in reward_info.action_checks)


# ---- Re-grading options: strict_replay, env_kwargs, fresh tasks ----


class TestRegradingOptions:
    def _capture_eval_kwargs(self, monkeypatch, results, **compute_kwargs):
        captured = []

        def fake_evaluate_simulation(**kwargs):
            captured.append(kwargs)
            return RewardInfo(reward=1.0)

        monkeypatch.setattr(
            evaluate_trajectories_module,
            "evaluate_simulation",
            fake_evaluate_simulation,
        )
        compute_simulation_rewards(results, **compute_kwargs)
        return captured

    def test_rescoring_uses_lenient_replay(self, monkeypatch):
        """Re-grading replays historical trajectories whose recorded tool
        outputs may cosmetically predate current tool code; the replay must
        not abort on output-text drift."""
        results = Results(
            info=_make_info(),
            tasks=[_make_task("t0")],
            simulations=[_make_half_duplex_sim("t0")],
        )
        captured = self._capture_eval_kwargs(monkeypatch, results)
        assert captured[0]["strict_replay"] is False

    def test_rescoring_banking_passes_read_log_allowlist(self, monkeypatch):
        """banking_knowledge live grading logs golden-trajectory reads to the
        agent_discoverable_tools table via a per-task allowlist; re-grading
        must pass the same allowlist or required-read assertions silently
        stop discriminating."""
        task = _make_task("t0")
        task.evaluation_criteria = EvaluationCriteria(
            actions=[
                Action(
                    action_id="t0_0",
                    requestor="assistant",
                    name="call_discoverable_agent_tool",
                    arguments={
                        "agent_tool_name": "get_bank_account_transactions_9173",
                        "arguments": "{}",
                    },
                )
            ]
        )
        results = Results(
            info=_make_info(),
            tasks=[task],
            simulations=[_make_half_duplex_sim("t0")],
        )
        results.info.environment_info = EnvironmentInfo(
            domain_name="banking_knowledge", policy="test policy"
        )
        captured = self._capture_eval_kwargs(monkeypatch, results)
        assert captured[0]["env_kwargs"] == {
            "read_log_allowlist": {"get_bank_account_transactions_9173"}
        }

    def test_non_banking_domain_gets_no_env_kwargs(self, monkeypatch):
        results = Results(
            info=_make_info(),
            tasks=[_make_task("t0")],
            simulations=[_make_half_duplex_sim("t0")],
        )
        captured = self._capture_eval_kwargs(monkeypatch, results)
        assert captured[0]["env_kwargs"] is None

    def test_fresh_tasks_reloads_task_definitions(self, monkeypatch):
        """--fresh-tasks must grade against the current data-dir task
        definitions, not the ones embedded in the results file."""
        embedded_task = get_tasks("mock", task_ids=["create_task_1"])[0]
        embedded_task = embedded_task.model_copy(deep=True)
        embedded_task.evaluation_criteria = EvaluationCriteria()  # stale criteria
        results = Results(
            info=_make_info(),
            tasks=[embedded_task],
            simulations=[_make_half_duplex_sim(embedded_task.id)],
        )

        captured = self._capture_eval_kwargs(monkeypatch, results, fresh_tasks=True)
        current_task = get_tasks("mock", task_ids=["create_task_1"])[0]
        assert (
            captured[0]["task"].evaluation_criteria == current_task.evaluation_criteria
        )
        assert captured[0]["task"].evaluation_criteria != EvaluationCriteria()

    def test_embedded_tasks_used_by_default(self, monkeypatch):
        embedded_task = get_tasks("mock", task_ids=["create_task_1"])[0]
        embedded_task = embedded_task.model_copy(deep=True)
        embedded_task.evaluation_criteria = EvaluationCriteria()
        results = Results(
            info=_make_info(),
            tasks=[embedded_task],
            simulations=[_make_half_duplex_sim(embedded_task.id)],
        )
        captured = self._capture_eval_kwargs(monkeypatch, results)
        assert captured[0]["task"].evaluation_criteria == EvaluationCriteria()


def test_rescoring_preserves_semantic_settings_in_both_modes(monkeypatch):
    from tau2.data_model.semantic_communication import (
        CommunicateScoring,
        SemanticCommunicateSettings,
    )
    from tau2.data_model.simulation import TextRunConfig
    from tau2.runner.batch import _load_run_tasks
    from tau2.runner.helpers import get_info

    config = TextRunConfig(
        domain="retail",
        language="es",
        num_tasks=1,
        communicate_scoring=CommunicateScoring(
            judge=SemanticCommunicateSettings(
                model="recorded-judge", model_args={"reasoning_effort": "low"}
            )
        ),
    )
    tasks = _load_run_tasks(config)
    info = get_info(config, tasks=tasks)
    seen = []

    def evaluate(**kwargs):
        seen.append(kwargs)
        return RewardInfo(reward=1)

    monkeypatch.setattr(evaluate_trajectories_module, "evaluate_simulation", evaluate)
    original = Results(
        info=info,
        tasks=tasks,
        simulations=[
            _make_half_duplex_sim(tasks[0].id),
            _make_full_duplex_sim(tasks[0].id),
        ],
    )
    restored = Results.model_validate_json(original.model_dump_json())
    rescored = compute_simulation_rewards(restored)
    assert rescored.info == info
    assert len(seen) == 2
    assert {call["mode"] for call in seen} == {
        CommunicationMode.HALF_DUPLEX,
        CommunicationMode.FULL_DUPLEX,
    }
    assert all(
        call["customer_language"] == "es"
        and call["communicate_scoring"] == info.communicate_scoring
        for call in seen
    )
    assert all(sim.reward_info.reward == 1 for sim in rescored.simulations)


def test_fresh_tasks_cannot_replace_pinned_language_tasks():
    info = _make_info()
    info.language = "es"
    original = Results(
        info=info, tasks=[_make_task("t")], simulations=[_make_half_duplex_sim("t")]
    )
    with pytest.raises(ValueError, match="pinned language"):
        compute_simulation_rewards(original, fresh_tasks=True)


def test_rescoring_ignores_voice_id_overrides_but_not_persona_changes(monkeypatch):
    """TAU2_VOICE_ID_* changes delivery only; re-grading must not depend on it."""
    from tau2.data_model.run_config import AudioNativeConfig
    from tau2.data_model.simulation import VoiceRunConfig
    from tau2.runner.batch import _load_run_tasks
    from tau2.runner.helpers import get_info

    config = VoiceRunConfig(
        domain="retail",
        language="es",
        num_tasks=1,
        audio_native_config=AudioNativeConfig(),
    )
    tasks = _load_run_tasks(config)
    info = get_info(config, tasks=tasks)
    persona_id = info.language_tasks[tasks[0].id].persona_id
    monkeypatch.setattr(
        evaluate_trajectories_module,
        "evaluate_simulation",
        lambda **kwargs: RewardInfo(reward=1),
    )

    def rescore(recorded):
        results = Results(
            info=recorded,
            tasks=tasks,
            simulations=[_make_full_duplex_sim(tasks[0].id)],
        )
        return compute_simulation_rewards(
            Results.model_validate_json(results.model_dump_json())
        )

    monkeypatch.setenv(f"TAU2_VOICE_ID_ES_{persona_id}".upper(), "unofficial-voice")
    assert rescore(info).simulations[0].reward_info.reward == 1

    changed = info.model_copy(deep=True)
    changed.language_tasks[tasks[0].id].persona.gender_guidance = "changed"
    with pytest.raises(ValueError, match="persona differs"):
        rescore(changed)


@pytest.fixture
def cancellation_task(tmp_path, monkeypatch):
    db = retail.RetailDB.load(retail.RETAIL_DB_PATH)
    order = next(order for order in db.orders.values() if order.status == "pending")
    db.orders = {order.order_id: order}
    db.users = {order.user_id: db.users[order.user_id]}
    db.products = {}
    path = tmp_path / "db.json"
    db.dump(path)
    monkeypatch.setattr(retail, "RETAIL_DB_PATH", path)
    cancellation = Action(
        action_id="cancel",
        name="cancel_pending_order",
        arguments={"order_id": order.order_id, "reason": "no longer needed"},
    )
    task = _make_task("cancel")
    task.evaluation_criteria = EvaluationCriteria(
        actions=[cancellation], reward_basis=[RewardType.DB]
    )
    return task


def test_rescore_reuses_only_the_target_within_one_batch(cancellation_task):
    task = cancellation_task
    cancellation = task.evaluation_criteria.actions[0]
    info = _make_info()
    info.environment_info = EnvironmentInfo(domain_name="retail", policy="test")
    tick = Tick(
        tick_id=0,
        timestamp="2026-01-01T00:00:30",
        agent_tool_calls=[
            ToolCall(
                id="call", name=cancellation.name, arguments=cancellation.arguments
            )
        ],
        agent_tool_results=[ToolMessage(id="call", role="tool", content="old output")],
    )
    results = Results(
        info=info,
        tasks=[task],
        simulations=[
            _make_half_duplex_sim(task.id),
            _make_full_duplex_sim(task.id, [tick]),
        ],
    )
    with patch.object(
        Environment, "get_db_hash", autospec=True, side_effect=Environment.get_db_hash
    ) as hashes:
        for batch in (1, 2):
            rescored = compute_simulation_rewards(results)
            assert [run.reward_info.reward for run in rescored.simulations] == [0, 1]
            # Two independent predictions, one target. Another batch starts fresh.
            assert hashes.call_count == 3 * batch


def test_reference_depends_on_actions_database_and_replay_mode(cancellation_task):
    task = cancellation_task
    cancellation = task.evaluation_criteria.actions.pop()
    cache = {}

    def score(strict=True):
        return EnvironmentEvaluator.calculate_reward(
            retail.get_environment,
            task,
            [],
            strict_replay=strict,
            reference_cache=cache,
        ).reward

    assert score() == 1
    task.evaluation_criteria.actions = [cancellation]
    assert score() == 0
    assert score(strict=False) == 0
    assert len(cache) == 3

    # Same path and file size, different state: both empty replays must still agree.
    task.evaluation_criteria.actions = []
    path = retail.RETAIL_DB_PATH
    db = retail.RetailDB.load(path)
    order = db.orders[cancellation.arguments["order_id"]]
    order.address.city = "X" * len(order.address.city)
    db.dump(path)
    assert score() == 1


def test_reference_is_discarded_if_database_changed_then_restored(cancellation_task):
    task = cancellation_task
    task.evaluation_criteria.actions = []
    cache = {}
    path = retail.RETAIL_DB_PATH
    restored = path.with_suffix(".saved")
    restored.write_bytes(path.read_bytes())
    load = retail.RetailDB.load
    changed = load(path)
    next(iter(changed.orders.values())).address.city = "temporary"
    loads = 0

    def load_database(path):
        nonlocal loads
        loads += 1
        if loads != 2:
            return load(path)
        # Only the first reference sees another city. Both probes see the
        # original bytes, but restoring a separate file changes its identity.
        changed.dump(path)
        try:
            return load(path)
        finally:
            restored.replace(path)

    with patch.object(retail.RetailDB, "load", side_effect=load_database):
        scores = [
            EnvironmentEvaluator.calculate_reward(
                retail.get_environment, task, [], reference_cache=cache
            ).reward
            for _ in range(3)
        ]
    assert scores == [0, 1, 1]


def test_unencodable_reference_falls_back_to_replay(cancellation_task):
    cache = {}
    with patch("tau2.evaluator.evaluator_env.json") as encoder:
        encoder.dumps.side_effect = RecursionError
        result = EnvironmentEvaluator.calculate_reward(
            retail.get_environment, cancellation_task, [], reference_cache=cache
        )
    assert result.reward == 0
    assert cache == {}


def test_failed_reference_is_retried(monkeypatch, cancellation_task):
    task = cancellation_task
    cache = {}
    original = Environment.make_tool_call
    calls = 0

    def fail_once(env, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ValueError("transient failure")
        return original(env, **kwargs)

    monkeypatch.setattr(Environment, "make_tool_call", fail_once)
    scores = [
        EnvironmentEvaluator.calculate_reward(
            retail.get_environment, task, [], reference_cache=cache
        ).reward
        for _ in range(3)
    ]
    # The missing cancellation leaves the first reference unchanged.
    assert scores == [1, 0, 0]
    assert calls == 2


def test_reference_uses_the_supplied_database(cancellation_task):
    task = cancellation_task
    task.evaluation_criteria.actions = []
    db = retail.RetailDB.load(retail.RETAIL_DB_PATH)
    (order,) = db.orders.values()
    cache = {}

    # The scenario can change in memory while the file on disk stays the same.
    for city in ("Lima", "Oslo"):
        order.address.city = city
        result = EnvironmentEvaluator.calculate_reward(
            retail.get_environment,
            task,
            [],
            env_kwargs={"db": db, "policy": "test"},
            reference_cache=cache,
        )
        assert result.db_check.db_match


def test_nonstandard_environments_bypass_reference_reuse(cancellation_task):
    task = cancellation_task
    cache = {}
    for constructor, kwargs, initial in [
        (lambda **kw: retail.get_environment(**kw), {}, None),
        (retail.get_environment, {"policy": "custom"}, None),
        (retail.get_environment, {}, InitialState()),
    ]:
        task.initial_state = initial
        result = EnvironmentEvaluator.calculate_reward(
            constructor, task, [], env_kwargs=kwargs, reference_cache=cache
        )
        assert result.reward == 0
        assert cache == {}
