"""run_tasks with workers=0 must behave exactly as before the TaskSource seam.

run_single_task is monkeypatched so no LLM is called; what's under test is the
batch loop itself: every (task, trial) executes once, results are
checkpointed, and a resume runs nothing.
"""

import json
import uuid
from unittest.mock import Mock

import pytest

from tau2.data_model.simulation import (
    Results,
    SimulationRun,
    TerminationReason,
    TextRunConfig,
)
from tau2.run import get_tasks
from tau2.runner import batch as batch_mod
from tau2.runner.batch import run_tasks
from tau2.utils.errors import NonRetryableError


def _make_config(**overrides) -> TextRunConfig:
    defaults = dict(
        domain="mock",
        agent="llm_agent",
        user="user_simulator",
        task_ids=["create_task_1", "update_task_1"],
        llm_agent="gpt-3.5-turbo",
        llm_args_agent={},
        llm_user="gpt-3.5-turbo",
        llm_args_user={},
        num_trials=2,
        max_steps=20,
        max_errors=10,
        save_to=None,
        max_concurrency=2,
        auto_resume=True,
    )
    defaults.update(overrides)
    return TextRunConfig(**defaults)


def _install_fake_run_single_task(monkeypatch, calls: list):
    def fake_run_single_task(config, task, *, seed=None, **kwargs):
        calls.append((task.id, seed))
        return SimulationRun(
            id=str(uuid.uuid4()),
            task_id=task.id,
            start_time="2026-01-01T00:00:00",
            end_time="2026-01-01T00:01:00",
            duration=1.0,
            termination_reason=TerminationReason.USER_STOP,
            messages=[],
            seed=seed,
        )

    monkeypatch.setattr(batch_mod, "run_single_task", fake_run_single_task)


def test_all_task_trials_execute_and_checkpoint(tmp_path, monkeypatch):
    calls: list = []
    _install_fake_run_single_task(monkeypatch, calls)

    config = _make_config()
    tasks = get_tasks("mock", task_ids=config.task_ids)
    save_path = tmp_path / "results.json"

    results = run_tasks(
        config,
        tasks,
        save_path=save_path,
        save_dir=tmp_path,
        console_display=False,
    )

    assert len(calls) == 4  # 2 tasks x 2 trials
    assert len(results.simulations) == 4
    with open(save_path) as f:
        saved = json.load(f)
    assert len(saved["simulations"]) == 4
    pairs = {(s["task_id"], s["trial"]) for s in saved["simulations"]}
    assert len(pairs) == 4


def test_resume_runs_nothing_when_complete(tmp_path, monkeypatch):
    calls: list = []
    _install_fake_run_single_task(monkeypatch, calls)

    config = _make_config()
    tasks = get_tasks("mock", task_ids=config.task_ids)
    save_path = tmp_path / "results.json"

    run_tasks(
        config, tasks, save_path=save_path, save_dir=tmp_path, console_display=False
    )
    first_run_calls = len(calls)

    results = run_tasks(
        config, tasks, save_path=save_path, save_dir=tmp_path, console_display=False
    )

    assert len(calls) == first_run_calls  # nothing re-ran
    assert len(results.simulations) == 4


@pytest.mark.parametrize("results_format", ["json", "dir"])
def test_unseeded_resume_reuses_trials_when_adding_work(
    tmp_path, monkeypatch, results_format
):
    calls = []
    _install_fake_run_single_task(monkeypatch, calls)
    # Make each fresh draw different, including a valid seed of zero.
    rng = Mock()
    rng.randint.side_effect = [0, 10, 20, 30, 40]
    monkeypatch.setattr(batch_mod, "random", rng)

    config = _make_config(seed=None)
    tasks = get_tasks("mock", task_ids=config.task_ids)
    path = tmp_path / "results.json"
    kwargs = dict(
        save_path=path,
        save_dir=tmp_path,
        console_display=False,
        results_format=results_format,
    )
    initial = config.model_copy(update={"num_trials": 1, "task_ids": [tasks[0].id]})
    first = run_tasks(initial, tasks[:1], **kwargs).simulations[0]

    # Add a task to the existing trial and a new trial for both tasks.
    calls.clear()
    run_tasks(config, tasks, **kwargs)
    assert sorted(calls) == sorted(
        [(tasks[1].id, 0), (tasks[0].id, 20), (tasks[1].id, 20)]
    )
    saved = Results.load(path).simulations
    assert len(saved) == 4
    assert first.id in {s.id for s in saved}
    assert {(s.task_id, s.trial) for s in saved} == {
        (task.id, trial) for task in tasks for trial in range(2)
    }

    calls.clear()
    run_tasks(config, tasks, **kwargs)
    assert not calls


def test_unseeded_resume_recovers_seed_from_retryable_failure(tmp_path, monkeypatch):
    _install_fake_run_single_task(monkeypatch, [])
    config = _make_config(seed=None, num_trials=1)
    tasks = get_tasks("mock", task_ids=config.task_ids)
    path = tmp_path / "results.json"
    results = run_tasks(config, tasks, save_path=path, console_display=False)
    completed, retry = results.simulations
    completed.seed = None  # Older record without a seed.
    retry.termination_reason = TerminationReason.INFRASTRUCTURE_ERROR
    retry.seed = 42
    results.save(path)

    prep = batch_mod.prepare_batch(config, tasks, save_path=path)
    assert [(u.task_id, u.trial, u.seed) for u in prep.units] == [
        (retry.task_id, 0, 42)
    ]
    assert [s.id for s in prep.simulation_results.simulations] == [completed.id]


@pytest.mark.parametrize("concurrency", [1, 2])
def test_nonretryable_error_aborts_local_batch_without_failed_scores(
    tmp_path, monkeypatch, concurrency
):
    calls = []

    def fail(config, task, **kwargs):
        calls.append(task.id)
        raise NonRetryableError("incompatible server protocol")

    monkeypatch.setattr(batch_mod, "run_single_task", fail)
    config = _make_config(max_concurrency=concurrency)
    tasks = get_tasks("mock", task_ids=config.task_ids)
    save_path = tmp_path / "results.json"
    with pytest.raises(NonRetryableError, match="incompatible server protocol"):
        run_tasks(
            config, tasks, save_path=save_path, save_dir=tmp_path, console_display=False
        )

    assert 1 <= len(calls) <= concurrency
    assert json.loads(save_path.read_text())["simulations"] == []
