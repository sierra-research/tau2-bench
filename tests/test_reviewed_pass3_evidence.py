"""Full records take precedence over stale indices throughout crossed scoring."""

import json
from pathlib import Path

import pytest
from test_results_format import _make_info, _make_sim, _make_task

from tau2.data_model.simulation import Results, RewardInfo, TerminationReason
from tau2.runner.pass3 import (
    CROSSED_CONDITIONS,
    summarize_crossed_pass3,
    validate_regular_source,
)


def grid(tmp):
    tasks = [_make_task(k) for k in ("one", "two")]
    results = {}
    paths = {}
    for c in CROSSED_CONDITIONS:
        info = _make_info()
        info.seed = c.seed
        info.channel_effects_mode = c.channel_effects_mode
        info.speech_effects_mode = c.speech_effects_mode
        info.pass3_condition = None if c.label == "regular" else c.label
        sims = [_make_sim(t.id) for t in tasks]
        for sim in sims:
            sim.reward_info = RewardInfo(reward=1.0)
        result = Results(info=info, tasks=tasks, simulations=sims)
        path = tmp / c.label / "results.json"
        result.save(path, format="dir")
        results[c.label] = Results.load(path)
        paths[c.label] = str(path)
    return tasks, results, paths


def both_reject(tasks, r, p):
    a = r["regular"]
    with pytest.raises(ValueError):
        validate_regular_source(a, a.info, tasks)
    with pytest.raises(ValueError):
        summarize_crossed_pass3(r, p)


@pytest.mark.parametrize("count", [0, 1])
@pytest.mark.parametrize("beside_shards", [False, True])
def test_filtered_export_uses_only_retained_records(tmp_path, count, beside_shards):
    tasks, r, p = grid(tmp_path)
    a = r["regular"]
    a.simulations = a.simulations[:count]
    path = tmp_path / ("regular" if beside_shards else "independent") / "reviewed.json"
    a.save(path, format="json")
    doc = json.loads(path.read_text())
    assert len(doc["simulation_index"]) == len(doc["simulations"]) == count
    for read in (Results.load, Results.load_metadata):
        r["regular"] = read(path)
        both_reject(tasks, r, p)


@pytest.mark.parametrize(
    "field",
    [
        "missing",
        "empty",
        "reward",
        "trial",
        "task_id",
        "termination_reason",
        "duplicate_id",
        "duplicate_task",
    ],
)
def test_legacy_or_mutated_snapshot_with_stale_index_cannot_score(tmp_path, field):
    tasks, r, p = grid(tmp_path)
    a = r["regular"]
    if field == "missing":
        a.simulations.pop()
    elif field == "empty":
        a.simulations = []
    elif field == "reward":
        a.simulations[0].reward_info.reward = 0.0
    elif field == "trial":
        a.simulations[0].trial = 1
    elif field == "task_id":
        a.simulations[0].task_id = "foreign"
    elif field == "termination_reason":
        a.simulations[0].termination_reason = TerminationReason.INFRASTRUCTURE_ERROR
    elif field == "duplicate_id":
        a.simulations[1].id = a.simulations[0].id
    elif field == "duplicate_task":
        a.simulations[1].task_id = a.simulations[0].task_id
    # Raw legacy writer retained the original index; do not use new save().
    stale = tmp_path / "regular" / "legacy-reviewed.json"
    stale.write_text(a.model_dump_json())
    r["regular"] = Results.load(stale)
    both_reject(tasks, r, p)
    # Deliberate empty/full in-memory copies also fail, independent of file names.
    r["regular"] = a
    both_reject(tasks, r, p)


def test_duplicate_call_ids_even_if_index_and_body_agree(tmp_path):
    tasks, r, p = grid(tmp_path)
    a = r["regular"]
    a.simulations[1].id = a.simulations[0].id
    export = tmp_path / "duplicate.json"
    a.save(export)
    for read in (Results.load, Results.load_metadata):
        r["regular"] = read(export)
        both_reject(tasks, r, p)


def test_reuse_clean_directory_metadata_and_monolith_no_index(tmp_path):
    tasks, r, p = grid(tmp_path)

    for mode in ("full_dir", "directory_metadata", "plain_json", "reviewed_json"):
        source = Path(p["regular"])
        if mode == "directory_metadata":
            regular = Results.load_metadata(source)
        elif mode.endswith("json"):
            raw = Results.load(source)
            if mode == "plain_json":
                raw.simulation_index = None
            dest = source.with_name(mode + ".json")
            raw.save(dest)
            regular = Results.load(dest)
        else:
            regular = Results.load(source)
        validate_regular_source(regular, regular.info, tasks)
        r["regular"] = regular
        assert summarize_crossed_pass3(r, p).pass3 == 1.0


def test_incomplete_or_replaced_shard_not_masked_by_header(tmp_path):
    tasks, r, p = grid(tmp_path)

    source = Path(p["regular"])
    shard = next((source.parent / "simulations").glob("*.json"))
    doc = json.loads(shard.read_text())
    doc["reward_info"]["reward"] = 0.0
    shard.write_text(json.dumps(doc))
    r["regular"] = Results.load(source)
    both_reject(tasks, r, p)


def test_metadata_projection_uses_embedded_reward_instead_of_old_cache(tmp_path):
    tasks, r, p = grid(tmp_path)
    a = r["regular"]
    a.simulations[1].reward_info.reward = 0.0
    stale = tmp_path / "legacy.json"
    stale.write_text(a.model_dump_json())
    r["regular"] = Results.load_metadata(stale)
    assert r["regular"].simulation_index[1].reward == 0.0
    # Summaries can display the projected reward. Both formal scoring
    # entry points still have to reject the contradictory source.
    both_reject(tasks, r, p)


@pytest.mark.parametrize("fmt", ["dir", "json"])
@pytest.mark.parametrize("retry", [False, True])
def test_resumed_results_include_replacements(tmp_path, monkeypatch, fmt, retry):
    from test_runner.test_local_seam import _install_fake_run_single_task, _make_config

    from tau2.run import get_tasks
    from tau2.runner.batch import run_tasks

    calls = []
    _install_fake_run_single_task(monkeypatch, calls)
    config = _make_config(num_trials=1)
    tasks = get_tasks(config.domain, task_ids=config.task_ids)

    def run(path, storage):
        return run_tasks(
            config,
            tasks,
            save_path=path,
            save_dir=path.parent,
            results_format=storage,
            console_display=False,
        )

    initial = tmp_path / "initial" / "results.json"
    run(initial, "dir")
    partial = Results.load(initial)
    pending = partial.simulations[-1]
    if retry:
        pending.termination_reason = TerminationReason.INFRASTRUCTURE_ERROR
    else:
        partial.simulations.pop()
    path = tmp_path / "resumed" / "results.json"
    partial.save(path, format=fmt)
    completed = run(path, fmt)
    assert len(calls) == 3
    for result in (completed, Results.load(path)):
        index = result.index_for_scoring()
        assert {e.task_id for e in index} == {t.id for t in tasks}
        assert pending.id not in {e.id for e in index}


@pytest.mark.parametrize("read", [Results.load, Results.load_metadata])
@pytest.mark.parametrize(
    "damage", ["header_only", "missing", "changed", "null", "invalid_reason"]
)
def test_stale_disk_evidence_cannot_authorize_a_score(tmp_path, read, damage):
    tasks, runs, paths = grid(tmp_path)
    path = Path(paths["regular"])
    if damage == "header_only":
        # The CLI resolves a --regular-results directory to this file path.
        copy = tmp_path / "results.json"
        copy.write_bytes(path.read_bytes())
        path = copy
    elif damage in ("missing", "changed"):
        shard = next((path.parent / "simulations").glob("*.json"))
        if damage == "missing":
            shard.unlink()
        else:
            call = json.loads(shard.read_text())
            call["reward_info"]["reward"] = 0.0
            shard.write_text(json.dumps(call))
    else:
        data = runs["regular"].model_dump(mode="json")
        if damage == "null":
            data["simulations"] = None
        else:
            data["simulations"][0]["termination_reason"] = "invalid"
        path = path.with_name("reviewed.json")
        path.write_text(json.dumps(data))

    paths["regular"] = str(path)
    with pytest.raises(ValueError):
        validate_regular_source(read(path), runs["regular"].info, tasks)
    with pytest.raises(ValueError):
        runs["regular"] = read(path)
        summarize_crossed_pass3(runs, paths)


def test_metadata_for_plain_json_can_score_from_embedded_calls(tmp_path):
    tasks, runs, paths = grid(tmp_path)
    regular = runs["regular"]
    regular.simulation_index = None
    regular.simulations[0].reward_info.reward = 0.0
    path = tmp_path / "plain.json"
    regular.save(path)
    paths["regular"] = str(path)
    runs["regular"] = Results.load_metadata(path)
    assert runs["regular"].simulations == []
    validate_regular_source(runs["regular"], regular.info, tasks)
    assert summarize_crossed_pass3(runs, paths).pass3 == 0.5


def test_infra_failure_cannot_score_even_with_matching_index(tmp_path):
    tasks, runs, paths = grid(tmp_path)
    regular = runs["regular"]
    regular.simulations[0].termination_reason = TerminationReason.INFRASTRUCTURE_ERROR
    regular.simulation_index = regular._build_simulation_index()
    both_reject(tasks, runs, paths)


@pytest.mark.parametrize("case", ["empty_id", "nan", "inf"])
def test_unusable_scoring_facts_are_not_an_ordinary_failure(tmp_path, case):
    tasks, runs, paths = grid(tmp_path)
    r = runs["regular"]
    r.simulation_index = None
    if case == "empty_id":
        r.simulations[0].id = " "
    else:
        r.simulations[0].reward_info.reward = float(case)
    both_reject(tasks, runs, paths)


def test_saving_unloaded_metadata_does_not_destroy_calls(tmp_path):
    _, _, paths = grid(tmp_path)
    source = Path(paths["regular"])
    before = source.read_bytes()
    with pytest.raises(ValueError, match="full simulations"):
        Results.load_metadata(source).save(source)
    assert source.read_bytes() == before


def test_replaced_shard_with_matching_filename_set_is_rejected(tmp_path):
    _, _, paths = grid(tmp_path)
    path = Path(paths["regular"])
    a, b = sorted((path.parent / "simulations").glob("*.json"))
    left, right = a.read_bytes(), b.read_bytes()
    a.write_bytes(right)
    b.write_bytes(left)
    with pytest.raises(ValueError, match="ID"):
        Results.load(path)
