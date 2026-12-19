"""Trials with a withheld required DB check must not export as passes (#788).

When the environment evaluator cannot certify the DB end state (for
example because replaying the gold actions left an incomplete reference
state), the saved reward record carries no DB verdict: ``db_check`` is
None and the breakdown has no DB component. If every remaining component
passed, the scalar reward is 1.0. ``read_task_trials`` must not report
such a trial as SCORED -- a required criterion was never judged -- so it
exports as UNSCORED instead.

The fixture is a one-cell (en/retail, voice) published frame whose two
tasks are synthetic: task 0 requires DB + NL_ASSERTION, task 1 requires
NL_ASSERTION only.
"""

import json
from pathlib import Path

import pytest
import yaml

from tau2.data_model.benchmark import BenchmarkFrame, CellFrame, TrialStatus
from tau2.data_model.run_config import AudioNativeConfig
from tau2.data_model.semantic_communication import (
    CommunicateScoring,
    SemanticCommunicateSettings,
)
from tau2.data_model.simulation import (
    DBCheck,
    Results,
    RewardInfo,
    SimulationRun,
    TerminationReason,
    VoiceRunConfig,
)
from tau2.data_model.tasks import RewardType
from tau2.domains.retail.data_model import RetailDB
from tau2.metrics.benchmark import read_task_trials
from tau2.multilingual.runtime import load_language
from tau2.runner.helpers import get_info
from tau2.runner.presets import binding_revision, resolve_configs

REVIEWED_CONTENT = (
    Path(__file__).parents[1]
    / "test_multilingual/fixtures/reviewed_prompt_content.json"
)

TASK_ROWS = [
    {
        "id": "retail-localized-0",
        "user_scenario": {"instructions": "Fixture caller."},
        "evaluation_criteria": {
            "reward_basis": ["DB", "NL_ASSERTION"],
            "nl_assertions": ["The agent confirmed the exchange."],
        },
    },
    {
        "id": "retail-localized-1",
        "user_scenario": {"instructions": "Fixture caller."},
        "evaluation_criteria": {
            "reward_basis": ["NL_ASSERTION"],
            "nl_assertions": ["The agent confirmed the exchange."],
        },
    },
]


@pytest.fixture
def db_frame(tmp_path, monkeypatch):
    import tau2.utils

    monkeypatch.setattr(tau2.utils, "DATA_DIR", tmp_path)
    directory = tmp_path / "tau2/domains/retail"
    directory.mkdir(parents=True)
    RetailDB(users={}, products={}, orders={}).dump(str(directory / "db.json"))
    (directory / "policy.md").write_text("Fixture domain policy.\n")

    root = tmp_path / "tau2/multilingual/en"
    root.mkdir(parents=True)
    (root / "retail.json").write_text(json.dumps(TASK_ROWS))
    (root / "retail-metadata.json").write_text(
        json.dumps(
            {
                row["id"]: {
                    "canonical_task_id": str(i),
                    "caller_gender": "female",
                }
                for i, row in enumerate(TASK_ROWS)
            }
        )
    )
    reviewed = json.loads(REVIEWED_CONTENT.read_text())["en"]
    speaker = dict(
        gender="female",
        locale="Fixture",
        variety="Fixture",
        gender_guidance="You are a female customer.",
        voice=dict(
            voice_id="fixture-voice",
            backchannel_phrases=["Mm"],
            voice_examples=reviewed["prompt_content"]["voice_examples"],
        ),
    )
    pack = dict(
        schema_version=3,
        language="en",
        revision="fixture-pack-v1",
        display_name="en",
        agent_language_clause="Fixture language instruction.",
        agent_greeting="Fixture greeting.",
        voice=dict(
            spellout_section=reviewed["spellout_section"],
            speech_insert_events_per_minute=1.0,
            backchannel_level="medium",
        ),
        personas={"speaker": speaker},
        domains={
            "retail": dict(
                revision="fixture-tasks-v1",
                tasks_file="retail.json",
                task_metadata_file="retail-metadata.json",
                canonical_scenario=True,
            )
        },
    )
    (root / "pack.yaml").write_text(yaml.safe_dump(pack))
    cell = CellFrame(
        language="en",
        domain="retail",
        canonical_task_ids=[str(i) for i in range(len(TASK_ROWS))],
        binding_revision=binding_revision(load_language("en", "retail", mode="voice")),
    )
    return BenchmarkFrame(
        benchmark_version="voice-v2",
        revision="fixture-frame-v1",
        mode="voice",
        trials=[0],
        cells=[cell],
    )


def _export(db_frame, tmp_path, reward_infos):
    """Save one results cell with the given {task_id: RewardInfo} and read it back."""
    template = VoiceRunConfig(
        audio_native_config=AudioNativeConfig(reasoning_effort="minimal"),
        communicate_scoring=CommunicateScoring(
            judge=SemanticCommunicateSettings(model="fixture", model_args={})
        ),
    )
    root = tmp_path / "matrix"
    plan = resolve_configs(
        db_frame, template, root, languages=["en"], domains=["retail"]
    )
    config = plan.configs[0]
    info = get_info(config)
    loaded = load_language("en", "retail", mode="voice")
    tasks = {task.id: task for task in loaded.tasks}
    sims = [
        SimulationRun(
            id=f"sim-{task_id}",
            task_id=task_id,
            trial=0,
            start_time="a",
            end_time="b",
            duration=1,
            termination_reason=TerminationReason.USER_STOP,
            reward_info=reward_info,
            language_context=info.language_tasks[task_id],
        )
        for task_id, reward_info in reward_infos.items()
    ]
    path = root / "en-retail"
    path.mkdir(parents=True, exist_ok=True)
    Results(info=info, tasks=loaded.tasks, simulations=sims).save(path, format="dir")
    trials = read_task_trials(path / "results.json", db_frame)
    return {trial.canonical_task_id: trial for trial in trials}, tasks


def _withheld_db_reward(reward=1.0):
    """The reward record left when the DB verdict is withheld (#580 shape)."""
    return RewardInfo(
        reward=reward,
        db_check=None,
        reward_basis=[RewardType.NL_ASSERTION],
        reward_breakdown={RewardType.NL_ASSERTION: 1.0 if reward else 0.0},
    )


def test_withheld_required_db_check_is_unscored(db_frame, tmp_path):
    trials, _ = _export(
        db_frame, tmp_path, {"retail-localized-0": _withheld_db_reward()}
    )
    trial = trials["0"]
    assert trial.status == TrialStatus.UNSCORED
    assert trial.reward is None


def test_withheld_db_check_with_task_basis_still_unscored(db_frame, tmp_path):
    # evaluate_simulation copies the task's reward_basis into the record,
    # so a real withheld record still lists DB there; only the breakdown
    # omits it. The breakdown, not the basis, establishes the withholding.
    reward_info = RewardInfo(
        reward=1.0,
        db_check=None,
        reward_basis=[RewardType.DB, RewardType.NL_ASSERTION],
        reward_breakdown={RewardType.NL_ASSERTION: 1.0},
    )
    trials, _ = _export(db_frame, tmp_path, {"retail-localized-0": reward_info})
    trial = trials["0"]
    assert trial.status == TrialStatus.UNSCORED
    assert trial.reward is None


def test_present_db_check_stays_scored(db_frame, tmp_path):
    reward_info = RewardInfo(
        reward=1.0,
        db_check=DBCheck(db_match=True, db_reward=1.0),
        reward_basis=[RewardType.DB, RewardType.NL_ASSERTION],
        reward_breakdown={RewardType.DB: 1.0, RewardType.NL_ASSERTION: 1.0},
    )
    trials, _ = _export(db_frame, tmp_path, {"retail-localized-0": reward_info})
    trial = trials["0"]
    assert trial.status == TrialStatus.SCORED
    assert trial.reward == 1.0


def test_withheld_db_check_with_failing_reward_stays_scored(db_frame, tmp_path):
    # The trial already failed on a judged component; the missing DB
    # verdict changes nothing about the outcome, so it stays a scored 0.
    trials, _ = _export(
        db_frame, tmp_path, {"retail-localized-0": _withheld_db_reward(0.0)}
    )
    trial = trials["0"]
    assert trial.status == TrialStatus.SCORED
    assert trial.reward == 0.0


def test_no_db_requirement_stays_scored(db_frame, tmp_path):
    trials, _ = _export(
        db_frame, tmp_path, {"retail-localized-1": _withheld_db_reward()}
    )
    trial = trials["1"]
    assert trial.status == TrialStatus.SCORED
    assert trial.reward == 1.0
