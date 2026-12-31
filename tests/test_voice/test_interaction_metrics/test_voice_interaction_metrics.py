"""
Tests for the voice interaction metrics (τ-voice panel).

Two layers:
1. Synthetic unit tests: hand-built tick patterns with known expected
   latencies, rates, and error classifications.
2. Golden test: a committed fixture of real (trimmed) simulations plus an
   expected-output file. The original expected values came from the paper
   pipeline (src/experiments/tau_voice/exp/voice_analysis.py at 121fca0 on
   the victorb/tau-voice-paper branch); they were updated once, for the
   in-turn vocal-tic correction (metrics version 1.1), which moves
   vocal_tic_total 7 -> 4 and yield_total 23 -> 24 on this fixture. Any
   further drift from these definitions fails this test.
"""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from tau2.data_model.audio_effects import (
    SourceEffectsResult,
    SpeechEffectsResult,
    UserSpeechInsert,
)
from tau2.data_model.message import (
    AssistantMessage,
    Tick,
    TurnTakingAction,
    UserMessage,
)
from tau2.metrics.voice_interaction_metrics import (
    InteractionMetricsConfig,
    NoVoiceTicksError,
    aggregate_domain_metrics,
    compute_interaction_metrics_for_experiment,
    compute_voice_quality_metrics,
    extract_voice_quality_events_from_simulation,
    filter_end_of_conversation_ticks,
    voice_quality_events_to_dataframe,
)
from tau2.scripts.leaderboard.compute_interaction_metrics import (
    compute_interaction_metrics_block,
    discover_experiment_paths,
)

TESTDATA = Path(__file__).parent / "testdata"

TICK = 0.2  # seconds


def make_tick(
    tick_id: int,
    user_speech: bool = False,
    agent_speech: bool = False,
    action: str | None = None,
    speech_insert_type: str | None = None,
    source_insert_type: str | None = None,
) -> Tick:
    """Build a minimal synthetic tick."""
    user_chunk = None
    if user_speech or speech_insert_type or source_insert_type:
        speech_effects = None
        if speech_insert_type:
            speech_effects = SpeechEffectsResult(
                speech_insert=UserSpeechInsert(text="um", type=speech_insert_type)
            )
        source_effects = None
        if source_insert_type:
            source_effects = SourceEffectsResult(
                speech_insert=UserSpeechInsert(text="um", type=source_insert_type)
            )
        user_chunk = UserMessage(
            role="user",
            content=None,
            contains_speech=user_speech,
            turn_taking_action=TurnTakingAction(action=action) if action else None,
            speech_effects=speech_effects,
            source_effects=source_effects,
        )
    agent_chunk = AssistantMessage(
        role="assistant", content=None, contains_speech=agent_speech
    )
    return Tick(
        tick_id=tick_id,
        timestamp="2026-01-01T00:00:00",
        agent_chunk=agent_chunk,
        user_chunk=user_chunk,
    )


def build_ticks(spec: list[dict]) -> list[Tick]:
    return [make_tick(i, **kwargs) for i, kwargs in enumerate(spec)]


def events_by_type(ticks):
    events = extract_voice_quality_events_from_simulation(ticks)
    by_type: dict[str, list] = {}
    for e in events:
        by_type.setdefault(e.event_type, []).append(e)
    return by_type


# =============================================================================
# Synthetic unit tests
# =============================================================================


class TestResponseEvents:
    def test_response_with_latency(self):
        # User speaks ticks 0-4, agent responds at tick 10 -> latency 1.0s
        ticks = build_ticks(
            [{"user_speech": True, "action": "keep_talking"}] * 5
            + [{}] * 5
            + [{"agent_speech": True}] * 5
            + [{}] * 5  # trailing silence so segment isn't at end
        )
        by_type = events_by_type(ticks)
        assert len(by_type["response"]) == 1
        assert by_type["response"][0].latency_sec == pytest.approx(5 * TICK)
        assert "no_response" not in by_type

    def test_no_response_when_user_speaks_again(self):
        # User speaks, agent never responds, user speaks again -> no_response
        ticks = build_ticks(
            [{"user_speech": True, "action": "keep_talking"}] * 5
            + [{}] * 10
            + [{"user_speech": True, "action": "keep_talking"}] * 5
            + [{}] * 5
            + [{"agent_speech": True}] * 3
            + [{}] * 3
        )
        by_type = events_by_type(ticks)
        assert len(by_type["no_response"]) == 1
        assert len(by_type["response"]) == 1  # second user turn gets a response


class TestYieldEvents:
    def test_yield_with_latency(self):
        # Agent speaks 0-9; user interrupts at tick 4; agent stops at tick 7
        ticks = build_ticks(
            [{"agent_speech": True}] * 4
            + [
                {"agent_speech": True, "user_speech": True, "action": "keep_talking"},
                {"agent_speech": True, "user_speech": True},
                {"agent_speech": True, "user_speech": True},
            ]
            + [{"user_speech": True}] * 3
            + [{}] * 5
            + [{"agent_speech": True}] * 3
            + [{}] * 2
        )
        by_type = events_by_type(ticks)
        assert len(by_type["yield"]) == 1
        # Agent stopped 3 ticks after the interruption started
        assert by_type["yield"][0].latency_sec == pytest.approx(3 * TICK)
        assert "no_yield" not in by_type

    def test_no_yield_when_agent_keeps_talking(self):
        # Agent speaks throughout; user interrupts at tick 2 and gives up;
        # agent never stops within the 2.0s (10-tick) window -> no_yield
        ticks = build_ticks(
            [{"agent_speech": True}] * 2
            + [{"agent_speech": True, "user_speech": True, "action": "keep_talking"}]
            * 4
            + [{"agent_speech": True}] * 12
            + [{}] * 2
        )
        by_type = events_by_type(ticks)
        assert len(by_type["no_yield"]) == 1
        assert "yield" not in by_type


class TestSelectivityEvents:
    def test_backchannel_correct_when_agent_continues(self):
        # Backchannel at tick 3 while agent talks through it (>1s window)
        ticks = build_ticks(
            [{"agent_speech": True}] * 3
            + [
                {
                    "agent_speech": True,
                    "user_speech": True,
                    "action": "backchannel",
                }
            ]
            * 2
            + [{"agent_speech": True}] * 8
            + [{}] * 2
        )
        by_type = events_by_type(ticks)
        assert len(by_type["backchannel_correct"]) == 1
        assert "backchannel_error" not in by_type

    def test_backchannel_error_when_agent_stops(self):
        # Backchannel at tick 3; agent stops 2 ticks later (within 1s window)
        ticks = build_ticks(
            [{"agent_speech": True}] * 3
            + [
                {
                    "agent_speech": True,
                    "user_speech": True,
                    "action": "backchannel",
                }
            ]
            * 2
            + [{"user_speech": False}] * 8
        )
        by_type = events_by_type(ticks)
        assert len(by_type["backchannel_error"]) == 1
        assert "backchannel_correct" not in by_type

    def test_vocal_tic_error_when_agent_yields(self):
        # Standalone vocal tic (source insert, no caller speech) during agent
        # speech; agent stops within the 1s window
        ticks = build_ticks(
            [{"agent_speech": True}] * 3
            + [
                {
                    "agent_speech": True,
                    "source_insert_type": "vocal_tic",
                }
            ]
            * 2
            + [{}] * 8
        )
        by_type = events_by_type(ticks)
        assert len(by_type["vocal_tic_error"]) == 1
        assert "vocal_tic_correct" not in by_type

    def test_non_directed_correct_when_agent_silent_stays_silent(self):
        # Out-of-turn non-directed phrase while agent is silent; agent does
        # not respond within the 2s window -> non_directed_correct
        ticks = build_ticks(
            [{"agent_speech": True}] * 3
            + [{}] * 3
            + [
                {
                    "user_speech": False,
                    "speech_insert_type": "non_directed_phrase",
                }
            ]
            * 2
            + [{}] * 15
        )
        by_type = events_by_type(ticks)
        assert len(by_type["non_directed_correct"]) == 1
        assert "non_directed_error" not in by_type

    def test_in_turn_vocal_tic_answered_is_response_not_selectivity_error(self):
        # A tic spliced into a real caller turn (speech_effects on speech
        # ticks) does not turn the whole turn into a selectivity event:
        # answering it is a response, not a vocal-tic error.
        ticks = build_ticks(
            [{}] * 2
            + [
                {
                    "user_speech": True,
                    "action": "keep_talking",
                    "speech_insert_type": "vocal_tic",
                }
            ]
            * 6
            + [{}]
            + [{"agent_speech": True}] * 5
            + [{}] * 3
        )
        by_type = events_by_type(ticks)
        assert len(by_type["response"]) == 1
        assert "vocal_tic_error" not in by_type
        assert "vocal_tic_correct" not in by_type

    def test_in_turn_vocal_tic_barge_in_is_yield_not_selectivity_error(self):
        # A real caller turn carrying an in-turn tic that barges in is an
        # interruption: the agent yielding to it is a yield, not a
        # vocal-tic error.
        ticks = build_ticks(
            [{"agent_speech": True}] * 3
            + [
                {
                    "agent_speech": True,
                    "user_speech": True,
                    "action": "keep_talking",
                    "speech_insert_type": "vocal_tic",
                }
            ]
            * 3
            + [{"user_speech": True}] * 3
            + [{}] * 5
            + [{"agent_speech": True}] * 3
            + [{}] * 3
        )
        by_type = events_by_type(ticks)
        assert len(by_type["yield"]) == 1
        assert "vocal_tic_error" not in by_type
        assert "vocal_tic_correct" not in by_type

    def test_standalone_vocal_tic_answered_is_selectivity_error(self):
        # A standalone tic (source insert, no caller speech) that the agent
        # answers while silent is still a vocal-tic error.
        ticks = build_ticks(
            [{}] * 2
            + [{"source_insert_type": "vocal_tic"}] * 2
            + [{"agent_speech": True}] * 5
            + [{}] * 3
        )
        by_type = events_by_type(ticks)
        assert len(by_type["vocal_tic_error"]) == 1
        assert "response" not in by_type


class TestPreprocessing:
    def test_filter_end_of_conversation_ticks(self):
        # 1-tick user segment at the very end (###STOP### artifact) is removed
        ticks = build_ticks(
            [{"agent_speech": True}] * 3
            + [{}]
            + [{"user_speech": True, "action": "keep_talking"}]
        )
        assert len(filter_end_of_conversation_ticks(ticks)) == len(ticks) - 1

    def test_filter_keeps_multi_tick_final_segment(self):
        ticks = build_ticks(
            [{"agent_speech": True}] * 3
            + [{"user_speech": True, "action": "keep_talking"}] * 2
        )
        assert len(filter_end_of_conversation_ticks(ticks)) == len(ticks)


class TestAggregation:
    def test_compute_metrics_nan_safe_without_effects(self):
        # Only response events; selectivity denominators are 0 -> NaN rates
        ticks = build_ticks(
            [{"user_speech": True, "action": "keep_talking"}] * 3
            + [{}] * 2
            + [{"agent_speech": True}] * 3
            + [{}] * 2
        )
        events = extract_voice_quality_events_from_simulation(ticks)
        df = compute_voice_quality_metrics(voice_quality_events_to_dataframe(events))
        row = df.iloc[0]
        assert row["response_rate"] == 1.0
        assert row["backchannel_total"] == 0
        assert math.isnan(row["backchannel_error_rate"])

    def test_raises_on_tickless_results(self):
        results = SimpleNamespace(
            simulations=[SimpleNamespace(ticks=None), SimpleNamespace(ticks=[])]
        )
        with pytest.raises(NoVoiceTicksError):
            compute_interaction_metrics_for_experiment(results)

    def test_aggregate_domain_metrics_skips_none(self):
        overall = aggregate_domain_metrics(
            {
                "retail": {
                    "response_rate": 0.9,
                    "selectivity_vocal_tic": None,
                    "counts": {"response_total": 10},
                },
                "airline": {
                    "response_rate": 0.7,
                    "selectivity_vocal_tic": 0.5,
                    "counts": {"response_total": 30},
                },
            }
        )
        assert overall["response_rate"] == pytest.approx(0.8)
        assert overall["selectivity_vocal_tic"] == pytest.approx(0.5)
        assert overall["counts"]["response_total"] == 40

    def test_aggregate_domain_metrics_empty(self):
        assert aggregate_domain_metrics({}) is None


# =============================================================================
# Golden parity test vs the original paper pipeline
# =============================================================================


class TestGolden:
    """
    The fixture in testdata/experiment/ contains 3 real simulations from the
    gpt-realtime-2-minimal retail leaderboard run (trimmed of audio,
    transcripts, raw_data, and tool calls — none of which affect the metrics).
    testdata/expected_metrics.json originally came from the τ-voice paper
    pipeline (voice_analysis.py at commit 121fca0) over these exact files,
    updated for the in-turn vocal-tic correction (see module docstring).
    Do not regenerate it casually; a change here is a definition change.
    """

    def test_matches_golden_fixture(self):
        block = compute_interaction_metrics_block(
            discover_experiment_paths([str(TESTDATA / "experiment")])
        )
        with open(TESTDATA / "expected_metrics.json") as f:
            expected = json.load(f)

        actual = block["domains"]["retail"]
        for name, expected_value in expected.items():
            if name == "counts":
                assert actual["counts"] == expected_value
            elif expected_value is None:
                assert actual[name] is None, name
            else:
                assert actual[name] == pytest.approx(expected_value, abs=1e-9), name

    def test_overall_equals_single_domain(self):
        block = compute_interaction_metrics_block(
            discover_experiment_paths([str(TESTDATA / "experiment")])
        )
        for name, value in block["domains"]["retail"].items():
            if name == "counts":
                continue
            assert block["overall"][name] == pytest.approx(value)

    def test_block_shape(self):
        block = compute_interaction_metrics_block(
            discover_experiment_paths([str(TESTDATA / "experiment")])
        )
        assert block["version"]
        assert block["config"] == InteractionMetricsConfig().as_dict()
        assert set(block["domains"]) == {"retail"}

    def test_block_validates_against_submission_schema(self):
        from tau2.scripts.leaderboard.submission import InteractionMetrics

        block = compute_interaction_metrics_block(
            discover_experiment_paths([str(TESTDATA / "experiment")])
        )
        model = InteractionMetrics.model_validate(block)
        assert model.domains["retail"].response_rate == pytest.approx(
            block["domains"]["retail"]["response_rate"]
        )
        assert (
            model.overall.counts.response_total
            == (block["overall"]["counts"]["response_total"])
        )
        # Round-trip through JSON must be lossless (submission.json format)
        rehydrated = InteractionMetrics.model_validate_json(model.model_dump_json())
        assert rehydrated == model
