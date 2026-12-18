"""The digiself adapter's tick lifecycle on scripted DigiSelf events.

Each tick runs the shared ``_async_run_tick`` template with one scripted batch
of events, each with the offset in the tick at which it arrived, so where
agent audio is placed, what a barge-in cuts, tool calls and the transcript a
tick hands to the caller are checked exactly, whatever the machine's timing.
200 ms of the agent's 24 kHz PCM16 becomes exactly 1600 u-law bytes.
"""

import time

from tau2.data_model.message import ToolCall
from tau2.voice.audio_native.avartha_pipecat.caller_audio import CallerAudioUpsampler
from tau2.voice.audio_native.digiself.discrete_time_adapter import parse_tool_arguments

from .fake_digiself import (
    SILENCE_TICK,
    TICK_BYTES,
    ScriptedAdapter,
    audio,
    audio_done,
    created,
    done,
    error,
    finished,
    heard,
    pcm,
    played_audio,
    run_ticks,
    speech_started,
    speech_stopped,
    telephony,
    text,
    text_done,
    texts,
    tone,
    tool_call,
)

SENTENCE = "I can change that flight for you."  # 33 characters, 2.2 s at 15/s
MS = 8  # u-law bytes per millisecond


def layout(tick) -> list[tuple[int, object]]:
    return [(len(data), key) for data, key in tick.agent_audio_chunks]


# -- Where agent audio is placed -----------------------------------------------


def test_reply_starts_inside_its_tick_where_its_audio_arrived():
    batches = [
        [(120, created("r1")), (120, text("r1", SENTENCE)), (120, audio("r1", 100))],
        [(20, audio("r1", 200))],
    ]
    first, second = run_ticks(ScriptedAdapter(batches), 2)
    # 120 ms of silence, then the first 80 ms; the other 20 ms wait.
    assert layout(first) == [(120 * MS, None), (80 * MS, "r1")]
    assert first.get_played_agent_audio()[: 120 * MS] == SILENCE_TICK[: 120 * MS]
    assert first.contains_speech and first.item_ids == ["r1"]
    assert first.proportional_transcript == "I"  # 80 ms played: one character
    assert second.agent_audio_bytes == TICK_BYTES and second.item_ids == ["r1"]
    assert played_audio([first, second]) == telephony(pcm(280))


def test_audio_sent_ahead_of_playback_queues_without_gaps():
    # The server's first 100 ms come at once, the rest in real time.
    batches = [[created("r1"), text("r1", SENTENCE), audio("r1", 300)]]
    batches += [[(100, audio("r1", 200))] for _ in range(3)]
    adapter = ScriptedAdapter(batches)
    ticks = run_ticks(adapter, 4)
    assert all(key == "r1" for t in ticks for _, key in t.agent_audio_chunks)
    assert [t.agent_audio_bytes for t in ticks] == [TICK_BYTES] * 4
    assert played_audio(ticks) == telephony(pcm(900))[: 4 * TICK_BYTES]
    assert sum(len(data) for data, _ in adapter._buffered_agent_audio) == 100 * MS
    assert texts(ticks) == ["I c", "an ", "cha", "nge"]


def test_pause_in_the_stream_is_kept_and_stays_in_the_utterance():
    batches = [
        [created("r1"), text("r1", SENTENCE), audio("r1", 200)],
        [],  # the reply is not over: a pause
        [(100, audio("r1", 100))],
        finished("r1", SENTENCE),
    ]
    ticks = run_ticks(ScriptedAdapter(batches), 4)
    pause = ticks[1]
    assert pause.agent_audio_bytes == 0 and not pause.contains_speech
    assert pause.get_played_agent_audio() == SILENCE_TICK
    assert pause.item_ids == ["r1"]  # the pause belongs to the reply
    assert layout(ticks[2]) == [(100 * MS, None), (100 * MS, "r1")]
    assert texts(ticks) == ["I c", "", "a", SENTENCE[4:]]
    assert ticks[3].item_ids == ["r1"] and ticks[3].agent_audio_bytes == 0


def test_a_gap_shorter_than_the_jitter_tolerance_is_not_a_pause():
    late = [created("r1"), audio("r1", 100), (120, audio("r1", 80))]
    paused = [created("r2"), audio("r2", 100), (140, audio("r2", 60))]
    first, second = run_ticks(ScriptedAdapter([late, paused]), 2)
    assert layout(first) == [(100 * MS, "r1"), (80 * MS, "r1")]
    assert layout(second) == [(100 * MS, "r2"), (40 * MS, None), (60 * MS, "r2")]


def test_audio_that_arrived_during_a_stall_is_played_in_order_and_whole():
    # The orchestrator was blocked while the server spoke a whole second.
    speech = tone(1000)
    pieces = [speech[i : i + 4800] for i in range(0, len(speech), 4800)]
    batch = [created("r1"), text("r1", SENTENCE)]
    batch += [audio("r1", piece) for piece in pieces] + finished("r1", SENTENCE)
    adapter = ScriptedAdapter([batch])
    ticks = run_ticks(adapter, 6)
    assert [t.agent_audio_bytes for t in ticks] == [TICK_BYTES] * 5 + [0]
    assert played_audio(ticks) == telephony(speech)
    assert adapter.transport_stats()["max_queued_s"] == 0.8
    assert adapter._buffered_agent_audio == []
    # The text keeps to the audio played, and ends with it.
    assert texts(ticks) == ["I c", "an ", "cha", "nge", SENTENCE[12:], ""]


def test_a_queue_left_by_a_stall_is_gone_after_the_agents_next_pause():
    # 600 ms of r1 arrive at once and take three ticks to play. r2 arrives
    # in the fourth: the queue is gone by then, and r2 is not delayed.
    batches = [
        [created("r1"), text("r1", "One moment."), audio("r1", 600)]
        + finished("r1", "One moment."),
        [],
        [],
        [created("r2"), text("r2", "Sure."), audio("r2", 200)],
    ]
    ticks = run_ticks(ScriptedAdapter(batches), 4)
    assert [t.item_ids for t in ticks] == [["r1"], ["r1"], ["r1"], ["r2"]]
    assert layout(ticks[3]) == [(TICK_BYTES, "r2")]  # from the tick's start


def test_agent_audio_deltas_split_inside_a_sample_are_put_together():
    whole = pcm(200, amplitude=1234)
    pieces = [whole[:3], whole[3:8], whole[8:4001], whole[4001:]]
    batch = [created("r1")] + [audio("r1", piece) for piece in pieces]
    (tick,) = run_ticks(ScriptedAdapter([batch]), 1)
    assert played_audio([tick]) == telephony(whole)


def test_a_tick_is_speech_only_if_the_audio_it_played_is_not_silence():
    quiet = [created("r1"), audio("r1", pcm(200, amplitude=0))]
    loud = [audio("r1", pcm(200, amplitude=1000))]
    first, second, third = run_ticks(ScriptedAdapter([quiet, loud]), 3)
    assert first.agent_audio_bytes == TICK_BYTES and first.contains_speech is False
    assert second.contains_speech is True
    assert third.agent_audio_bytes == 0 and third.contains_speech is False


# -- Barge-in ------------------------------------------------------------------


def test_barge_in_cuts_the_queued_audio_where_the_signal_arrived():
    speech = tone(700)
    part = [speech[: 300 * 48], speech[300 * 48 : 500 * 48], speech[500 * 48 :]]
    batches = [
        [created("r1"), text("r1", SENTENCE), audio("r1", part[0])],
        [(100, audio("r1", part[1])), (200, speech_started())],
        [audio("r1", part[2])] + finished("r1", "I can change", "cancelled"),
        [created("r2"), text("r2", "Sure."), audio("r2", 200)]
        + finished("r2", "Sure."),
    ]
    adapter = ScriptedAdapter(batches)
    ticks = run_ticks(adapter, 4)
    cut = ticks[1]
    assert cut.was_truncated and cut.vad_events == ["speech_started", "interrupted"]
    assert cut.agent_audio_bytes == TICK_BYTES and cut.contains_speech
    assert cut.truncated_audio_bytes == 100 * MS  # what was sent ahead
    assert cut.skip_item_id == "r1"
    assert adapter._buffered_agent_audio == []
    # The rest of the reply still arrives: counted, never played.
    stale = ticks[2]
    assert not stale.was_truncated and stale.vad_events == []
    assert stale.agent_audio_bytes == 0 and stale.truncated_audio_bytes == 200 * MS
    # The caller is shown what the server says was spoken, no more.
    assert texts(ticks[:3]) == ["I c", "an ", "change"]
    assert stale.item_ids == ["r1"]
    assert adapter._utterance_transcripts["r1"].truncated
    assert ticks[3].item_ids == ["r2"] and ticks[3].proportional_transcript == "Sure."
    assert played_audio(ticks[:3]) == telephony(speech)[: 400 * MS]


def test_barge_in_mid_tick_plays_only_what_came_before_it():
    batches = [
        [created("r1"), text("r1", SENTENCE), audio("r1", 300)],
        [(50, speech_started()), (100, audio("r1", 200))],
    ]
    ticks = run_ticks(ScriptedAdapter(batches), 3)
    cut = ticks[1]
    assert layout(cut) == [(50 * MS, "r1")]
    assert cut.was_truncated and cut.truncated_audio_bytes == 250 * MS
    assert cut.get_played_agent_audio()[50 * MS :] == SILENCE_TICK[50 * MS :]
    assert ticks[2].agent_audio_bytes == 0


def test_caller_speech_while_the_agent_is_silent_cuts_nothing():
    batches = [
        [speech_started(1200)],
        [created("r1"), text("r1", SENTENCE), audio("r1", 200)],
        [speech_stopped(2400), heard("hello")],
    ]
    ticks = run_ticks(ScriptedAdapter(batches), 3)
    assert [t.vad_events for t in ticks] == [["speech_started"], [], ["speech_stopped"]]
    assert not any(t.was_truncated for t in ticks)
    assert ticks[1].agent_audio_bytes == TICK_BYTES
    assert all(t.has_provider_activity for t in ticks)


def test_caller_speech_after_the_reply_ended_inside_the_tick_cuts_nothing():
    batch = [created("r1"), text("r1", "Done."), audio("r1", 100)]
    batch += finished("r1", "Done.") + [(150, speech_started())]
    (tick,) = run_ticks(ScriptedAdapter([batch]), 1)
    assert tick.vad_events == ["speech_started"] and not tick.was_truncated
    assert layout(tick) == [(100 * MS, "r1")] and tick.truncated_audio_bytes == 0
    assert tick.proportional_transcript == "Done."


def test_caller_speech_cuts_a_finished_reply_still_queued_after_a_stall():
    # The server had sent the whole reply and counted it as spoken. Its
    # speech_started then only marks the caller's turn, but for the caller the
    # agent is still talking: the queue is cut, and its text is never shown.
    batch = [created("r1"), text("r1", SENTENCE), audio("r1", 1000)]
    batches = [batch + finished("r1", SENTENCE), [(100, speech_started())], []]
    adapter = ScriptedAdapter(batches)
    ticks = run_ticks(adapter, 3)
    cut = ticks[1]
    assert cut.was_truncated and cut.vad_events == ["speech_started", "interrupted"]
    assert layout(cut) == [(100 * MS, "r1")]
    assert cut.truncated_audio_bytes == 700 * MS
    assert texts(ticks) == ["I c", "a", ""]
    tracker = adapter._utterance_transcripts["r1"]
    assert tracker.truncated and not tracker.has_spoken_tail
    assert ticks[2].agent_audio_bytes == 0 and adapter._buffered_agent_audio == []


def test_caller_speech_in_the_last_100ms_of_a_finished_reply_keeps_its_text():
    # No stall: only what the server sent ahead of playback is still queued
    # when the caller speaks. The cut loses no word, so the text is shown whole.
    batch = [created("r1"), text("r1", "Done."), audio("r1", 300)]
    batches = [batch + finished("r1", "Done."), [(50, speech_started())]]
    adapter = ScriptedAdapter(batches)
    first, second = run_ticks(adapter, 2)
    assert second.was_truncated and second.truncated_audio_bytes == 50 * MS
    assert layout(second) == [(50 * MS, "r1")]
    assert texts([first, second]) == ["Don", "e."]


def test_cancelled_reply_drops_its_queued_audio_and_spares_the_next_reply():
    batches = [
        [created("r1"), text("r1", "One moment."), audio("r1", 400)],
        [(50, event) for event in finished("r1", "One", "cancelled")]
        + [
            (60, created("r2")),
            (60, text("r2", "Sure thing.")),
            (60, audio("r2", 400)),
        ],
    ]
    adapter = ScriptedAdapter(batches)
    ticks = run_ticks(adapter, 4)
    cut = ticks[1]
    assert cut.was_truncated and cut.vad_events == ["interrupted"]
    assert cut.truncated_audio_bytes == 150 * MS
    assert layout(cut) == [(50 * MS, "r1"), (150 * MS, "r2")]
    # r2 began in the tick of the cut; none of it is lost.
    r2 = b"".join(d for t in ticks for d, key in t.agent_audio_chunks if key == "r2")
    assert r2 == telephony(pcm(400))
    assert [t.agent_audio_bytes for t in ticks[2:]] == [TICK_BYTES, 50 * MS]
    assert not ticks[2].was_truncated
    assert "".join(texts(ticks[:1])) == "One"


def test_reply_taken_back_before_any_audio_leaves_no_trace():
    batch = [created("r1"), text("r1", "Let me"), text_done("r1", "")]
    batch += [audio_done("r1"), done("r1", "cancelled")]
    ticks = run_ticks(ScriptedAdapter([batch]), 2)
    for tick in ticks:
        assert not tick.was_truncated and tick.vad_events == []
        assert tick.agent_audio_chunks == [] and tick.proportional_transcript == ""


# -- Tools ---------------------------------------------------------------------


def test_tool_call_is_dispatched_once_and_its_result_returned_next_tick():
    args = '{"order_id": "#W123"}'
    call = tool_call("r1", "call_1", "get_order_status", args)
    batches = [[created("r1")] + call + [done("r1")], [call[2]], []]
    adapter = ScriptedAdapter(batches)
    first = run_ticks(adapter, 1)[0]
    assert first.tool_calls == [
        ToolCall(id="call_1", name="get_order_status", arguments={"order_id": "#W123"})
    ]
    adapter.send_tool_result("call_1", "shipped", request_response=True)
    again = run_ticks(adapter, 1)[0]
    assert again.tool_calls == []  # the same call reported again
    assert adapter.provider.sent == [([("call_1", "shipped")], True)]
    # A batch of results goes back together, with one request to continue.
    adapter.send_tool_result("call_2", "a", request_response=False)
    adapter.send_tool_result("call_3", "b", request_response=True)
    run_ticks(adapter, 1)
    assert adapter.provider.sent[1:] == [([("call_2", "a"), ("call_3", "b")], True)]
    run_ticks(adapter, 1)
    assert len(adapter.provider.sent) == 2  # nothing pending, nothing sent


def test_reply_that_speaks_and_then_calls_a_tool():
    said = "Let me check that."
    batches = [
        [created("r1"), text("r1", said), audio("r1", 300)],
        [(100, audio("r1", 300))]
        + [(150, e) for e in [text_done("r1", said), audio_done("r1")]]
        + [(150, e) for e in tool_call("r1", "call_1", "get_order_status", "{}")]
        + [(150, done("r1"))],
    ]
    ticks = run_ticks(ScriptedAdapter(batches), 4)
    # The call goes out when it arrives; the reply's audio plays on.
    assert [len(t.tool_calls) for t in ticks] == [0, 1, 0, 0]
    assert [t.agent_audio_bytes for t in ticks] == [TICK_BYTES] * 3 + [0]
    assert not any(t.was_truncated for t in ticks)
    assert "".join(texts(ticks)) == said


def test_tool_arguments_that_are_not_a_json_object_become_empty():
    assert parse_tool_arguments('{"a": 1}') == {"a": 1}
    assert parse_tool_arguments({"a": 1}) == {"a": 1}
    for bad in (None, "", "not json", "[1, 2]", '"text"', 7):
        assert parse_tool_arguments(bad) == {}


def test_a_tool_call_without_an_id_or_a_name_is_not_dispatched():
    nameless = tool_call("r1", "call_1", "", "{}")[1]
    idless = tool_call("r1", "", "get_order_status", "{}")[1]
    (tick,) = run_ticks(ScriptedAdapter([[created("r1"), nameless, idless]]), 1)
    assert tick.tool_calls == []


# -- Other events, usage, caller audio -----------------------------------------


def test_an_error_event_does_not_end_the_call():
    batch = [error("unknown_event", "input_audio_buffer.commit is ignored")]
    batch += [created("r1"), text("r1", "Hi."), audio("r1", 200)]
    (tick,) = run_ticks(ScriptedAdapter([batch]), 1)
    assert tick.agent_audio_bytes == TICK_BYTES and len(tick.events) == 4


def test_the_provider_records_no_usage():
    adapter = ScriptedAdapter([[created("r1"), audio("r1", 200), done("r1")]])
    (tick,) = run_ticks(adapter, 1)
    assert tick.usage_records == [] and adapter.get_usage_records() == []


def test_caller_audio_is_queued_as_16khz_pcm16_behind_a_cushion():
    adapter = ScriptedAdapter()
    caller = bytes(range(256)) * 6 + bytes(64)  # 200 ms of u-law
    run_ticks(adapter, 2, user_audio=caller)
    expected = CallerAudioUpsampler(16000)
    queued = bytes(adapter._send_buf)
    # 60 ms of silence once, then every tick's audio, 6400 bytes each.
    assert queued[:1920] == bytes(1920)
    assert queued[1920:] == expected.convert_input(caller) + expected.convert_input(
        caller
    )
    assert len(queued) == 1920 + 2 * 6400


def test_a_stall_refills_the_send_cushion():
    adapter = ScriptedAdapter()
    run_ticks(adapter, 2)
    del adapter._send_buf[:]  # the send clock drained the queue meanwhile
    time.sleep(0.1)  # the orchestrator comes back later than the cushion
    run_ticks(adapter, 2)
    # The grid restarted: 60 ms of silence again, once, then the two ticks.
    assert adapter.transport_stats()["stalls"] == 1
    assert bytes(adapter._send_buf[:1920]) == bytes(1920)
    assert len(adapter._send_buf) == 1920 + 2 * 6400
