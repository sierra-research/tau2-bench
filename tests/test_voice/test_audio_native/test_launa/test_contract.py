"""CPU-only native adapter contract tests; no model calls or paid services."""

import asyncio
import base64
import json
import unittest
from unittest.mock import AsyncMock, patch

import websockets

from tau2.config import TELEPHONY_ULAW_SILENCE
from tau2.environment.tool import Tool
from tau2.voice.audio_native.audio_converter import StreamingTelephonyConverter
from tau2.voice.audio_native.launa import (
    DiscreteTimeLaunaAdapter,
    LaunaRealtimeWSProvider,
)
from tau2.voice.audio_native.launa.config import validate_endpoint
from tau2.voice.audio_native.launa.provider import _NoRedirectConnect
from tau2.voice.audio_native.openai.events import (
    AudioDeltaEvent,
    AudioDoneEvent,
    AudioTranscriptDeltaEvent,
    AudioTranscriptDoneEvent,
    FunctionCallArgumentsDoneEvent,
    OutputItemDoneEvent,
    ResponseCancelledEvent,
    SpeechStartedEvent,
)
from tau2.voice.audio_native.tick_result import TickResult


def lookup(ids: list[str]) -> str:
    """Read records.

    Args:
        ids: Stable IDs returned previously.
    """
    return json.dumps(ids)


class LaunaTestCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.received = []
        self.headers = []
        self.connections = []

        async def handler(ws):
            self.headers.append(ws.request.headers.get("Authorization"))
            self.connections.append(ws)
            async for raw in ws:
                message = json.loads(raw)
                self.received.append(message)
                if message["type"] == "session.update":
                    await ws.send(json.dumps({"type": "latency.ping", "id": "init"}))
                elif message == {"type": "latency.pong", "id": "init"}:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "session.created",
                                "session": {"id": "session-local"},
                            }
                        )
                    )

        self.server = await websockets.serve(handler, "127.0.0.1", 0)
        self.url = "ws://127.0.0.1:%s/ws" % self.server.sockets[0].getsockname()[1]
        self.provider = LaunaRealtimeWSProvider(
            endpoint=self.url, api_key="test-token", allow_insecure_local=True
        )
        with patch(
            "tau2.voice.audio_native.launa.provider._NoRedirectConnect",
            wraps=_NoRedirectConnect,
        ) as connect:
            await self.provider.connect()
            self.application_headers = connect.call_args.kwargs["additional_headers"]
        self.tools = [Tool(lookup)]
        await self.provider.configure_session(
            "POLICY\n  exact whitespace\n", self.tools, None
        )

    async def asyncTearDown(self):
        await self.provider.disconnect()
        self.server.close()
        await self.server.wait_closed()


class TestProviderConfiguration(LaunaTestCase):
    async def test_handshake_and_schema(self):
        self.assertEqual(self.headers, ["Bearer test-token"])
        self.assertEqual(
            self.application_headers, {"Authorization": "Bearer test-token"}
        )
        expected_tools = [
            {k: t[k] for k in ("name", "description", "parameters")}
            for t in self.provider._format_tools_for_api(self.tools)
        ]
        self.assertEqual(
            self.received[0],
            {
                "type": "session.update",
                "instructions": "POLICY\n  exact whitespace\n",
                "tools": expected_tools,
                "audio": {"input": {"type": "audio/pcm", "sample_rate_hz": 24000}},
            },
        )
        self.assertEqual(self.received[1], {"type": "latency.pong", "id": "init"})
        self.assertEqual(self.provider.session_id, "session-local")


class TestProviderConnection(LaunaTestCase):
    async def test_unexpected_close_is_error(self):
        stream = self.provider.receive_events()
        pending = asyncio.create_task(anext(stream))
        await self.connections[0].close()
        try:
            with self.assertRaises(RuntimeError):
                await pending
        finally:
            await stream.aclose()

    async def test_redirect_does_not_forward_credentials(self):
        def redirect(connection, request):
            response = connection.respond(302, "Moved")
            response.headers["Location"] = self.url
            return response

        async def unused_handler(ws):
            self.fail("Redirect must not open a socket")

        async with websockets.serve(
            unused_handler, "127.0.0.1", 0, process_request=redirect
        ) as server:
            url = "ws://127.0.0.1:%s/ws" % server.sockets[0].getsockname()[1]
            with self.assertRaises(websockets.InvalidStatus):
                await _NoRedirectConnect(
                    url, additional_headers={"Authorization": "Bearer secret"}
                )
        self.assertEqual(self.headers, ["Bearer test-token"])


class TestProviderAudioSend(LaunaTestCase):
    async def test_input_resampling_state_survives_interrupt(self):
        first = DiscreteTimeLaunaAdapter(100, provider=self.provider)
        control = DiscreteTimeLaunaAdapter(100, provider=self.provider)
        audio = bytes(range(256)) * 4
        self.assertEqual(
            first._converter.convert_input(audio),
            control._converter.convert_input(audio),
        )
        result = TickResult(
            tick_number=1,
            audio_sent_bytes=0,
            audio_sent_duration_ms=0,
            bytes_per_tick=first.bytes_per_tick,
        )
        await first._process_event(
            result,
            SpeechStartedEvent(type="input_audio_buffer.speech_started", item_id="u"),
        )
        await first._process_event(
            result, ResponseCancelledEvent(type="response.cancelled")
        )
        self.assertEqual(
            first._converter.convert_input(audio),
            control._converter.convert_input(audio),
        )


class TestProviderAudioReceive(LaunaTestCase):
    @staticmethod
    def audio(item_id, pcm=b"\x10\x20" * 4800):
        return AudioDeltaEvent(
            type="response.output_audio.delta",
            item_id=item_id,
            delta=base64.b64encode(pcm).decode(),
        )

    async def run_event_ticks(self, batches, tick_ms=50):
        adapter = DiscreteTimeLaunaAdapter(
            tick_ms, provider=self.provider, send_audio_instant=True
        )
        silence = TELEPHONY_ULAW_SILENCE * adapter.bytes_per_tick
        results = []
        with (
            patch.object(self.provider, "send_audio", new_callable=AsyncMock),
            patch.object(
                self.provider,
                "receive_events_for_duration",
                new=AsyncMock(side_effect=batches),
            ),
        ):
            for tick in range(len(batches)):
                results.append(await adapter._async_run_tick(silence, tick))
        return adapter, results

    async def test_cancellation_alone_stops_buffered_playback_and_late_audio(self):
        new_pcm = b"\x20\x30" * 4800
        adapter, ticks = await self.run_event_ticks(
            [
                [
                    self.audio("old"),
                    AudioTranscriptDoneEvent(
                        type="response.output_audio_transcript.done",
                        item_id="old",
                        transcript="The cancelled response must not keep playing.",
                    ),
                ],
                [ResponseCancelledEvent(type="response.cancelled")],
                [self.audio("old")],
                [self.audio("new", new_pcm), self.audio("old")],
                [],
            ]
        )
        self.assertNotEqual(
            ticks[0].get_played_agent_audio(), TELEPHONY_ULAW_SILENCE * 400
        )
        for tick in ticks[1:3]:
            self.assertEqual(
                tick.get_played_agent_audio(), TELEPHONY_ULAW_SILENCE * 400
            )
            self.assertEqual(tick.agent_audio_bytes, 0)
            self.assertEqual(tick.proportional_transcript, "")
        self.assertTrue(ticks[1].was_truncated)
        self.assertGreater(ticks[1].truncated_audio_bytes, 0)
        expected = StreamingTelephonyConverter(
            input_sample_rate=24000, output_sample_rate=24000
        ).convert_output(new_pcm)
        self.assertEqual(ticks[3].get_played_agent_audio(), expected[:400])
        self.assertEqual(ticks[4].get_played_agent_audio(), expected[400:800])
        self.assertTrue(all(item == "new" for _, item in adapter._buffered_agent_audio))

    async def test_both_interruption_event_orders_stop_playback(self):
        speech = SpeechStartedEvent(
            type="input_audio_buffer.speech_started", item_id="u"
        )
        cancel = ResponseCancelledEvent(type="response.cancelled")
        for events in ([speech, cancel], [cancel, speech], [cancel, cancel]):
            with self.subTest(events=[event.type for event in events]):
                adapter, ticks = await self.run_event_ticks(
                    [[self.audio("old")], events, [self.audio("old")], []]
                )
                for tick in ticks[1:]:
                    self.assertEqual(
                        tick.get_played_agent_audio(), TELEPHONY_ULAW_SILENCE * 400
                    )
                self.assertEqual(adapter._buffered_agent_audio, [])

    async def test_speech_after_cancel_cuts_only_the_new_audio(self):
        cancel = ResponseCancelledEvent(type="response.cancelled")
        text = AudioTranscriptDoneEvent(
            type="response.output_audio_transcript.done",
            item_id="new",
            transcript="ABCDEFGH",
        )
        for onset, expected in ((50, ""), (75, "A")):
            with self.subTest(onset=onset):
                speech = SpeechStartedEvent(
                    type="input_audio_buffer.speech_started",
                    item_id="u",
                    audio_start_ms=onset,
                )
                adapter, ticks = await self.run_event_ticks(
                    [
                        [self.audio("old")],
                        [cancel, self.audio("new"), text, speech],
                        [self.audio("new")],
                        [self.audio("replacement"), speech],
                    ]
                )
                self.assertEqual(ticks[1].agent_audio_bytes, (onset - 50) * 8)
                self.assertEqual(ticks[1].interruption_audio_start_ms, onset)
                self.assertEqual(ticks[1].proportional_transcript, expected)
                self.assertIn("new", adapter._cancelled_audio_items)
                self.assertEqual(ticks[2].agent_audio_bytes, 0)
                self.assertEqual(ticks[2].proportional_transcript, "")
                # Replaying the same input event must not cut another reply.
                self.assertEqual(ticks[3].item_ids, ["replacement"])

    async def test_cancel_without_speech_has_no_onset(self):
        cancel = ResponseCancelledEvent(type="response.cancelled")
        _, ticks = await self.run_event_ticks(
            [[self.audio("old")], [cancel, cancel, self.audio("new")]]
        )
        self.assertIsNone(ticks[1].interruption_audio_start_ms)
        self.assertEqual(ticks[1].vad_events, ["interrupted"])
        self.assertEqual(ticks[1].truncated_audio_bytes, 150 * 8)
        self.assertEqual(ticks[1].item_ids, ["new"])

    async def test_cancel_remembers_item_even_when_playback_buffer_is_empty(self):
        _, ticks = await self.run_event_ticks(
            [
                [self.audio("old", b"\x10\x20" * 600)],
                [ResponseCancelledEvent(type="response.cancelled")],
                [self.audio("old")],
            ]
        )
        self.assertLess(ticks[0].agent_audio_bytes, 400)
        self.assertEqual(
            ticks[2].get_played_agent_audio(), TELEPHONY_ULAW_SILENCE * 400
        )

    async def test_cancel_discards_audio_received_in_the_same_tick(self):
        adapter, ticks = await self.run_event_ticks(
            [
                [self.audio("old"), ResponseCancelledEvent(type="response.cancelled")],
                [self.audio("old")],
            ]
        )
        for tick in ticks:
            self.assertEqual(tick.agent_audio_bytes, 0)
            self.assertEqual(
                tick.get_played_agent_audio(), TELEPHONY_ULAW_SILENCE * 400
            )
        self.assertTrue(ticks[0].was_truncated)
        self.assertEqual(adapter._buffered_agent_audio, [])

    async def test_cancel_preserves_preceding_speech_start_timing(self):
        speech = SpeechStartedEvent(
            type="input_audio_buffer.speech_started", item_id="u", audio_start_ms=75
        )
        _, expected = await self.run_event_ticks([[self.audio("old")], [speech], []])
        adapter, actual = await self.run_event_ticks(
            [
                [self.audio("old")],
                [speech, ResponseCancelledEvent(type="response.cancelled")],
                [],
            ]
        )
        self.assertEqual(
            actual[1].get_played_agent_audio(), expected[1].get_played_agent_audio()
        )
        self.assertEqual(actual[1].interruption_audio_start_ms, 75)
        self.assertEqual(
            actual[2].get_played_agent_audio(), TELEPHONY_ULAW_SILENCE * 400
        )
        self.assertEqual(adapter._buffered_agent_audio, [])

    async def test_cancel_after_onset_discards_only_the_unplayed_tail(self):
        for onset, repeat in ((50, False), (75, False), (50, True), (75, True)):
            with self.subTest(onset=onset, repeat=repeat):
                speech = SpeechStartedEvent(
                    type="input_audio_buffer.speech_started",
                    item_id="u",
                    audio_start_ms=onset,
                )
                cancel = ResponseCancelledEvent(type="response.cancelled")
                adapter, ticks = await self.run_event_ticks(
                    [
                        [self.audio("old")],
                        [
                            speech,
                            self.audio("intervening"),
                            *([speech] if repeat else []),
                            cancel,
                        ],
                        [self.audio("intervening")],
                        [self.audio("replacement")],
                    ]
                )
                self.assertIn("intervening", adapter._cancelled_audio_items)
                self.assertEqual(ticks[1].agent_audio_bytes, (onset - 50) * 8)
                self.assertNotIn("intervening", ticks[1].item_ids)
                self.assertEqual(ticks[2].agent_audio_bytes, 0)
                self.assertEqual(ticks[3].item_ids, ["replacement"])

    async def test_final_transcript_can_follow_interruption_without_response_status(
        self,
    ):
        # The hosted service supplies final text but may not send an OpenAI
        # response status. Only 75 of 200 ms have actually played here.
        done = AudioTranscriptDoneEvent(
            type="response.output_audio_transcript.done",
            item_id="old",
            transcript="ABCDEFGH",
        )
        speech = SpeechStartedEvent(
            type="input_audio_buffer.speech_started", item_id="u", audio_start_ms=75
        )
        cancel = ResponseCancelledEvent(type="response.cancelled")
        for cut, later, shown, corrections in (
            ([done, speech, cancel], [], "ABC", []),
            ([speech, done, cancel], [], "ABC", []),
            ([speech, cancel], [done, done], "", [{"old": "ABC"}]),
            ([cancel], [done], "", [{"old": "AB"}]),
        ):
            with self.subTest(cut=[e.type for e in cut]):
                _, ticks = await self.run_event_ticks(
                    [[self.audio("old")], cut, later, []]
                )
                kept = 200 if speech in cut else 0
                self.assertEqual(
                    [t.agent_audio_bytes for t in ticks], [400, kept, 0, 0]
                )
                self.assertEqual(
                    [t.proportional_transcript for t in ticks], ["", shown, "", ""]
                )
                self.assertEqual(
                    [t.transcript_revisions for t in ticks if t.transcript_revisions],
                    corrections,
                )

    async def test_final_text_cannot_revise_unplayed_or_incomplete_items(self):
        done = AudioTranscriptDoneEvent(
            type="response.output_audio_transcript.done",
            item_id="old",
            transcript="ABCD",
        )
        cancel = ResponseCancelledEvent(type="response.cancelled")
        incomplete = OutputItemDoneEvent(
            type="response.output_item.done",
            item_id="old",
            item={"status": "incomplete"},
        )
        for events in (
            [[self.audio("old"), cancel], [done]],
            [[self.audio("old")], [cancel, incomplete, done]],
        ):
            with self.subTest(played=len(events[0]) == 1):
                _, ticks = await self.run_event_ticks(events)
                self.assertFalse(any(t.proportional_transcript for t in ticks))
                self.assertFalse(any(t.transcript_revisions for t in ticks))

    async def test_final_text_does_not_close_audio(self):
        done = AudioTranscriptDoneEvent(
            type="response.output_audio_transcript.done", item_id="a", transcript="ABCD"
        )
        _, ticks = await self.run_event_ticks([[done], [self.audio("a")], [], [], []])
        self.assertEqual([t.agent_audio_bytes for t in ticks], [0, 400, 400, 400, 400])
        self.assertEqual(
            [t.proportional_transcript for t in ticks], ["", "A", "B", "C", "D"]
        )

    async def test_final_text_between_silence_and_speech_waits_for_playback(self):
        silence = self.audio("a", bytes(480 * 2))  # 20 ms at 24 kHz
        done = AudioTranscriptDoneEvent(
            type="response.output_audio_transcript.done",
            item_id="a",
            transcript="ABCDEFGHIJ",
        )
        cancel = ResponseCancelledEvent(type="response.cancelled")
        for played in (0, 1, 3, 10):
            with self.subTest(played_ms=played * 20):
                batches = [[silence], [done], [self.audio("a")]]
                batches.extend([] for _ in range(played))
                batches[-1].append(cancel)
                _, ticks = await self.run_event_ticks(batches + [[done]], tick_ms=20)
                self.assertEqual(ticks[0].agent_audio_bytes, 160)
                self.assertFalse(any(t.transcript_revisions for t in ticks))
                self.assertEqual(
                    [t.proportional_transcript for t in ticks],
                    ["", "", *done.transcript[:played], "", ""],
                )

    async def test_silent_item_cannot_revise_another_items_audible_tick(self):
        quiet = self.audio("quiet", bytes(240 * 2))
        speech = self.audio("spoken", b"\x10\x20" * 240)
        finals = [
            AudioTranscriptDoneEvent(
                type="response.output_audio_transcript.done",
                item_id=item,
                transcript=item,
            )
            for item in ("quiet", "spoken")
        ]
        _, ticks = await self.run_event_ticks([[quiet, speech], finals], tick_ms=20)
        self.assertEqual(ticks[1].transcript_revisions, {"spoken": "spoken"})

    async def test_leading_silence_inside_packet_preserves_timed_cut(self):
        done = AudioTranscriptDoneEvent(
            type="response.output_audio_transcript.done",
            item_id="a",
            transcript="ABCDEFGHIJ",
        )
        for lead_ms in (20, 101):
            with self.subTest(lead_ms=lead_ms):
                pcm = bytes(lead_ms * 24 * 2) + b"\x10\x20" * 4800
                cut = SpeechStartedEvent(
                    type="input_audio_buffer.speech_started",
                    item_id="u",
                    audio_start_ms=lead_ms + 20,
                )
                batches = [[self.audio("a", pcm), done]]
                batches.extend([] for _ in range(lead_ms // 50))
                batches[-1].append(cut)
                _, ticks = await self.run_event_ticks(batches)
                self.assertEqual(
                    sum(t.agent_audio_bytes for t in ticks), (lead_ms + 20) * 8
                )
                self.assertEqual(
                    [t.proportional_transcript for t in ticks],
                    [""] * (len(ticks) - 1) + ["A"],
                )

    async def test_cancel_preserves_transcript_of_audio_that_fit_before_onset(self):
        # The last 20 ms of "old" will play in this tick. It can carry
        # the text itself, without revising the preceding 50 ms.
        old = self.audio("old", b"\x10\x20" * 1680)
        end = AudioDoneEvent(type="response.output_audio.done", item_id="old")
        cancel = ResponseCancelledEvent(type="response.cancelled")
        final = AudioTranscriptDoneEvent(
            type="response.output_audio_transcript.done",
            item_id="old",
            transcript="ABCD",
        )
        delta = AudioTranscriptDeltaEvent(
            type="response.output_audio_transcript.delta", item_id="old", delta="ABCD"
        )
        for onset in (70, 75):
            speech = SpeechStartedEvent(
                type="input_audio_buffer.speech_started",
                item_id="u",
                audio_start_ms=onset,
            )
            for text in (final, delta):
                with self.subTest(onset=onset, text=text.type):
                    _, control = await self.run_event_ticks(
                        [[old], [end, text, speech], [cancel]]
                    )
                    adapter, actual = await self.run_event_ticks(
                        [
                            [old],
                            [end, text, speech, self.audio("between"), cancel, cancel],
                            [self.audio("between")],
                        ]
                    )
                    self.assertIn("between", adapter._truncated_items)
                    self.assertEqual(actual[1].agent_audio_bytes, 160)
                    self.assertEqual(
                        actual[1].agent_audio_data, control[1].agent_audio_data
                    )
                    self.assertEqual(actual[1].proportional_transcript, "ABCD")
                    self.assertEqual(
                        actual[1].proportional_transcript,
                        control[1].proportional_transcript,
                    )
                    self.assertFalse(any(t.transcript_revisions for t in actual))
                    self.assertFalse(actual[2].agent_audio_bytes)
                    self.assertNotIn("old", adapter._truncated_items)

    async def test_empty_delta_cannot_steal_the_item_stopped_between_packets(self):
        old = self.audio("old", b"\x10\x20" * 600)
        cancel = ResponseCancelledEvent(type="response.cancelled")
        _, ticks = await self.run_event_ticks(
            [[old, self.audio("empty", b"")], [cancel], [old]]
        )
        self.assertEqual([t.agent_audio_bytes for t in ticks], [200, 0, 0])

    async def test_service_cancel_stops_all_streams_between_packets(self):
        a, b = [
            self.audio(name, b"\x10\x20" * 600).model_copy(update={"response_id": name})
            for name in ("a", "b")
        ]
        cancel = ResponseCancelledEvent(type="response.cancelled")
        _, ticks = await self.run_event_ticks([[a, b], [cancel], [a, b]])
        self.assertEqual([t.agent_audio_bytes for t in ticks], [400, 0, 0])

    async def test_duplicate_onset_preserves_replacement_resampler_state(self):
        speech = SpeechStartedEvent(
            type="input_audio_buffer.speech_started", item_id="u", audio_start_ms=0
        )
        # The sampling phase must survive a duplicate across ticks.
        a = self.audio("new", b"\x10\x20" * 301)
        b = self.audio("new", b"\x20\x30" * 302)
        _, control = await self.run_event_ticks([[speech, a], [b]])
        _, actual = await self.run_event_ticks([[speech, a], [speech, b]])
        self.assertEqual(actual[1].agent_audio_data, control[1].agent_audio_data)

    async def test_cancel_after_closed_audio_keeps_only_the_timed_prefix(self):
        # At 24 kHz, 1,680 PCM samples provide 70 ms of audio across 50 ms ticks.
        old = self.audio("old", b"\x10\x20" * 1680)
        end = AudioDoneEvent(type="response.output_audio.done", item_id="old")
        cancel = ResponseCancelledEvent(type="response.cancelled")
        for onset in (69, 70, 75):
            speech = SpeechStartedEvent(
                type="input_audio_buffer.speech_started",
                item_id="u",
                audio_start_ms=onset,
            )
            with self.subTest(onset=onset):
                _, delayed = await self.run_event_ticks(
                    [[old], [end, speech], [cancel]]
                )
                adapter, actual = await self.run_event_ticks(
                    [
                        [old],
                        [end, speech, self.audio("between"), cancel],
                        [self.audio("between")],
                    ]
                )
                self.assertEqual(actual[1].interruption_audio_start_ms, onset)
                self.assertEqual(actual[1].agent_audio_bytes, (min(onset, 70) - 50) * 8)
                self.assertEqual(
                    actual[1].agent_audio_data, delayed[1].agent_audio_data
                )
                self.assertEqual(
                    actual[1].truncated_audio_bytes, (270 - min(onset, 70)) * 8
                )
                self.assertTrue(actual[1].was_truncated)
                self.assertEqual(actual[2].agent_audio_bytes, 0)
                self.assertIn("between", adapter._cancelled_audio_items)

    async def test_native_tick_lifecycle(self):
        adapter = DiscreteTimeLaunaAdapter(
            100, provider=self.provider, send_audio_instant=True
        )
        await self.connections[0].send(
            json.dumps(
                {
                    "type": "response.output_audio.delta",
                    "item_id": "a",
                    "delta": base64.b64encode(bytes(9600)).decode(),
                }
            )
        )
        await self.connections[0].send(
            json.dumps(
                {
                    "type": "response.output_audio_transcript.done",
                    "item_id": "a",
                    "transcript": "Result confirmed.",
                }
            )
        )
        await self.connections[0].send(
            json.dumps(
                {
                    "type": "agent-turn.tool-call.fired",
                    "tool_call_id": "c",
                    "name": "lookup",
                    "arguments": '{"ids":["A"]}',
                }
            )
        )
        result = await adapter._async_run_tick(bytes([255]) * 800, 1)
        self.assertEqual(result.tick_number, 1)
        self.assertEqual(result.audio_sent_duration_ms, 100)
        self.assertEqual(len(result.get_played_agent_audio()), 800)
        self.assertEqual(result.tool_calls[0].arguments, {"ids": ["A"]})
        self.assertTrue(adapter._buffered_agent_audio)
        sent = [m for m in self.received if m["type"] == "input_audio_buffer.append"]
        self.assertTrue(sent)
        self.assertGreater(len(base64.b64decode(sent[0]["audio"])), 800)


class TestProviderTranscription(LaunaTestCase):
    async def test_final_transcript_not_duplicated(self):
        adapter = DiscreteTimeLaunaAdapter(100, provider=self.provider)
        result = TickResult(tick_number=1, audio_sent_bytes=0, audio_sent_duration_ms=0)
        final = AudioTranscriptDoneEvent(
            type="response.output_audio_transcript.done",
            item_id="a",
            transcript="Hello.",
        )
        await adapter._process_event(result, final)
        await adapter._process_event(result, final)
        self.assertEqual(
            adapter._utterance_transcripts["a"].transcript_received, "Hello."
        )
        await adapter._process_event(
            result,
            AudioTranscriptDeltaEvent(
                type="response.output_audio_transcript.delta", item_id="b", delta="Hi."
            ),
        )
        await adapter._process_event(
            result,
            AudioTranscriptDoneEvent(
                type="response.output_audio_transcript.done",
                item_id="b",
                transcript="Hi.",
            ),
        )
        self.assertEqual(adapter._utterance_transcripts["b"].transcript_received, "Hi.")


class TestProviderToolFlow(LaunaTestCase):
    async def test_audio_and_tool_result_wire(self):
        audio = bytes(range(128)) * 2
        await self.provider.send_audio(audio)
        await self.provider.send_tool_result("call-1", ' { "found": true } ')
        await self.provider.truncate_item("item-1", 0, 20)
        await asyncio.sleep(0.02)
        self.assertEqual(
            self.received[2:],
            [
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(audio).decode(),
                },
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": "call-1",
                        "output": ' { "found": true } ',
                    },
                },
            ],
        )

    async def test_ping_tool_and_interrupt_events(self):
        for payload in [
            {"type": "latency.ping", "id": 42},
            {
                "type": "agent-turn.tool-call.fired",
                "tool_call_id": "c1",
                "name": "lookup",
                "arguments": '{"ids":["A"]}',
            },
            {"type": "agent-turn.interrupted"},
        ]:
            await self.connections[0].send(json.dumps(payload))
        stream = self.provider.receive_events()
        try:
            first = await anext(stream)
            second = await anext(stream)
            self.assertIsInstance(first, FunctionCallArgumentsDoneEvent)
            self.assertEqual(first.arguments, '{"ids":["A"]}')
            self.assertIsInstance(second, ResponseCancelledEvent)
        finally:
            await stream.aclose()
        await asyncio.sleep(0.02)
        self.assertIn({"type": "latency.pong", "id": 42}, self.received)


class SecurityTests(unittest.TestCase):
    def test_endpoint_guards(self):
        self.assertEqual(
            validate_endpoint("wss://example.test/ws"), "wss://example.test/ws"
        )
        for value in [
            "ws://example.test/ws",
            "wss://u:p@example.test/ws",
            "wss://example.test/ws?k=v",
            "wss://example.test/ws#x",
            "",
        ]:
            with self.assertRaises(ValueError):
                validate_endpoint(value)

    def test_bad_keys_rejected(self):
        for key in ["bad key", "\x00", "x" * 4097]:
            with self.assertRaises(ValueError):
                LaunaRealtimeWSProvider(endpoint="wss://example.test/ws", api_key=key)


if __name__ == "__main__":
    unittest.main(verbosity=2)
