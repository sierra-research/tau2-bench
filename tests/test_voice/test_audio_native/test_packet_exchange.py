"""Exercise tick windows, task cleanup and provider isolation without live APIs."""

import asyncio
import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tau2.voice.audio_native import adapter as base
from tau2.voice.audio_native.async_loop import BackgroundAsyncLoop
from tau2.voice.audio_native.openai.discrete_time_adapter import (
    DiscreteTimeOpenAIAdapter,
)
from tau2.voice.audio_native.openai.provider import OpenAIRealtimeProvider


class _Provider(OpenAIRealtimeProvider):
    is_connected = True

    def __init__(self):
        self.queue = asyncio.Queue()
        self.ws = SimpleNamespace(recv=self.queue.get)
        self.sent = 0
        self.close_window = asyncio.Event()

    async def send_audio(self, audio):
        self.sent += 1
        if self.sent == 4:
            # Sender cannot finish until the original deadline has passed.
            await self.close_window.wait()
            await self.queue.put(
                json.dumps(
                    {
                        "type": "response.done",
                        "response": {"status": "cancelled", "id": "old"},
                    }
                )
            )

    async def receive_events_for_duration(self, seconds):
        batch = await super().receive_events_for_duration(seconds)
        self.close_window.set()
        return batch


class TestPacketExchange(unittest.IsolatedAsyncioTestCase):
    async def test_receive_until_sender_done(self):
        provider = _Provider()
        adapter = DiscreteTimeOpenAIAdapter(200, provider=provider)
        async with asyncio.timeout(3):
            result = await adapter._async_run_tick(bytes(1600), 1)
        self.assertEqual(provider.sent, 10)
        self.assertEqual([e.type for e in result.events], ["response.done"])
        self.assertTrue(provider.queue.empty())

    async def test_receiver_failure_joins_sender(self):
        provider = _Provider()
        stopped = asyncio.Event()
        started = asyncio.Event()

        async def send(data):
            try:
                started.set()
                await asyncio.Event().wait()
            finally:
                stopped.set()

        async def fail(seconds):
            await started.wait()
            raise RuntimeError("disconnected")

        provider.send_audio = send
        provider.receive_events_for_duration = fail
        adapter = DiscreteTimeOpenAIAdapter(200, provider=provider)
        with self.assertRaisesRegex(RuntimeError, "disconnected"):
            await adapter._async_run_tick(bytes(1600), 1)
        self.assertTrue(stopped.is_set())
        with self.assertRaisesRegex(RuntimeError, "Previous tick failed"):
            await adapter._async_run_tick(bytes(1600), 2)

    async def test_only_ordinary_realtime_uses_packet_clock(self):
        class OwnClock(DiscreteTimeOpenAIAdapter):
            pass

        self.assertFalse(OwnClock(200).realtime_pacing)
        self.assertFalse(
            DiscreteTimeOpenAIAdapter(200, send_audio_instant=True).realtime_pacing
        )
        self.assertTrue(DiscreteTimeOpenAIAdapter(200).realtime_pacing)

    async def test_budget_tail_and_rebase_after_tool_write(self):
        now = 0.0
        starts = []

        async def sleep(delay):
            nonlocal now
            now += delay

        async def send(packet):
            starts.append(now)
            await sleep(0.015)

        async def flush():
            await sleep(0.250)

        adapter = DiscreteTimeOpenAIAdapter(200)

        async def execute(audio, number, result, start):
            self.assertAlmostEqual(start, 0.250)
            await adapter._send_audio_chunked(audio, send, 160)

        adapter._flush_pending_tool_results = flush
        adapter._execute_tick = execute
        loop = SimpleNamespace(time=lambda: now)
        fake = SimpleNamespace(get_running_loop=lambda: loop, sleep=sleep)
        with patch.object(base, "asyncio", fake):
            await adapter._async_run_tick(bytes(1600), 1)
            self.assertEqual(adapter.packet_rebases, 1)
            self.assertAlmostEqual(adapter.packet_rebase_seconds, 0.250)
            self.assertAlmostEqual(now, 0.450)
            self.assertAlmostEqual(starts[-1], 0.430)
            adapter.clear_buffers()
            self.assertEqual(adapter.packet_rebases, 0)
            await adapter._send_audio_chunked(bytes(1608), lambda data: sleep(0), 160)
            self.assertAlmostEqual(now, 0.651)

    async def test_partially_sent_results_are_not_retried(self):
        provider = _Provider()
        sent = []

        async def write(call_id, *args):
            sent.append(call_id)
            if call_id == "second":
                raise RuntimeError("tool write failed")

        provider.send_tool_result = write
        adapter = DiscreteTimeOpenAIAdapter(200, provider=provider)
        adapter.send_tool_result("first", "ok", request_response=False)
        adapter.send_tool_result("second", "ok")
        with self.assertRaisesRegex(RuntimeError, "tool write failed"):
            await adapter._async_run_tick(bytes(1600), 1)
        with self.assertRaisesRegex(RuntimeError, "Previous tick failed"):
            await adapter._async_run_tick(bytes(1600), 2)
        self.assertEqual(sent, ["first", "second"])
        self.assertEqual(provider.sent, 0)

    async def test_sender_failure_joins_reader(self):
        provider = _Provider()
        started, stopped = asyncio.Event(), asyncio.Event()

        async def read(seconds):
            try:
                started.set()
                await asyncio.Event().wait()
            finally:
                stopped.set()

        async def fail(data):
            await started.wait()
            raise RuntimeError("audio write failed")

        provider.send_audio = fail
        provider.receive_events_for_duration = read
        adapter = DiscreteTimeOpenAIAdapter(200, provider=provider)
        with self.assertRaisesRegex(RuntimeError, "audio write failed"):
            await adapter._async_run_tick(bytes(1600), 1)
        self.assertTrue(stopped.is_set())


class TestBackgroundTimeout(unittest.TestCase):
    def test_opt_in_timeout_joins_cooperative_cleanup(self):
        stopped = threading.Event()

        async def blocked():
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        loop = BackgroundAsyncLoop()
        loop.start()
        try:
            with self.assertRaises(TimeoutError):
                loop.run_coroutine(blocked(), timeout=0.2, cancel_on_timeout=True)
            self.assertTrue(stopped.is_set())
        finally:
            loop.stop()
