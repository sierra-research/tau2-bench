"""Check packet pacing without sockets, wall-clock sleeps, or model APIs."""

import asyncio
from types import SimpleNamespace

import pytest

from tau2.voice.audio_native import adapter as adapter_module
from tau2.voice.audio_native.openai.discrete_time_adapter import (
    DiscreteTimeOpenAIAdapter,
)


class Clock:
    def __init__(self):
        self.now = 10.0
        self.packets = []

    def time(self):
        return self.now

    async def sleep(self, seconds):
        assert seconds >= 0
        # Include deterministic scheduler wake-up overhead.
        self.now += seconds + 0.001

    async def send(self, packet, delay=0.003):
        self.packets.append((self.now, packet))
        self.now += delay


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(
        adapter_module,
        "asyncio",
        SimpleNamespace(get_running_loop=lambda: clock, sleep=clock.sleep),
    )
    return clock


@pytest.mark.parametrize("chunk_size", [160, 960])
def test_packet_deadlines_include_send_time(clock, chunk_size):
    adapter = DiscreteTimeOpenAIAdapter(200)
    audio = bytes(range(10)) * chunk_size
    start = clock.time()

    asyncio.run(adapter._send_audio_chunked(audio, clock.send, chunk_size))

    assert b"".join(packet for _, packet in clock.packets) == audio
    starts = [at - start for at, _ in clock.packets]
    assert starts == pytest.approx([i * 0.020 for i in range(10)], abs=0.0011)
    assert clock.time() - start == pytest.approx(0.2, abs=0.0011)


def test_realtime_tick_anchor_absorbs_processing_time(clock, monkeypatch):
    adapter = DiscreteTimeOpenAIAdapter(200)
    assert adapter.realtime_pacing

    async def tick(audio, _number, _result, _start):
        await adapter._send_audio_chunked(audio, clock.send, 160)

    async def flush():
        clock.now += 0.002

    monkeypatch.setattr(adapter, "_execute_tick", tick)
    monkeypatch.setattr(adapter, "_flush_pending_tool_results", flush)
    start = clock.time()

    async def run():
        for tick_number in range(60):
            await adapter._async_run_tick(b"x" * 1600, tick_number)
            clock.now += 0.003  # orchestrator work between ticks

    asyncio.run(run())
    assert len(clock.packets) == 600
    assert clock.time() == pytest.approx(start + 12, abs=0.006)
    assert all(
        b[0] - a[0] >= 0.01 - 1e-9 for a, b in zip(clock.packets, clock.packets[1:])
    )


def test_stalled_send_does_not_release_a_burst(clock):
    adapter = DiscreteTimeOpenAIAdapter(200)
    audio = b"x" * 1600

    async def send(packet):
        await clock.send(packet, delay=0.25 if len(clock.packets) == 0 else 0.0)

    asyncio.run(adapter._send_audio_chunked(audio, send, 160))
    assert len(clock.packets) == 10
    assert b"".join(packet for _, packet in clock.packets) == audio
    assert (
        min(b[0] - a[0] for a, b in zip(clock.packets, clock.packets[1:]))
        >= 0.01 - 1e-9
    )


def test_a_whole_missed_tick_reanchors(clock, monkeypatch):
    adapter = DiscreteTimeOpenAIAdapter(200)
    adapter._next_tick_start = 9.0

    async def execute(audio, _number, _result, start):
        assert start == 10.0
        await adapter._send_audio_chunked(audio, clock.send, 160)

    async def flush():
        pass

    monkeypatch.setattr(adapter, "_execute_tick", execute)
    monkeypatch.setattr(adapter, "_flush_pending_tool_results", flush)
    asyncio.run(adapter._async_run_tick(b"x" * 1600, 1))
    assert adapter._next_tick_start == pytest.approx(10.2)
    adapter.clear_buffers()
    assert adapter._next_tick_start is None


def test_instant_and_empty_modes(clock):
    adapter = DiscreteTimeOpenAIAdapter(200, send_audio_instant=True)
    assert not adapter.realtime_pacing
    asyncio.run(adapter._send_audio_chunked(b"", clock.send, 160))
    asyncio.run(adapter._send_audio_chunked(b"abcdef", clock.send, 2))
    assert clock.packets == [(10.0, b"abcdef")]
    assert clock.now == pytest.approx(10.003)
