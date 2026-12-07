"""The atoms adapter's remote mode: the key, the call's configure message and the endpoint's reply."""

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest
from websockets.asyncio.server import serve

from tau2.voice.audio_native.atoms.discrete_time_adapter import DiscreteTimeAtomsAdapter

KEY = "k" * 40
TOOL = {"type": "function", "function": {"name": "get_user_details"}}


class FakeEndpoint:
    """A hosted endpoint on a background loop: records what arrives and answers ``atoms_configure``."""

    def __init__(self, refuse: str | None = None):
        self.refuse = refuse
        self.headers = None
        self.messages: list[dict] = []
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    async def _handler(self, ws):
        self.headers = ws.request.headers
        configure = json.loads(await ws.recv())
        self.messages.append(configure)
        if self.refuse:
            await ws.send(json.dumps({"event": "atoms_error", "error": self.refuse}))
            await ws.close(1013)
            return
        await ws.send(
            json.dumps(
                {
                    "event": "atoms_ready",
                    "build": "final8",
                    "model": "electron-2.0",
                    "call": f"20261204T000000Z-{configure['call_id']}",
                }
            )
        )
        async for raw in ws:
            self.messages.append(json.loads(raw))

    def _run(self):
        asyncio.set_event_loop(self._loop)

        async def main():
            self._stop = asyncio.Event()
            async with serve(self._handler, "127.0.0.1", 0) as server:
                self.port = server.sockets[0].getsockname()[1]
                self._ready.set()
                await self._stop.wait()

        self._loop.run_until_complete(main())

    def __enter__(self):
        self._thread.start()
        self._ready.wait(5)
        return self

    def __exit__(self, *exc):
        self._loop.call_soon_threadsafe(self._stop.set)
        self._thread.join(5)

    @property
    def url(self):
        return f"ws://127.0.0.1:{self.port}/ws"


def _remote(monkeypatch, url, output=None):
    for name in (
        "ATOMS_TAU_REPO",
        "ATOMS_TAU_BOT_MODULE",
        "ATOMS_TAU_BOT",
        "ATOMS_TAU_OUTPUT",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ATOMS_TAU_WS_URL", url)
    monkeypatch.setenv("ATOMS_TAU_API_KEY", KEY)
    if output is not None:
        monkeypatch.setenv("ATOMS_TAU_OUTPUT", str(output))
    return DiscreteTimeAtomsAdapter(tick_duration_ms=200)


def test_a_call_sends_the_key_the_prompt_and_the_tools_and_records_the_build(
    monkeypatch, tmp_path
):
    with FakeEndpoint() as endpoint:
        adapter = _remote(monkeypatch, endpoint.url, output=tmp_path)
        adapter.connect("Airline policy ...", [SimpleNamespace(openai_schema=TOOL)])
        adapter.disconnect()
    assert endpoint.headers["Authorization"] == f"Bearer {KEY}"
    configure, connected, start, *rest = endpoint.messages
    assert configure == {
        "event": "atoms_configure",
        "call_id": configure["call_id"],
        "model": "electron-2.0",
        "system_prompt": "Airline policy ...",
        "tools": [TOOL],
    }
    assert (connected["event"], start["event"]) == ("connected", "start")
    assert start["streamSid"] == configure["call_id"]
    assert rest[-1] == {"event": "stop", "streamSid": configure["call_id"]}
    assert adapter.build == "final8"
    record = json.loads(
        (tmp_path / configure["call_id"] / "atoms_endpoint.json").read_text()
    )
    assert record["build"] == "final8" and "key" not in json.dumps(record).lower()


def test_a_refused_call_fails_with_the_endpoint_reason(monkeypatch):
    with FakeEndpoint(refuse="all call slots are busy") as endpoint:
        adapter = _remote(monkeypatch, endpoint.url)
        with pytest.raises(RuntimeError, match="all call slots are busy"):
            adapter.connect("Airline policy ...", [])


def test_remote_mode_needs_a_key_and_takes_no_bot_settings(monkeypatch):
    monkeypatch.setenv("ATOMS_TAU_WS_URL", "wss://agent.example/ws")
    monkeypatch.delenv("ATOMS_TAU_API_KEY", raising=False)
    with pytest.raises(ValueError, match="ATOMS_TAU_API_KEY"):
        DiscreteTimeAtomsAdapter(tick_duration_ms=200)
    monkeypatch.setenv("ATOMS_TAU_API_KEY", KEY)
    monkeypatch.setenv("ATOMS_TAU_BOT", '{"message_cap": 5}')
    with pytest.raises(ValueError, match="ATOMS_TAU_BOT"):
        DiscreteTimeAtomsAdapter(tick_duration_ms=200)
