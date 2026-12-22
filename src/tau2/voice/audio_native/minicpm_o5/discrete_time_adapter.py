"""Discrete-time adapter for the MiniCPM-o 5.5 realtime endpoint.

Tick audio (8 kHz μ-law telephony) is converted to 16 kHz PCM16, buffered
into 1 s units and sent as float32 `input.append` frames. Model audio comes
back as 24 kHz float32 in `response.spoken.delta`; text steps in the same
event feed the utterance transcript that the user simulator reads.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, List, Optional

import numpy as np
from loguru import logger

from tau2.config import (
    DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT,
    DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT,
    DEFAULT_AUDIO_NATIVE_TICK_TIMEOUT_BUFFER,
)
from tau2.data_model.message import ToolCall
from tau2.environment.tool import Tool
from tau2.voice.audio_native.adapter import DiscreteTimeAdapter
from tau2.voice.audio_native.async_loop import BackgroundAsyncLoop
from tau2.voice.audio_native.audio_converter import StreamingTelephonyConverter
from tau2.voice.audio_native.minicpm_o5.provider import (
    INPUT_RATE,
    OUTPUT_RATE,
    O5RealtimeProvider,
)
from tau2.voice.audio_native.tick_result import TickResult, UtteranceTranscript


class DiscreteTimeO5Adapter(DiscreteTimeAdapter):
    """Adapter between the telephony tick loop and the O5 realtime API."""

    def __init__(
        self,
        tick_duration_ms: int,
        send_audio_instant: bool = True,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        provider: Optional[O5RealtimeProvider] = None,
        audio_format: Optional[Any] = None,
        unit_sec: float = 1.0,
    ):
        if reasoning_effort is not None:
            raise ValueError("O5 does not support reasoning_effort")
        super().__init__(
            tick_duration_ms, audio_format=audio_format, send_audio_instant=send_audio_instant
        )
        self.model = model
        self._provider = provider
        self._owns_provider = provider is None
        self._audio_converter = StreamingTelephonyConverter(
            input_sample_rate=INPUT_RATE, output_sample_rate=OUTPUT_RATE
        )
        self._unit_pcm_bytes = int(INPUT_RATE * 2 * unit_sec)
        self._pending_pcm = b""
        self._unit_index = 0
        self._turn_open = False
        self._turn = 0
        self._item_id: Optional[str] = None
        self._bg_loop = BackgroundAsyncLoop()
        self._connected = False

    @property
    def provider(self) -> O5RealtimeProvider:
        if self._provider is None:
            self._provider = O5RealtimeProvider(model=self.model)
        return self._provider

    @property
    def is_connected(self) -> bool:
        return self._connected and self._bg_loop.is_running

    def connect(
        self,
        system_prompt: str,
        tools: List[Tool],
        vad_config: Any = None,
        modality: str = "audio",
    ) -> None:
        if self._connected:
            self.disconnect()
        self._bg_loop.start()
        try:
            self._bg_loop.run_coroutine(
                self._async_connect(system_prompt, tools, modality),
                timeout=DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT + 1800,
            )
            self._connected = True
            logger.info("DiscreteTimeO5Adapter connected")
        except Exception as e:
            logger.error(f"DiscreteTimeO5Adapter failed to connect: {e}")
            self._bg_loop.stop()
            raise RuntimeError(f"Failed to connect to O5: {e}") from e

    async def _async_connect(
        self, system_prompt: str, tools: List[Tool], modality: str
    ) -> None:
        import random

        attempts = int(os.environ.get("TAU2_O5_INIT_ATTEMPTS", "20"))
        transient = ("user_concurrency_limit", "queue_full", "upstream_unavailable")
        for attempt in range(attempts):
            try:
                await self.provider.connect()
                await self.provider.configure_session(
                    system_prompt=system_prompt,
                    tools=tools,
                    vad_config=None,
                    modality=modality,
                )
                return
            except Exception as exc:  # noqa: BLE001
                message = str(exc)
                if attempt + 1 >= attempts or not any(k in message for k in transient):
                    raise
                await self.provider.disconnect()
                delay = min(60.0, 10.0 * (attempt + 1)) + random.uniform(0, 3)
                logger.warning(
                    f"O5: {message[:120]} — retrying session in {delay:.0f}s "
                    f"({attempt + 1}/{attempts})"
                )
                await asyncio.sleep(delay)

    def disconnect(self) -> None:
        if not self._connected:
            return
        if self._bg_loop.is_running:
            try:
                self._bg_loop.run_coroutine(
                    self.provider.disconnect(),
                    timeout=DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT,
                )
            except Exception as e:
                logger.warning(f"O5 disconnect error: {e}")
        self._bg_loop.stop()
        self._connected = False
        self._pending_pcm = b""
        self.clear_buffers()
        self._audio_converter.reset()
        logger.info("DiscreteTimeO5Adapter disconnected")

    def run_tick(
        self, user_audio: bytes, tick_number: Optional[int] = None
    ) -> TickResult:
        if not self.is_connected:
            raise RuntimeError("O5 adapter not connected")
        if tick_number is None:
            tick_number = self._tick_count
        self._tick_count = tick_number + 1
        return self._bg_loop.run_coroutine(
            self._async_run_tick(user_audio, tick_number),
            timeout=self.tick_duration_ms / 1000
            + DEFAULT_AUDIO_NATIVE_TICK_TIMEOUT_BUFFER,
        )

    async def _flush_pending_tool_results(self) -> None:
        for call_id, result_str, _request_response, _is_error in self._pending_tool_results:
            await self.provider.send_tool_result(call_id, result_str)
        self._pending_tool_results.clear()

    async def _send_full_units(self) -> None:
        while len(self._pending_pcm) >= self._unit_pcm_bytes:
            unit_pcm, self._pending_pcm = (
                self._pending_pcm[: self._unit_pcm_bytes],
                self._pending_pcm[self._unit_pcm_bytes :],
            )
            samples = np.frombuffer(unit_pcm, dtype="<i2").astype(np.float32) / 32768.0
            await self.provider.send_audio_unit(samples.tobytes(), self._unit_index)
            self._unit_index += 1

    async def _execute_tick(
        self,
        user_audio: bytes,
        tick_number: int,
        result: TickResult,
        tick_start: float,
    ) -> None:
        pcm16 = self._audio_converter.convert_input(user_audio)
        self._pending_pcm += pcm16

        async def receive_events():
            elapsed = asyncio.get_running_loop().time() - tick_start
            remaining = max(0.01, (self.tick_duration_ms / 1000) - elapsed)
            return await self.provider.receive_events_for_duration(remaining)

        _, events = await asyncio.gather(self._send_full_units(), receive_events())
        for event in events:
            self._process_event(result, event)

    def _ensure_item(self) -> str:
        if self._item_id is None or not self._turn_open:
            self._turn += 1
            self._item_id = f"o5_{self._turn}"
            self._turn_open = True
        return self._item_id

    def _process_event(self, result: TickResult, event: dict[str, Any]) -> None:
        result.events.append(event)
        kind = str(event.get("type") or "")

        if kind == "response.spoken.delta":
            item_id = self._ensure_item()
            steps = event.get("steps") or []
            text = "".join(
                str(step.get("text", ""))
                for step in steps
                if isinstance(step, dict) and step.get("kind", "text") == "text"
            )
            if text:
                if item_id not in self._utterance_transcripts:
                    self._utterance_transcripts[item_id] = UtteranceTranscript(
                        item_id=item_id
                    )
                self._utterance_transcripts[item_id].add_transcript(text)

            audio = event.get("_audio")
            if isinstance(audio, (bytes, bytearray)) and audio:
                if result.skip_item_id is not None and item_id == result.skip_item_id:
                    result.truncated_audio_bytes += len(bytes(audio))
                    return
                pcm16 = (
                    np.clip(
                        np.frombuffer(bytes(audio), dtype="<f4"), -1.0, 1.0
                    ) * 32767.0
                ).astype("<i2").tobytes()
                telephony = self._audio_converter.convert_output(pcm16)
                if telephony:
                    result.agent_audio_chunks.append((telephony, item_id))
                    self._current_item_id = item_id
                    if item_id not in self._utterance_transcripts:
                        self._utterance_transcripts[item_id] = UtteranceTranscript(
                            item_id=item_id
                        )
                    self._utterance_transcripts[item_id].add_audio(len(telephony))

        elif kind == "response.spoken.end":
            reason = str(event.get("reason") or "")
            if reason == "interrupted":
                self._turn_open = False
                if self._buffered_agent_audio:
                    result.truncated_audio_bytes += sum(
                        len(chunk) for chunk, _ in self._buffered_agent_audio
                    )
                    self._buffered_agent_audio.clear()
                self._audio_converter.reset()
                result.was_truncated = True
                result.skip_item_id = self._item_id
                result.vad_events.append("interrupted")
                logger.debug("O5: model speech interrupted")
            else:
                self._turn_open = False
                self._item_id = None if reason else self._item_id

        elif kind == "response.tool_call.done":
            call = event.get("call") if isinstance(event.get("call"), dict) else {}
            arguments = call.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments) if arguments else {}
                except json.JSONDecodeError:
                    arguments = {}
            if not isinstance(arguments, dict):
                arguments = {}
            result.tool_calls.append(
                ToolCall(
                    id=str(event.get("tool_call_id") or ""),
                    name=str(call.get("name") or ""),
                    arguments=arguments,
                )
            )
            logger.debug(f"O5 tool call: {call.get('name')}")

        elif kind == "session.closed":
            reason = str(event.get("reason") or "")
            raise RuntimeError(f"O5 closed the session: {reason}")

        elif kind == "error":
            detail = event.get("error") or event
            logger.error(f"O5 error: {json.dumps(detail, ensure_ascii=False)[:300]}")

        elif kind in ("response.spoken.start", "response.unit.started", "response.unit.committed"):
            pass
        else:
            logger.debug(f"O5 event: {kind}")
