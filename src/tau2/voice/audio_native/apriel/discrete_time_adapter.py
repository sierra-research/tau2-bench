"""Apriel discrete-time adapter using the Apriel tick runner."""

from typing import Any, List, Optional

from loguru import logger

from tau2.config import (
    DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT,
    DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT,
    DEFAULT_AUDIO_NATIVE_TICK_TIMEOUT_BUFFER,
)
from tau2.data_model.audio import AudioFormat
from tau2.data_model.usage import UsageRecord
from tau2.environment.tool import Tool
from tau2.voice.audio_native.adapter import DiscreteTimeAdapter
from tau2.voice.audio_native.apriel.events import AprielRealtimeEvent
from tau2.voice.audio_native.apriel.provider import AprielRealtimeProvider
from tau2.voice.audio_native.apriel.tick_runner import TickRunner
from tau2.voice.audio_native.async_loop import BackgroundAsyncLoop
from tau2.voice.audio_native.tick_result import TickResult


class DiscreteTimeAprielAdapter(DiscreteTimeAdapter):
    """Adapter for discrete-time simulation with Apriel's realtime gateway."""

    def __init__(
        self,
        tick_duration_ms: int,
        send_audio_instant: bool,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        audio_format: Optional[AudioFormat] = None,
        provider_trace: bool = True,
        buffer_until_complete: bool = False,
        fast_forward_mode: bool = False,
        manual_commit: bool = False,
    ):
        super().__init__(
            tick_duration_ms=tick_duration_ms,
            audio_format=audio_format,
            send_audio_instant=send_audio_instant,
        )

        self.model = model
        self.reasoning_effort = reasoning_effort

        self._provider = AprielRealtimeProvider(
            model=model,
            trace_enabled=provider_trace,
            reasoning_effort=reasoning_effort,
        )
        self.model = self._provider.model
        self._usage_response_ids: set[str] = set()
        self._owns_provider = True
        self._bg_loop = BackgroundAsyncLoop()
        self._connected = False

        chunk_size = int(
            self.audio_format.bytes_per_second * self._voip_interval_ms / 1000
        )
        self._tick_runner = TickRunner(
            provider=self._provider,
            tick_duration_ms=self.tick_duration_ms,
            bytes_per_tick=self.bytes_per_tick,
            send_audio_instant=self.send_audio_instant,
            buffer_until_complete=buffer_until_complete,
            chunk_size=chunk_size,
            voip_packet_interval_ms=self._voip_interval_ms,
            audio_format=self.audio_format,
            fast_forward_mode=fast_forward_mode,
            manual_commit=manual_commit,
        )

    @property
    def provider(self) -> AprielRealtimeProvider:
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
            logger.warning("Already connected, disconnecting first")
            self.disconnect()

        self._bg_loop.start()
        try:
            self._bg_loop.run_coroutine(
                self._async_connect(system_prompt, tools, vad_config, modality),
                timeout=DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT,
            )
            self._connected = True
            logger.info(
                "DiscreteTimeAprielAdapter connected "
                f"(tick={self.tick_duration_ms}ms, bytes_per_tick={self.bytes_per_tick})"
            )
        except Exception as exc:
            self._bg_loop.stop()
            raise RuntimeError(
                f"Failed to connect to Apriel Realtime API: {exc}"
            ) from exc

    async def _async_connect(self, system_prompt, tools, vad_config, modality) -> None:
        await self.provider.connect()
        try:
            await self.provider.configure_session(
                system_prompt=system_prompt,
                tools=tools,
                vad_config=vad_config,
                modality=modality,
                audio_format=self.audio_format,
            )
        except BaseException:
            await self.provider.disconnect()
            self.clear_buffers()
            raise

    def disconnect(self) -> None:
        if not self._connected:
            return

        if self._bg_loop.is_running:
            try:
                self._bg_loop.run_coroutine(
                    self._async_disconnect(),
                    timeout=DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT,
                )
            except Exception as exc:
                logger.warning(f"Error during disconnect: {exc}")

        self._bg_loop.stop()
        self._connected = False
        self._tick_count = 0
        self._cumulative_user_audio_ms = 0
        self.clear_buffers()
        logger.info("DiscreteTimeAprielAdapter disconnected")

    async def _async_disconnect(self) -> None:
        if self._owns_provider and self._provider is not None:
            await self.provider.disconnect()

    def run_tick(
        self, user_audio: bytes, tick_number: Optional[int] = None
    ) -> TickResult:
        if not self.is_connected:
            raise RuntimeError(
                "Not connected to Apriel Realtime API. Call connect() first."
            )

        if tick_number is None:
            tick_number = self._tick_count
        self._tick_count = tick_number + 1

        try:
            return self._bg_loop.run_coroutine(
                self._async_run_tick(user_audio, tick_number),
                timeout=self.tick_duration_ms / 1000
                + DEFAULT_AUDIO_NATIVE_TICK_TIMEOUT_BUFFER,
            )
        except Exception as exc:
            logger.error(f"Error in run_tick (tick={tick_number}): {exc}")
            raise

    def send_tool_result(
        self,
        call_id: str,
        result: str,
        request_response: bool = True,
        is_error: bool = False,
    ) -> None:
        if len(result) > self._tick_runner.max_text_chars:
            raise RuntimeError("Apriel tool result size limit exceeded")
        if len(self._pending_tool_results) >= self._tick_runner.max_state_entries:
            raise RuntimeError("Apriel pending tool result limit exceeded")
        super().send_tool_result(call_id, result, request_response, is_error)

    def clear_buffers(self) -> None:
        super().clear_buffers()
        self._tick_runner.reset()
        self._usage_response_ids = set()

    async def _execute_tick(
        self,
        user_audio: bytes,
        tick_number: int,
        result: TickResult,
        tick_start: float,
    ) -> None:
        # The base template owns FIFO carryover, transcript advancement, timing,
        # and usage. Apriel only supplies event processing and interruption cuts.
        self._tick_runner.buffered_agent_audio = self._buffered_agent_audio
        self._tick_runner.utterance_transcripts = self._utterance_transcripts
        try:
            await self._tick_runner.execute_tick(user_audio, result, tick_start)
        finally:
            self._record_response_usage(result)

    def _record_response_usage(self, result: TickResult) -> None:
        """Record each response's usage once, including failed tick attempts."""
        for event in result.events:
            if (
                not isinstance(event, AprielRealtimeEvent)
                or event.type != "response.done"
                or not event.usage
            ):
                continue
            identity = event.response_id or event.event_id
            if identity is not None and identity in self._usage_response_ids:
                continue
            self.record_usage(
                UsageRecord.from_openai_realtime_usage(
                    event.usage,
                    provider="apriel",
                    model=self.model,
                    scope_id=event.response_id,
                )
            )
            if identity is not None:
                self._usage_response_ids.add(identity)

    async def _flush_pending_tool_results(self) -> None:
        await self._tick_runner.flush_tool_results(self._pending_tool_results)
