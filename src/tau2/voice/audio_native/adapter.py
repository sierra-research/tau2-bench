"""Abstract base classes and factory for audio native adapters.
DiscreteTimeAdapter: Tick-based pattern for discrete-time simulation.
   - run_tick() as the primary method
   - Audio time is the primary clock
   - Used by DiscreteTimeAudioNativeAgent

create_adapter(): Factory function that validates parameters and constructs
   the appropriate adapter subclass for a given provider.
"""

import asyncio
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable, List, Optional, Tuple

from loguru import logger

from tau2.config import (
    DEFAULT_AUDIO_NATIVE_REASONING_EFFORT,
    DEFAULT_AUDIO_NATIVE_VOIP_PACKET_INTERVAL_MS,
    DEFAULT_SEND_AUDIO_INSTANT,
    TELEPHONY_ULAW_SILENCE,
    resolve_audio_native_model,
)
from tau2.data_model.audio import TELEPHONY_AUDIO_FORMAT, AudioFormat
from tau2.data_model.usage import UsageRecord
from tau2.environment.tool import Tool
from tau2.voice.audio_native.tick_result import (
    TickResult,
    UtteranceTranscript,
    buffer_excess_audio,
    get_proportional_transcript,
)

if TYPE_CHECKING:
    from tau2.data_model.live_config import LiveConfig
    from tau2.voice.audio_native.avartha_pipecat.config import AvarthaPipecatConfig


class DiscreteTimeAdapter(ABC):
    """Abstract base class for discrete-time audio native adapters.

    This adapter pattern is designed for discrete-time simulation where:
    - Audio time is the primary clock (not wall-clock time)
    - Interaction happens in fixed-duration "ticks"
    - Each tick: send user audio, receive agent audio (capped to tick duration)

    The primary method is run_tick(), which handles one tick of the simulation.

    Attributes:
        tick_duration_ms: Duration of each tick in milliseconds.
        audio_format: Audio format for the external interface (user audio in,
            agent audio out). Defaults to telephony (8kHz μ-law).
        bytes_per_tick: Maximum agent audio bytes per tick, derived from
            tick_duration_ms and audio_format.

    Usage:
        adapter = SomeAdapter(tick_duration_ms=200)
        adapter.connect(system_prompt, tools, vad_config, modality="audio")

        for tick in range(max_ticks):
            result = adapter.run_tick(user_audio_bytes, tick_number=tick)
            # result.get_played_agent_audio() - padded to exactly bytes_per_tick
            # result.agent_audio_data - raw audio (for speech detection)
            # result.proportional_transcript - text for this tick
            # result.events - all API events received

        adapter.disconnect()
    """

    def __init__(
        self,
        tick_duration_ms: int,
        audio_format: Optional[AudioFormat] = None,
        send_audio_instant: bool = DEFAULT_SEND_AUDIO_INSTANT,
    ):
        """Initialize the adapter.

        Args:
            tick_duration_ms: Duration of each tick in milliseconds. Must be > 0.
            audio_format: Audio format for the external interface. Defaults to
                telephony (8kHz μ-law). Subclasses may pass a different format
                if their provider uses a non-telephony external format.
            send_audio_instant: If True, send all audio in one call per tick.
                If False, send in VoIP-style 20ms chunks with sleeps.

        Raises:
            ValueError: If tick_duration_ms is <= 0.
        """
        if tick_duration_ms <= 0:
            raise ValueError(f"tick_duration_ms must be > 0, got {tick_duration_ms}")

        self.tick_duration_ms = tick_duration_ms
        self.audio_format = audio_format or TELEPHONY_AUDIO_FORMAT
        self.bytes_per_tick = int(
            self.audio_format.bytes_per_second * tick_duration_ms / 1000
        )
        self.send_audio_instant = send_audio_instant
        self.realtime_pacing = False
        # Providers with their own clock keep ownership of the tick anchor.
        self._clock_audio_packets = False
        self._packet_end = 0.0
        self._packet_guard = 0.0
        self.packet_rebases = 0
        self.packet_rebase_seconds = 0.0
        self._tick_broken = False
        self._next_tick_start: float | None = None
        self._voip_interval_ms = DEFAULT_AUDIO_NATIVE_VOIP_PACKET_INTERVAL_MS

        # Shared tick state (managed by _async_run_tick template)
        self._tick_count: int = 0
        self._cumulative_user_audio_ms: int = 0
        self._buffered_agent_audio: List[Tuple[bytes, Optional[str]]] = []
        self._utterance_transcripts: dict[str, UtteranceTranscript] = {}
        self._current_item_id: Optional[str] = None
        self._skip_item_id: Optional[str] = None
        self._pending_tool_results: List[Tuple] = []

        # Optional item-ID mapping (used by Nova where audio and text have
        # different content IDs). Subclasses that need it should populate this
        # dict; get_proportional_transcript will forward it automatically.
        self._item_id_map: Optional[dict[str, str]] = None

        # Usage ledger. Survives disconnect() (which only clears tick buffers)
        # so the orchestrator can collect usage after the agent is stopped.
        self._usage_records: List[UsageRecord] = []
        self._tick_usage_buffer: List[UsageRecord] = []
        self._current_tick_number: Optional[int] = None

    @abstractmethod
    def connect(
        self,
        system_prompt: str,
        tools: List[Tool],
        vad_config: Any,
        modality: str = "audio",
    ) -> None:
        """Connect to the API and configure the session.

        Args:
            system_prompt: System prompt for the agent.
            tools: List of tools the agent can use.
            vad_config: VAD configuration (e.g., OpenAIVADConfig).
            modality: "audio" for full audio, "audio_in_text_out" for audio input only.
        """
        raise NotImplementedError

    @abstractmethod
    def disconnect(self) -> None:
        """Disconnect from the API and clean up resources."""
        raise NotImplementedError

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Check if the adapter is connected to the API."""
        raise NotImplementedError

    @abstractmethod
    def run_tick(
        self,
        user_audio: bytes,
        tick_number: Optional[int] = None,
    ) -> TickResult:
        """Run one tick of the simulation.

        Subclasses implement this to bridge sync/async (e.g., via BackgroundAsyncLoop).
        The async work should delegate to _async_run_tick() which provides the
        shared tick lifecycle (buffering, transcript, etc.).

        Args:
            user_audio: User audio bytes for this tick (in audio_format encoding).
            tick_number: Optional tick number for logging/tracking.

        Returns:
            TickResult with capped audio, proportional transcript, events.
        """
        raise NotImplementedError

    def send_tool_result(
        self,
        call_id: str,
        result: str,
        request_response: bool = True,
        is_error: bool = False,
    ) -> None:
        """Queue a tool result to be sent in the next tick."""
        self._pending_tool_results.append((call_id, result, request_response, is_error))
        logger.debug(f"Queued tool result for call_id={call_id}")

    def clear_buffers(self) -> None:
        """Reset all internal tick state.

        Note: the usage ledger is deliberately NOT cleared — usage must
        survive disconnect() so it can be collected at simulation end.
        """
        self._buffered_agent_audio.clear()
        self._next_tick_start = None
        self._packet_end = self._packet_guard = 0.0
        self.packet_rebases = 0
        self.packet_rebase_seconds = 0.0
        self._tick_broken = False
        self._utterance_transcripts.clear()
        self._pending_tool_results.clear()
        self._skip_item_id = None

    # -----------------------------------------------------------------------
    # Usage tracking
    # -----------------------------------------------------------------------

    def record_usage(self, record: UsageRecord) -> None:
        """Record a usage observation from the provider.

        Appends to the session ledger (returned by get_usage_records) and to
        the current tick's buffer (drained into TickResult.usage_records).
        """
        if record.tick_number is None:
            record.tick_number = self._current_tick_number
        self._usage_records.append(record)
        self._tick_usage_buffer.append(record)

    def get_usage_records(self) -> List[UsageRecord]:
        """All usage records collected over the adapter's lifetime.

        Safe to call after disconnect(). Subclasses may override to append
        live counters (e.g. LiveKit's cumulative STT audio meter).
        """
        return list(self._usage_records)

    # -----------------------------------------------------------------------
    # Tick lifecycle template
    # -----------------------------------------------------------------------

    async def _async_run_tick(self, user_audio: bytes, tick_number: int) -> TickResult:
        """Template method for the tick lifecycle.

        Handles shared pre/post processing around _execute_tick():
        - Flush pending tool results
        - Create TickResult with timing info
        - Prepend buffered audio from previous tick
        - Call _execute_tick() for provider-specific work
        - Cap audio to bytes_per_tick, buffer excess
        - Compute proportional transcript
        - Update cumulative state

        Subclasses implement _execute_tick() and _flush_pending_tool_results().
        """
        if self._tick_broken:
            raise RuntimeError("Previous tick failed. Disconnect before reuse.")
        loop = asyncio.get_running_loop()
        tick_start = loop.time()
        period = self.tick_duration_ms / 1000
        if self.realtime_pacing:
            if self._next_tick_start is not None:
                tick_start = self._next_tick_start
            self._next_tick_start = tick_start + period
        self._current_tick_number = tick_number

        # 1. Include tool writes in the cost of this tick. Only the adapter
        # that owns the packet clock can discard a missed wall-clock phase.
        try:
            await self._flush_pending_tool_results()
        except (Exception, asyncio.CancelledError):
            if self._clock_audio_packets:
                # The socket may already have accepted a prefix of the batch.
                self._pending_tool_results.clear()
                self._tick_broken = True
            raise
        if self._clock_audio_packets:
            ready = max(loop.time(), self._packet_guard, tick_start)
            if ready >= tick_start + period:
                self.packet_rebases += 1
                self.packet_rebase_seconds += ready - tick_start
                tick_start = ready
            self._next_tick_start = tick_start + period
            # Recover at most one packet per tick and at most 10% of its time.
            recovery = min(period / 10, self._voip_interval_ms / 1000)
            self._packet_end = max(tick_start + period, ready + period - recovery)

        # 2. Create tick result
        result = TickResult(
            tick_number=tick_number,
            audio_sent_bytes=len(user_audio),
            audio_sent_duration_ms=(
                len(user_audio) / self.audio_format.bytes_per_second
            )
            * 1000,
            user_audio_data=user_audio,
            cumulative_user_audio_at_tick_start_ms=self._cumulative_user_audio_ms,
            bytes_per_tick=self.bytes_per_tick,
            bytes_per_second=self.audio_format.bytes_per_second,
            silence_byte=TELEPHONY_ULAW_SILENCE,
        )

        # 3. Prepend buffered audio from previous tick
        result.agent_audio_chunks = self._buffered_agent_audio
        self._buffered_agent_audio = []

        # 4. Carry over skip state
        result.skip_item_id = self._skip_item_id

        # 5. Provider-specific: send audio, receive events, process events
        await self._execute_tick(user_audio, tick_number, result, tick_start)

        # 6. Record simulation timing
        result.tick_sim_duration_ms = result.audio_sent_duration_ms

        # 7. Cap audio to bytes_per_tick, buffer excess for next tick
        self._buffered_agent_audio = buffer_excess_audio(result, self.bytes_per_tick)

        # 8. Compute proportional transcript
        result.proportional_transcript = get_proportional_transcript(
            result.agent_audio_chunks,
            self._utterance_transcripts,
            item_id_map=self._item_id_map,
        )

        # 9. Update skip state for next tick
        self._skip_item_id = result.skip_item_id

        # 9b. Drain usage records reported during this tick
        if self._tick_usage_buffer:
            result.usage_records.extend(self._tick_usage_buffer)
            self._tick_usage_buffer.clear()

        # 10. Update cumulative user audio tracking
        self._cumulative_user_audio_ms += int(result.audio_sent_duration_ms)

        # 11. Enforce minimum tick duration (safety net)
        elapsed = asyncio.get_running_loop().time() - tick_start
        remaining = (self.tick_duration_ms / 1000) - elapsed
        if remaining > 0:
            await asyncio.sleep(remaining)

        logger.info(f"Tick {tick_number} completed:\n{result.summary()}")
        return result

    @abstractmethod
    async def _execute_tick(
        self,
        user_audio: bytes,
        tick_number: int,
        result: TickResult,
        tick_start: float,
    ) -> None:
        """Provider-specific tick execution. Mutate result in place.

        Args:
            user_audio: User audio bytes (in external format).
            tick_number: Current tick number.
            result: TickResult to populate with events, audio, etc.
            tick_start: asyncio loop time when the tick started. Use this
                to compute remaining time for receive_events_for_duration().

        Responsibilities:
        - Convert audio format if needed
        - Send audio to provider API
        - Receive events for the remaining tick duration
        - Process events (append to result.agent_audio_chunks,
          result.tool_calls, result.vad_events, result.events)
        - Track utterance transcripts via self._utterance_transcripts
        - Set result.was_truncated and result.skip_item_id on barge-in
        """
        raise NotImplementedError

    @abstractmethod
    async def _flush_pending_tool_results(self) -> None:
        """Send all pending tool results to the provider.

        Called at the start of each tick. Provider-specific because each
        API has different batching semantics (e.g., Gemini batches all
        results in one call, others send individually).

        After sending, clear self._pending_tool_results.
        """
        raise NotImplementedError

    # -----------------------------------------------------------------------
    # Shared helpers
    # -----------------------------------------------------------------------

    async def _send_audio_chunked(
        self,
        audio: bytes,
        send_fn: Callable[[bytes], Awaitable[None]],
        chunk_size: int,
    ) -> None:
        """Send audio either instantly or in VoIP-style chunks.

        Args:
            audio: Audio bytes to send (in provider's format).
            send_fn: Async callable that sends a chunk to the provider.
            chunk_size: Bytes per chunk when using VoIP-style sending.
        """
        if not audio:
            return
        if self.send_audio_instant:
            await send_fn(audio)
            return

        interval = self._voip_interval_ms / 1000
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not self._clock_audio_packets:
            # Existing providers own their cadence and receive windows.
            for offset in range(0, len(audio), chunk_size):
                await send_fn(audio[offset : offset + chunk_size])
                await asyncio.sleep(interval)
            return

        loop = asyncio.get_running_loop()
        start = max(loop.time(), self._packet_guard)
        duration = len(audio) / chunk_size * interval
        end = max(self._packet_end, start + duration - min(interval, duration / 10))
        if self._next_tick_start is None:
            end = start + duration
        # A short final packet consumes only its share of the media period.
        # Start times are absolute. After a stall, spread the remaining audio
        # out instead of streaming a backlog at twice the negotiated rate.
        origin = 0
        for offset in range(0, len(audio), chunk_size):
            fraction = (offset - origin) / (len(audio) - origin)
            due = max(start + fraction * (end - start), self._packet_guard)
            while (delay := due - loop.time()) > 0:
                await asyncio.sleep(delay)
            packet = audio[offset : offset + chunk_size]
            actual = loop.time()
            await send_fn(packet)
            finished = loop.time()
            span = len(packet) / chunk_size * interval
            self._packet_guard = actual + 0.8 * span
            if finished - actual >= interval:
                self._packet_guard = finished + 0.5 * span
            if finished - due >= interval:
                # Do not penalize a slow writer with another full sleep.
                # Keep separation from its actual completion across ticks.
                origin = offset + len(packet)
                start = self._packet_guard
                end = max(end, start + (len(audio) - origin) / chunk_size * interval)

        while (delay := max(end, self._packet_guard) - loop.time()) > 0:
            await asyncio.sleep(delay)


# ---------------------------------------------------------------------------
# Adapter factory
# ---------------------------------------------------------------------------

# Providers where the model is determined by the endpoint, not a parameter
_PROVIDERS_WITH_ENDPOINT_DETERMINED_MODEL: tuple[str, ...] = ()


# Provider settings that reach the adapter outside the run config (environment
# variables) and change the simulation, each with the types its value may take.
# A run records them in ``agent_info.llm_args``; the saved record is checked for
# this shape.
RUN_SETTINGS: dict[str, dict[str, tuple[type, ...]]] = {
    "smallest": {"transcript_reveal_cps": (int, float)},
    "atoms": {"endpoint": (str, type(None)), "bot": (dict, type(None))},
}


def provider_run_settings(provider: str) -> Optional[dict]:
    """The provider's effective settings when a run starts (see ``RUN_SETTINGS``)."""
    if provider == "smallest":
        from tau2.voice.audio_native.smallest.pacing import run_settings

        return run_settings()
    if provider == "atoms":
        from tau2.voice.audio_native.atoms.discrete_time_adapter import run_settings

        return run_settings()
    return None


def recorded_run_settings(provider: str, saved: Optional[dict]) -> Optional[dict]:
    """What a saved run's ``agent_info.llm_args`` must equal for ``provider``.

    The saved record itself when it is complete (every key of ``RUN_SETTINGS``,
    each of its declared types, never a bool standing in for a number), or None,
    as runs made before the settings were recorded saved; otherwise the keys it
    should have carried, so a comparison with the saved value fails.
    """
    keys = RUN_SETTINGS.get(provider)
    if keys is None or saved is None:
        return None
    if set(saved) == set(keys) and all(
        isinstance(saved[key], types) and not isinstance(saved[key], bool)
        for key, types in keys.items()
    ):
        return saved
    return dict.fromkeys(keys)


def create_adapter(
    provider: str,
    tick_duration_ms: int,
    send_audio_instant: bool = DEFAULT_SEND_AUDIO_INSTANT,
    model: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    audio_format: Optional[AudioFormat] = None,
    cascaded_config: Any = None,
    live_config: Optional["LiveConfig"] = None,
    trace_path: Optional[Path] = None,
    voice: Optional[str] = None,
    transcription_language: Optional[str] = None,
    language: Optional[str] = None,
    avartha_config: Optional["AvarthaPipecatConfig"] = None,
) -> Tuple[DiscreteTimeAdapter, str]:
    """Create a discrete-time adapter for the given provider.

    Validates parameter/provider compatibility, resolves the model default,
    constructs the appropriate adapter subclass, and returns both the adapter
    and the resolved model name.

    Args:
        provider: Provider identifier (openai, gemini, xai, nova, qwen,
            avartha_pipecat, phonic, apriel, smallest, resia_fullplex, livekit).
        tick_duration_ms: Duration of each tick in milliseconds.
        send_audio_instant: If True, send audio in one call per tick.
        model: Model identifier. If None, uses the provider's default.
        audio_format: Audio format for external communication. Defaults to
            telephony (8kHz μ-law).
        cascaded_config: Configuration for cascaded providers (livekit).
        live_config: Frontend and delegated backend configuration for OpenAI Live.
        trace_path: Optional private protocol trace for OpenAI Live.
        language: Resolved run language for supported provider hints. OpenAI
            input transcription retains its explicit transcription_language setting.
        avartha_config: Connection settings for a hosted Avartha agent.

    Returns:
        Tuple of (adapter, resolved_model).

    Raises:
        ValueError: If the provider is unknown.
    """
    if voice is not None and provider != "openai":
        raise ValueError(
            "voice override currently requires openai; Live uses live_config.voice"
        )
    # --- Resolve reasoning_effort default ---
    if reasoning_effort is None:
        reasoning_effort = DEFAULT_AUDIO_NATIVE_REASONING_EFFORT.get(provider)

    # --- Resolve model default ---
    if model is None:
        if provider == "livekit":
            from tau2.data_model.cascaded import CascadedConfig

            config = cascaded_config or CascadedConfig()
            model = config.llm.model
        else:
            model = resolve_audio_native_model(provider)
        logger.debug(
            f"No model provided, using default model for provider {provider}: {model}"
        )
    elif provider in _PROVIDERS_WITH_ENDPOINT_DETERMINED_MODEL:
        logger.warning(
            f"model='{model}' was provided but the '{provider}' provider's model "
            f"is determined by its endpoint — the provided model will be ignored."
        )

    # --- Construct adapter ---
    adapter: DiscreteTimeAdapter
    if provider == "launa":
        from tau2.voice.audio_native.launa.discrete_time_adapter import (
            DiscreteTimeLaunaAdapter,
        )

        adapter = DiscreteTimeLaunaAdapter(
            tick_duration_ms=tick_duration_ms,
            send_audio_instant=send_audio_instant,
            model=model,
            reasoning_effort=reasoning_effort,
            audio_format=audio_format,
        )
    elif provider == "openai":
        from tau2.voice.audio_native.openai.discrete_time_adapter import (
            DiscreteTimeOpenAIAdapter,
        )

        adapter = DiscreteTimeOpenAIAdapter(
            voice=voice,
            transcription_language=transcription_language,
            tick_duration_ms=tick_duration_ms,
            send_audio_instant=send_audio_instant,
            model=model,
            reasoning_effort=reasoning_effort,
            audio_format=audio_format,
        )
    elif provider == "openai_live":
        from tau2.voice.audio_native.openai.live_adapter import (
            DiscreteTimeOpenAILiveAdapter,
        )

        if live_config is None:
            raise ValueError("openai_live requires live_config with a backend model")
        adapter = DiscreteTimeOpenAILiveAdapter(
            tick_duration_ms=tick_duration_ms,
            model=model,
            config=live_config,
            reasoning_effort=reasoning_effort,
            send_audio_instant=send_audio_instant,
            audio_format=audio_format,
            trace_path=trace_path,
        )
    elif provider == "gemini":
        from tau2.voice.audio_native.gemini.discrete_time_adapter import (
            DiscreteTimeGeminiAdapter,
        )

        adapter = DiscreteTimeGeminiAdapter(
            language=language,
            tick_duration_ms=tick_duration_ms,
            send_audio_instant=send_audio_instant,
            model=model,
            reasoning_effort=reasoning_effort,
        )
    elif provider == "xai":
        from tau2.voice.audio_native.xai.discrete_time_adapter import (
            DiscreteTimeXAIAdapter,
        )

        adapter = DiscreteTimeXAIAdapter(
            language=language,
            tick_duration_ms=tick_duration_ms,
            send_audio_instant=send_audio_instant,
            model=model,
            reasoning_effort=reasoning_effort,
        )
    elif provider == "nova":
        from tau2.voice.audio_native.nova.discrete_time_adapter import (
            DiscreteTimeNovaAdapter,
        )

        adapter = DiscreteTimeNovaAdapter(
            tick_duration_ms=tick_duration_ms,
            send_audio_instant=send_audio_instant,
            model=model,
            reasoning_effort=reasoning_effort,
        )
    elif provider == "qwen":
        from tau2.voice.audio_native.qwen.discrete_time_adapter import (
            DiscreteTimeQwenAdapter,
        )

        adapter = DiscreteTimeQwenAdapter(
            tick_duration_ms=tick_duration_ms,
            send_audio_instant=send_audio_instant,
            model=model,
            reasoning_effort=reasoning_effort,
        )
    elif provider == "avartha_pipecat":
        from tau2.voice.audio_native.avartha_pipecat.discrete_time_adapter import (
            DiscreteTimeAvarthaPipecatAdapter,
        )

        adapter = DiscreteTimeAvarthaPipecatAdapter(
            tick_duration_ms=tick_duration_ms,
            send_audio_instant=send_audio_instant,
            model=model,
            reasoning_effort=reasoning_effort,
            audio_format=audio_format,
            avartha_config=avartha_config,
            language=language,
        )
    elif provider == "atoms":
        from tau2.voice.audio_native.atoms.discrete_time_adapter import (
            DiscreteTimeAtomsAdapter,
        )

        adapter = DiscreteTimeAtomsAdapter(
            tick_duration_ms=tick_duration_ms,
            send_audio_instant=send_audio_instant,
            model=model,
            reasoning_effort=reasoning_effort,
            audio_format=audio_format,
        )
    elif provider == "phonic":
        from tau2.voice.audio_native.phonic.discrete_time_adapter import (
            DiscreteTimePhonicAdapter,
        )

        adapter = DiscreteTimePhonicAdapter(
            tick_duration_ms=tick_duration_ms,
            send_audio_instant=send_audio_instant,
            model=model,
            reasoning_effort=reasoning_effort,
            language=language,
        )
    elif provider == "resia_fullplex":
        from tau2.voice.audio_native.resia_fullplex.discrete_time_adapter import (
            DiscreteTimeResiaFullplexAdapter,
        )

        adapter = DiscreteTimeResiaFullplexAdapter(
            tick_duration_ms=tick_duration_ms,
            model=model,
            backend_model=live_config.backend_model if live_config else None,
            reasoning_effort=reasoning_effort,
            send_audio_instant=send_audio_instant,
            audio_format=audio_format,
            trace_path=trace_path,
        )
    elif provider == "apriel":
        from tau2.voice.audio_native.apriel.discrete_time_adapter import (
            DiscreteTimeAprielAdapter,
        )

        adapter = DiscreteTimeAprielAdapter(
            tick_duration_ms=tick_duration_ms,
            send_audio_instant=send_audio_instant,
            model=model,
            reasoning_effort=reasoning_effort,
            audio_format=audio_format,
        )
    elif provider == "smallest":
        from tau2.voice.audio_native.smallest.discrete_time_adapter import (
            DiscreteTimeSmallestAdapter,
        )

        adapter = DiscreteTimeSmallestAdapter(
            tick_duration_ms=tick_duration_ms,
            send_audio_instant=send_audio_instant,
            model=model,
            reasoning_effort=reasoning_effort,
            audio_format=audio_format,
        )
    elif provider == "livekit":
        from tau2.data_model.cascaded import CascadedConfig
        from tau2.voice.audio_native.livekit.discrete_time_adapter import (
            LiveKitCascadedAdapter,
        )

        config = cascaded_config or CascadedConfig()
        adapter = LiveKitCascadedAdapter(
            tick_duration_ms=tick_duration_ms,
            cascaded_config=config,
            send_audio_instant=send_audio_instant,
            audio_format=audio_format,
        )
    else:
        raise ValueError(f"Unknown provider: {provider}")

    return adapter, model
