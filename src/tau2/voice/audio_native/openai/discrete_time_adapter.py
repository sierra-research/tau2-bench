"""Discrete-time adapter for OpenAI Realtime API.

Provides a tick-based interface for the OpenAI Realtime API using the
shared DiscreteTimeAdapter template method for tick lifecycle management.

Speech onset interrupts playback by default. An explicit cancellation can
also stop buffered audio for one response independently of speech detection.

Usage:
    adapter = DiscreteTimeOpenAIAdapter(
        tick_duration_ms=200,
        send_audio_instant=False,
    )
    adapter.connect(system_prompt, tools, vad_config)

    for tick in range(max_ticks):
        result = adapter.run_tick(user_audio_bytes, tick_number=tick)

    adapter.disconnect()
"""

import asyncio
import base64
import json
from collections import deque
from typing import Any, List, Optional

from loguru import logger
from pydantic import PrivateAttr

from tau2.config import (
    DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT,
    DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT,
    DEFAULT_AUDIO_NATIVE_TICK_TIMEOUT_BUFFER,
    DEFAULT_OPENAI_VAD_THRESHOLD,
)
from tau2.data_model.audio import AudioFormat
from tau2.data_model.message import ToolCall
from tau2.data_model.usage import UsageRecord
from tau2.environment.tool import Tool
from tau2.voice.audio_native.adapter import DiscreteTimeAdapter
from tau2.voice.audio_native.async_loop import BackgroundAsyncLoop
from tau2.voice.audio_native.openai.events import (
    AudioDeltaEvent,
    AudioDoneEvent,
    AudioTranscriptDeltaEvent,
    AudioTranscriptDoneEvent,
    ContentPartAddedEvent,
    FunctionCallArgumentsDoneEvent,
    OutputItemAddedEvent,
    OutputItemDoneEvent,
    ResponseDoneEvent,
    SpeechStartedEvent,
    SpeechStoppedEvent,
)
from tau2.voice.audio_native.openai.provider import (
    OpenAIRealtimeProvider,
    OpenAIVADConfig,
    OpenAIVADMode,
)
from tau2.voice.audio_native.tick_result import (
    TickResult,
    UtteranceTranscript,
    audio_bytes_by_item,
)


class _RealtimeTranscript(UtteranceTranscript):
    """Estimate text within a span whose audio and text have both advanced.

    Delta events have no shared word timestamps. A text-only batch must
    not stretch new text over audio we already know how to render. Likewise,
    audio arriving early must not dilute previously paired text. Keep just
    the span endpoints that playback has not passed yet.
    """

    _bounds: deque[tuple[int, int]] = PrivateAttr(
        default_factory=lambda: deque([(0, 0)])
    )

    _last_fragment_start: int = PrivateAttr(default=0)
    _prior_signal_end: int = PrivateAttr(default=0)
    _prior_text_end: int = PrivateAttr(default=0)
    _cut_text_end: int | None = PrivateAttr(default=None)
    item_status: str | None = None
    response_status: str | None = None
    audio_ended: bool = False
    # Providers with authoritative final text need no OpenAI status event.
    # Final text does not imply that the audio stream itself has closed.
    final_transcript: bool = False

    # Keep all positions in wire bytes. A pause costs time inside a paired
    # span, but cannot start the next span or own a history correction.
    # Retain only the last audible tick's internal boundaries for late text.
    _run_ends: list[int] = PrivateAttr(default_factory=list)
    _run_splits: list[int] = PrivateAttr(default_factory=list)
    _run_origin: int = PrivateAttr(default=0)
    _span_start: int = PrivateAttr(default=0)
    _received_signal_end: int = PrivateAttr(default=0)
    _played_signal_end: int = PrivateAttr(default=0)
    _input_tail: bytes = PrivateAttr(default=b"")
    _playback_tail: bytes = PrivateAttr(default=b"")

    @staticmethod
    def _signal_bounds(data: bytes, fmt: AudioFormat) -> tuple[int, int]:
        """Offsets of the first and past the last non-silent complete sample."""
        if fmt.is_pcm16:
            samples = memoryview(data)[: len(data) & ~1].cast("h")
            first = next((i for i, s in enumerate(samples) if s), None)
            if first is None:
                return 0, 0
            last = next(i for i in range(len(samples) - 1, -1, -1) if samples[i])
            return 2 * first, 2 * (last + 1)
        zeros = b"\x7f\xff" if fmt.is_ulaw else b"\xd5"
        return len(data) - len(data.lstrip(zeros)), len(data.rstrip(zeros))

    def receive_audio(self, data: bytes, fmt: AudioFormat) -> None:
        offset = self.audio_bytes_received - len(self._input_tail)
        self.add_audio(len(data))
        data = self._input_tail + data
        self._input_tail = data[-1:] if fmt.is_pcm16 and len(data) % 2 else b""
        start, end = self._signal_bounds(data, fmt)
        if end:
            if self._received_signal_end <= self._bounds[-1][0]:
                self._span_start = offset + start
            self._received_signal_end = offset + end

    def play_audio(self, data: bytes, fmt: AudioFormat, offset: int) -> bool:
        offset += self.audio_bytes_played - len(self._playback_tail)
        packet = self._playback_tail + data
        self._playback_tail = packet[-1:] if fmt.is_pcm16 and len(packet) % 2 else b""
        _, end = self._signal_bounds(packet, fmt)
        if end:
            self._played_signal_end = offset + end
        # A split PCM sample advances the interpolation only once complete.
        # Only its nonzero bytes actually sent in this tick can own a correction.
        return any(data) if fmt.is_pcm16 else bool(end)

    def _pair(self, end: int) -> None:
        audio, chars = self._bounds[-1]
        if self._span_start > audio:
            self._bounds.append((self._span_start, chars))
        self._bounds.append((self.audio_bytes_received - len(self._input_tail), end))

    def finish_item(self, status: str | None) -> None:
        """Latch an item's first terminal status before its response closes."""
        if (
            self.response_status is None
            and self.item_status is None
            and status in ("completed", "incomplete")
        ):
            self.item_status = status

    @property
    def confirmed(self) -> bool:
        """Item status governs that item. The parent is only a fallback."""
        if self.item_status is not None:
            return self.item_status == "completed"
        if self.response_status is not None:
            return self.response_status == "completed"
        return self.final_transcript and self.audio_bytes_received > 0

    def mark_cut(self, kept: int) -> None:
        """Seal only the pairs already observed at the interruption event.

        The consumer plays after the event loop drains. Events following
        speech_started in this very batch are already post-cut events.
        """
        audio, chars = self._bounds[-1]
        end = len(self.transcript_received)
        # A text-only arrival just before onset can describe media still
        # in flight. Do not assign it all to an older audio-only backlog.
        if (
            self._received_signal_end > audio
            and end > chars
            and (
                self._received_signal_end > self._prior_signal_end
                or self.audio_ended
                or self.confirmed
            )
        ):
            self._pair(end)
        elif (
            self._received_signal_end <= audio
            and self.audio_bytes_played + kept < self.audio_bytes_received
            and not self.confirmed
        ):
            # An unmatched suffix in the cut batch needs a media end.
            # A bare status does not establish which audio it describes.
            self._cut_text_end = self._prior_text_end

    def end_batch(self, *, stopped: bool, kept: int | None) -> str | None:
        """Seal paired spans and, if necessary, correct the last audible tick.

        The audio cursor advances after this method. If this tick will play
        some of the item, let that fragment carry the confirmed prefix.
        Otherwise replace only the previous audible fragment, even when the
        provider confirms completion several ticks after a local cut.
        """
        audio, chars = self._bounds[-1]
        end = len(self.transcript_received)
        # Whether the previous span is still playing says nothing about
        # how much audio this text describes. A text-only batch must not
        # seal an audio-only backlog while more media can still arrive.
        pending_text = (
            self._received_signal_end > audio
            and self._received_signal_end == self._prior_signal_end
            and not self.audio_ended
            and not self.confirmed
        )
        self._prior_signal_end = self._received_signal_end
        self._prior_text_end = end
        if self._cut_text_end is not None and not self.audio_ended:
            end = min(end, self._cut_text_end)

        # After the onset, accumulate without pairing until confirmation.
        # This includes the part of the cut batch after speech_started.
        if pending_text or (stopped and not self.confirmed):
            return None
        if end > chars:
            if self._received_signal_end > audio:
                self._pair(end)
            elif self.confirmed and chars:
                # Extend a paired span, never the initial silence boundary.
                self._bounds[-1] = (audio, end)

        if not self.confirmed or not self._played_signal_end:
            return None
        # A queued silent tail has no correction slot. If only silence
        # remains, apply late text to the previous runs before this tick.
        if self._played_signal_end < self._received_signal_end and (
            kept or not stopped
        ):
            return None
        self._update_splits()
        limit = self._played_char_limit()
        if limit <= self.transcript_chars_shown:
            return None
        self.transcript_chars_shown = limit
        return self.transcript_received[self._last_fragment_start : limit]

    def start_runs(self, ends: list[int]) -> list[int]:
        """Keep cut points for a late correction of this audible tick only."""
        self._run_origin = self.transcript_chars_shown
        self._run_ends = ends[:-1]
        self._run_splits = [0] * len(self._run_ends)
        self._update_splits()
        return self._run_splits.copy()

    def _update_splits(self) -> None:
        # Use the full paired span denominator at an A-B-A boundary.
        # Dividing by just the kept prefix leaks text on partial cuts.
        for i, point in enumerate(self._run_ends):
            if point > self._bounds[0][0]:
                self._run_splits[i] = max(
                    0, self._limit_at(point, point) - self._run_origin
                )

    def _played_char_limit(self) -> int:
        """Map playback to text, allowing a confirmed silent tail to be cut."""
        played = self._played_signal_end
        wire = self.audio_bytes_played
        if self.confirmed and played and played == self._received_signal_end:
            wire = self.audio_bytes_received
        return self._limit_at(played, wire)

    def _limit_at(self, played: int, wire: int) -> int:
        # A successful close can repair any fully played span, even when
        # the span ends in silence and a later span was interrupted.
        complete = wire if self.confirmed else played
        while len(self._bounds) > 1 and self._bounds[1][0] <= complete:
            self._bounds.popleft()
        start, shown = self._bounds[0]
        if len(self._bounds) == 1 or played <= start:
            return shown
        end, limit = self._bounds[1]
        # Byte and character offsets are integers. Float ceil can expose
        # the next character on an exact boundary (e.g. 28 / 50 * 50).
        duration = end - start
        numerator = (played - start) * (limit - shown)
        return shown + (numerator + duration - 1) // duration

    def get_transcript_for_audio(self, audio_bytes_to_play: int) -> str:
        if not audio_bytes_to_play:
            return ""
        self.audio_bytes_played += audio_bytes_to_play
        self._last_fragment_start = self.transcript_chars_shown
        self.transcript_chars_shown = self._played_char_limit()
        return self.transcript_received[
            self._last_fragment_start : self.transcript_chars_shown
        ]


class DiscreteTimeOpenAIAdapter(DiscreteTimeAdapter):
    """Adapter for discrete-time simulation with OpenAI Realtime API.

    Uses the shared DiscreteTimeAdapter template for tick lifecycle.
    OpenAI-specific behavior: truncate_item on interruption.
    """

    def __init__(
        self,
        tick_duration_ms: int,
        send_audio_instant: bool = False,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        provider: Optional[OpenAIRealtimeProvider] = None,
        audio_format: Optional[AudioFormat] = None,
        voice: Optional[str] = None,
        transcription_language: Optional[str] = None,
    ):
        super().__init__(
            tick_duration_ms,
            audio_format=audio_format,
            send_audio_instant=send_audio_instant,
        )

        self._chunk_size = int(
            self.audio_format.bytes_per_second * self._voip_interval_ms / 1000
        )

        if model is not None and provider is not None:
            raise ValueError("model and provider cannot be provided together")

        self.voice = voice
        self.transcription_language = transcription_language
        self.model = model
        self.reasoning_effort = reasoning_effort
        self._provider = provider
        self._owns_provider = provider is None

        self._bg_loop = BackgroundAsyncLoop()
        self._connected = False
        self._interrupt_response = True
        self._response_by_item: dict[str, str] = {}
        # Concurrent responses can each be between audio packets.
        self._open_audio_by_response: dict[str, str] = {}
        self._stopped_responses: set[str] = set()
        # A local cut may still need late media to estimate played text.
        # A terminal response, in contrast, cannot produce any more media.
        self._closed_responses: set[str] = set()
        self._truncated_items: set[str] = set()
        # Per tick, keep item cursors and untimed cancellations in arrival order.
        self._pending_cuts: dict[str, int] = {}
        self._pending_cancellations: dict[str, None] = {}
        self._timed_prefix_chunks = 0
        self._seen_input_items: set[str] = set()
        self._cut_turn_id: str | None = None
        self._cut_turn_stopped = False

    @property
    def provider(self) -> OpenAIRealtimeProvider:
        if self._provider is None:
            self._provider = OpenAIRealtimeProvider(
                model=self.model,
                reasoning_effort=self.reasoning_effort,
                voice=self.voice,
                transcription_language=self.transcription_language,
            )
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

        if vad_config is None:
            vad_config = OpenAIVADConfig(
                mode=OpenAIVADMode.SERVER_VAD,
                threshold=DEFAULT_OPENAI_VAD_THRESHOLD,
            )

        self._bg_loop.start()

        try:
            self._bg_loop.run_coroutine(
                self._async_connect(system_prompt, tools, vad_config, modality),
                timeout=DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT,
            )
            self._connected = True
            logger.info(
                f"DiscreteTimeOpenAIAdapter connected to OpenAI Realtime API "
                f"(tick={self.tick_duration_ms}ms, bytes_per_tick={self.bytes_per_tick})"
            )
        except Exception as e:
            logger.error(f"Failed to connect to OpenAI Realtime API: {e}")
            # An unsuccessful session.update can leave an open WebSocket
            # attached to this loop. Release it before a later connect().
            self.disconnect()
            raise RuntimeError(f"Failed to connect to OpenAI Realtime API: {e}") from e

    async def _async_connect(self, system_prompt, tools, vad_config, modality) -> None:
        await self.provider.connect()
        await self.provider.configure_session(
            system_prompt=system_prompt,
            tools=tools,
            vad_config=vad_config,
            modality=modality,
            audio_format=self.audio_format,
        )
        self._interrupt_response = getattr(vad_config, "interrupt_response", True)

    def clear_buffers(self) -> None:
        """Forget response ownership and cancellations between sessions."""
        super().clear_buffers()
        self._current_item_id = None
        self._response_by_item.clear()
        self._open_audio_by_response.clear()
        self._stopped_responses.clear()
        self._closed_responses.clear()
        self._truncated_items.clear()
        self._seen_input_items.clear()
        self._pending_cuts.clear()
        self._pending_cancellations.clear()
        self._timed_prefix_chunks = 0

    def disconnect(self) -> None:
        if not self._connected and not self._bg_loop.is_running:
            return

        if self._bg_loop.is_running:
            try:
                self._bg_loop.run_coroutine(
                    self._async_disconnect(),
                    timeout=DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT,
                )
            except Exception as e:
                logger.warning(f"Error during disconnect: {e}")
                if self._owns_provider:
                    self._provider = None

        self._bg_loop.stop()
        self._connected = False
        self._tick_count = 0
        self._cumulative_user_audio_ms = 0
        self.clear_buffers()
        logger.info("DiscreteTimeOpenAIAdapter disconnected")

    async def _async_disconnect(self) -> None:
        if self._owns_provider and self._provider is not None:
            await self.provider.disconnect()

    def run_tick(
        self, user_audio: bytes, tick_number: Optional[int] = None
    ) -> TickResult:
        if not self.is_connected:
            raise RuntimeError(
                "Not connected to OpenAI Realtime API. Call connect() first."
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
        except Exception as e:
            logger.error(f"Error in run_tick (tick={tick_number}): {e}")
            raise

    def _prepare_transcript_playback(self, result: TickResult) -> None:
        # The shared tick loop has already discarded interrupted and overflow
        # bytes. Only each item's actual contribution can authorize its text.
        offsets: dict[str, int] = {}
        runs: list[str] = []
        ends: dict[str, list[int]] = {}
        for data, key in result.agent_audio_chunks:
            tracker = self._utterance_transcripts.get(key)
            if not key or not isinstance(tracker, _RealtimeTranscript):
                continue
            offset = offsets.get(key, 0)
            offsets[key] = offset + len(data)
            if not tracker.play_audio(data, self.audio_format, offset):
                continue
            if runs and runs[-1] == key:
                ends[key][-1] = tracker._played_signal_end
            else:
                runs.append(key)
                ends.setdefault(key, []).append(tracker._played_signal_end)
        if runs != result.item_ids:
            result.transcript_audible_items = runs
        # If a confirmation arrives on a gap, for_history can turn pending
        # text into a correction even while later speech is still buffered.
        # Refresh the previous tick's character offsets for that path too.
        for key in offsets.keys() - ends.keys():
            tracker = self._utterance_transcripts[key]
            if tracker.confirmed and tracker._run_ends:
                tracker._update_splits()
                result.transcript_revision_splits[key] = tracker._run_splits.copy()
        for key, points in ends.items():
            tracker = self._utterance_transcripts[key]
            splits = tracker.start_runs(points)
            if splits:
                result.transcript_splits[key] = splits

    async def _flush_pending_tool_results(self) -> None:
        for (
            call_id,
            result_str,
            request_response,
            _is_error,
        ) in self._pending_tool_results:
            await self.provider.send_tool_result(call_id, result_str, request_response)
        self._pending_tool_results.clear()

    async def _execute_tick(
        self,
        user_audio: bytes,
        tick_number: int,
        result: TickResult,
        tick_start: float,
    ) -> None:
        """OpenAI-specific: send audio, receive events, process events."""

        async def receive_events():
            elapsed_so_far = asyncio.get_running_loop().time() - tick_start
            remaining = max(0.01, (self.tick_duration_ms / 1000) - elapsed_so_far)
            return await self.provider.receive_events_for_duration(remaining)

        _, events = await asyncio.gather(
            self._send_audio_chunked(
                user_audio, self.provider.send_audio, self._chunk_size
            ),
            receive_events(),
        )

        # Process the entire batch before any fallible truncate send. A timed
        # speech onset takes precedence over an untimed cancellation for the
        # same response, regardless of notification order within this tick.
        self._pending_cuts.clear()
        self._pending_cancellations.clear()
        self._timed_prefix_chunks = 0
        self._cut_turn_id = None
        self._cut_turn_stopped = False
        updated: set[str] = set()
        for event in events:
            # Keep the wire event for diagnostics, but never charge a response
            # twice or let a second terminal event cancel completed playback.
            if (
                isinstance(event, ResponseDoneEvent)
                and event.response_id in self._closed_responses
            ):
                result.events.append(event)
                continue
            await self._process_event(result, event)
            if item_id := getattr(event, "item_id", None):
                updated.add(item_id)
            if (
                isinstance(event, ResponseDoneEvent)
                and event.response_id
                and event.status in ("completed", "cancelled", "failed", "incomplete")
            ):
                self._closed_responses.add(event.response_id)
                # An explicit item outcome applies only to that item. Process
                # it before closing the response, even in a single batch.
                for key, owner in self._response_by_item.items():
                    if owner != event.response_id:
                        continue
                    updated.add(key)
                    tracker = self._utterance_transcripts.get(key)
                    if (
                        isinstance(tracker, _RealtimeTranscript)
                        and tracker.response_status is None
                    ):
                        tracker.finish_item(event.item_statuses.get(key))
                        tracker.response_status = event.status

        for response_id in self._pending_cancellations:
            self._drop_cancelled_audio(result, response_id)
        # Preserve both the raw adapter replacement and its incremental
        # suffix. Only the agent knows which media frames enter history.
        result._confirmed_deltas = {}
        for item_id in updated.union(self._pending_cuts):
            tracker = self._utterance_transcripts.get(item_id)
            if not isinstance(tracker, _RealtimeTranscript):
                continue
            shown = tracker.transcript_chars_shown
            revision = tracker.end_batch(
                stopped=item_id in self._truncated_items,
                kept=self._pending_cuts.get(item_id),
            )
            if revision is not None:
                result.transcript_revisions[item_id] = revision
                if tracker._run_splits:
                    result.transcript_revision_splits[item_id] = list(
                        tracker._run_splits
                    )
            if tracker.confirmed:
                result._confirmed_deltas[item_id] = tracker.transcript_received[
                    shown : tracker.transcript_chars_shown
                ]
        # Already confirmed audio can be buffered across several ticks.
        for item_id in result.item_ids:
            tracker = self._utterance_transcripts.get(item_id)
            if isinstance(tracker, _RealtimeTranscript) and tracker.confirmed:
                result._confirmed_deltas.setdefault(item_id, "")
        # The shared tick loop advances the transcript only after all events.
        for item_id, played_this_tick in self._pending_cuts.items():
            utterance = self._utterance_transcripts.get(item_id)
            earlier = utterance.audio_bytes_played if utterance else 0
            played_bytes = earlier + played_this_tick
            try:
                await self.provider.truncate_item(
                    item_id=item_id,
                    content_index=0,
                    audio_end_ms=played_bytes
                    * 1000
                    // self.audio_format.bytes_per_second,
                )
            except (Exception, asyncio.CancelledError):
                # Input was sent in full before any truncate. The failed tick
                # skips normal clock advancement, but the server clock did not.
                self._cumulative_user_audio_ms += int(result.audio_sent_duration_ms)
                raise

    def _interrupt_on_speech(
        self, result: TickResult, event: SpeechStartedEvent
    ) -> None:
        """Cut queued audio at the VAD position before distributing its text."""
        start_ms = event.audio_start_ms or 0
        previous = result.interruption_audio_start_ms
        # Duplicate notifications can also straddle a receive boundary.
        if event.item_id and event.item_id in self._seen_input_items:
            return
        # Within one tick require a matching stop and a later onset.
        if previous is not None and (
            not self._cut_turn_stopped or not event.item_id or start_ms <= previous
        ):
            return
        if event.item_id:
            self._seen_input_items.add(event.item_id)
        self._cut_turn_id = event.item_id
        self._cut_turn_stopped = False
        result.interruption_audio_start_ms = start_ms
        # A closed queue may fit entirely before the onset. Still protect
        # its bytes and remember the turn, even if there is no audio left.
        # A live part at the same boundary can still send more audio.
        if (
            not self._current_item_id
            and not self._open_audio_by_response
            and result.agent_audio_bytes <= result.interruption_offset_bytes
        ):
            self._timed_prefix_chunks = len(result.agent_audio_chunks)
            return
        queued = audio_bytes_by_item(result.agent_audio_chunks)
        # A live audio part can be between packets or still awaiting its
        # first packet. It may also be queued behind another item.
        active = dict.fromkeys(self._open_audio_by_response.values())
        if self._current_item_id:
            active[self._current_item_id] = None
        for item_id in active:
            queued.setdefault(item_id, 0)
        last_item_id = (
            next(reversed(active)) if active else result.agent_audio_chunks[-1][1]
        )
        self._open_audio_by_response.clear()
        self._current_item_id = None
        result.truncate_agent_audio(
            item_id=last_item_id,
            audio_start_ms=start_ms,
            cumulative_user_audio_at_tick_start_ms=result.cumulative_user_audio_at_tick_start_ms,
            bytes_per_tick=result.bytes_per_tick,
        )
        self._timed_prefix_chunks = len(result.agent_audio_chunks)
        kept = audio_bytes_by_item(result.agent_audio_chunks)
        for item_id, count in queued.items():
            if item_id in self._truncated_items:
                continue
            played = kept.get(item_id, 0)
            # An onset at the end of the queued data still stops a live stream.
            if played < count or item_id in active:
                self._mark_cut(item_id, played)
                if response_id := self._response_by_item.get(item_id):
                    self._stopped_responses.add(response_id)
                    self._pending_cancellations.pop(response_id, None)

    def _mark_cut(self, item_id: str, kept: int) -> None:
        """Capture one per-item boundary, before processing later events."""
        if item_id in self._truncated_items:
            return
        self._truncated_items.add(item_id)
        self._pending_cuts[item_id] = kept
        tracker = self._utterance_transcripts.get(item_id)
        if isinstance(tracker, _RealtimeTranscript):
            tracker.mark_cut(kept)

    def _drop_cancelled_audio(self, result: TickResult, response_id: str) -> None:
        """A standalone cancellation has no timestamp. Drop only its queued items."""
        # The timed onset has already established this tick's audible prefix,
        # even when the entire closed queue fit and no cut was necessary.
        # Chunks appended after that onset are still subject to cancellation.
        keep = result.agent_audio_chunks[: self._timed_prefix_chunks]
        heard = audio_bytes_by_item(keep)
        for chunk in result.agent_audio_chunks[self._timed_prefix_chunks :]:
            data, item_id = chunk
            if item_id and self._response_by_item.get(item_id) == response_id:
                self._mark_cut(item_id, heard.get(item_id, 0))
                result.truncated_audio_bytes += len(data)
            else:
                keep.append(chunk)
        if len(keep) != len(result.agent_audio_chunks):
            result.agent_audio_chunks = keep
            result.was_truncated = True
            result.truncation_applied = True

    def _accept_item_event(
        self, item_id: str | None, response_id: str | None, *, audio: bool = False
    ) -> bool:
        """Bind the first known owner and respect distinct media and item ends."""
        if response_id in self._closed_responses:
            return False
        if not item_id:
            return True
        owner = self._response_by_item.get(item_id)
        if owner in self._closed_responses or (
            owner and response_id and owner != response_id
        ):
            return False
        existing = self._utterance_transcripts.get(item_id)
        if isinstance(existing, _RealtimeTranscript) and (
            existing.item_status is not None
            or existing.response_status is not None
            or (audio and existing.audio_ended)
        ):
            return False
        if response_id and not owner:
            self._response_by_item[item_id] = response_id
        return True

    async def _process_event(self, result: TickResult, event: Any) -> None:
        """Process an OpenAI Realtime event."""
        result.events.append(event)

        if isinstance(event, (AudioDeltaEvent, AudioTranscriptDeltaEvent)):
            decoded = (
                base64.b64decode(event.delta)
                if isinstance(event, AudioDeltaEvent)
                else None
            )
            # An empty packet cannot own playback or a future correction.
            if decoded == b"":
                return
            item_id = event.item_id
            response_id = event.response_id
            if not self._accept_item_event(
                item_id, response_id, audio=decoded is not None
            ):
                if decoded:
                    result.truncated_audio_bytes += len(decoded)
                return
            if item_id and not response_id:
                response_id = self._response_by_item.get(item_id)
            stopped = (
                response_id in self._stopped_responses
                or item_id in self._truncated_items
                or (item_id is not None and item_id == result.skip_item_id)
            )
            if decoded is not None:
                if stopped:
                    result.truncated_audio_bytes += len(decoded)
                else:
                    result.skip_item_id = None
                    result.agent_audio_chunks.append((decoded, item_id))
                    self._current_item_id = item_id
                    if response_id and item_id:
                        self._open_audio_by_response[response_id] = item_id

            # Unplayed media may refine the denominator on confirmation,
            # but cannot create a new playback interval after the cut.
            if not item_id:
                return
            if stopped and item_id not in result.item_ids:
                # Count unheard media in the denominator even when its
                # packets arrive after a cut. Never put it back in the queue.
                tracker = self._utterance_transcripts.get(item_id)
                if isinstance(tracker, _RealtimeTranscript) and not tracker.confirmed:
                    if decoded:
                        tracker.receive_audio(decoded, self.audio_format)
                    else:
                        # A text-only suffix may arrive after the last sound.
                        # end_batch waits for an explicit successful close.
                        tracker.add_transcript(event.delta)
                return
            if item_id not in self._utterance_transcripts:
                self._utterance_transcripts[item_id] = _RealtimeTranscript(
                    item_id=item_id
                )
            tracker = self._utterance_transcripts[item_id]
            if decoded is not None:
                tracker.receive_audio(decoded, self.audio_format)
            else:
                tracker.add_transcript(event.delta)

        elif isinstance(event, OutputItemAddedEvent):
            # Bind an item even if later deltas omit the response ID. Wait for
            # an audio part before treating the item as active playback.
            self._accept_item_event(event.item_id, event.response_id)

        elif isinstance(event, ContentPartAddedEvent):
            if (
                event.part_type in {"audio", "output_audio"}
                and event.item_id
                and event.item_id not in self._truncated_items
                and self._accept_item_event(
                    event.item_id, event.response_id, audio=True
                )
            ):
                owner = self._response_by_item.get(event.item_id)
                if owner in self._stopped_responses:
                    return
                self._current_item_id = event.item_id
                if owner:
                    self._open_audio_by_response[owner] = event.item_id

        elif isinstance(event, SpeechStartedEvent):
            logger.debug(f"Speech started detected at {event.audio_start_ms}ms")
            result.vad_events.append("speech_started")
            if self._interrupt_response:
                self._interrupt_on_speech(result, event)

        elif isinstance(event, SpeechStoppedEvent):
            logger.debug(f"Speech stopped detected at {event.audio_end_ms}ms")
            result.vad_events.append("speech_stopped")
            if event.item_id and event.item_id == self._cut_turn_id:
                self._cut_turn_stopped = True

        elif isinstance(event, FunctionCallArgumentsDoneEvent):
            if event.call_id and event.name:
                try:
                    arguments = json.loads(event.arguments) if event.arguments else {}
                except json.JSONDecodeError:
                    arguments = {}

                tool_call = ToolCall(
                    id=event.call_id,
                    name=event.name,
                    arguments=arguments,
                )
                result.tool_calls.append(tool_call)
                logger.debug(f"Tool call detected: {event.name}({event.call_id})")

        elif isinstance(event, (AudioDoneEvent, OutputItemDoneEvent)):
            if not event.item_id or not self._accept_item_event(
                event.item_id, event.response_id
            ):
                return
            tracker = self._utterance_transcripts.get(event.item_id)
            # A terminal item can precede its first nonempty audio delta.
            if (
                tracker is None
                and event.item_id
                and (
                    isinstance(event, AudioDoneEvent)
                    or (event.item or {}).get("status") in ("completed", "incomplete")
                )
            ):
                tracker = _RealtimeTranscript(item_id=event.item_id)
                self._utterance_transcripts[event.item_id] = tracker
            if isinstance(tracker, _RealtimeTranscript):
                if isinstance(event, AudioDoneEvent):
                    tracker.audio_ended = True
                else:
                    tracker.finish_item((event.item or {}).get("status"))
            if event.item_id == self._current_item_id:
                self._current_item_id = None
            owner = self._response_by_item.get(event.item_id)
            if owner and self._open_audio_by_response.get(owner) == event.item_id:
                del self._open_audio_by_response[owner]
            logger.debug(f"Audio done for item {event.item_id}")

        elif isinstance(event, AudioTranscriptDoneEvent):
            logger.debug(f"Transcript done for item {event.item_id}")

        elif isinstance(event, ResponseDoneEvent):
            logger.debug("Response done")
            if event.response_id:
                self._open_audio_by_response.pop(event.response_id, None)
            if (
                event.response_id
                and self._current_item_id
                and self._response_by_item.get(self._current_item_id)
                == event.response_id
            ):
                self._current_item_id = None
            if event.usage:
                self.record_usage(
                    UsageRecord.from_openai_realtime_usage(
                        event.usage,
                        provider="openai",
                        model=self.model or self.provider.model,
                        scope_id=event.response_id,
                    )
                )
            if (
                event.status == "cancelled"
                and event.response_id
                and event.response_id not in self._stopped_responses
            ):
                self._stopped_responses.add(event.response_id)
                self._pending_cancellations[event.response_id] = None

        else:
            logger.debug(f"Event {event.type} received")
