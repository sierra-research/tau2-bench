"""Discrete-time adapter for the A.L.I.C.E. (Project Alicization) voice agent.

Bridges tau2's 8 kHz G.711 mu-law discrete-time ticks to an A.L.I.C.E.
realtime WebSocket endpoint while enforcing strict playback-aligned transcript
and speech-activity honesty:

1. **Played-audio transcript gating (`PlayedClauseTranscript`)**:
   A.L.I.C.E. streams audio clause-by-clause and emits each clause's transcript
   at clause onset. The adapter holds an open clause's text back until its
   audio byte span ``[start_byte, end_byte]`` is closed (by the next clause's
   onset or ``response.output_audio.done`` / ``response.done``), then releases
   words proportionally to audio bytes actually played on tau2's tick clock
   (bounded within at most one incoming audio chunk / tick).
2. **Exact barge-in truncation**:
   On ``input_audio_buffer.speech_started`` or ``response.cancelled``, all
   unplayed buffered audio is discarded, the active tick is truncated at
   ``audio_start_ms``, cumulative played milliseconds are reported via
   ``conversation.item.truncate``, and unspoken words are permanently dropped.
3. **Played-PCM speech detection (`mark_played_speech`)**:
   Each tick's ``contains_speech`` flag is computed from the actual played
   audio decoded to PCM16 (peak amplitude > 32, matching the Phonic and OpenAI
   Live adapters), so leading or trailing TTS silence is never counted as
   spoken latency.
4. **No artificial tick stretching**:
   The adapter never inserts synthetic sleeps or pauses to wait for pending
   model output beyond the tick's normal receive window.
"""

from __future__ import annotations

import asyncio
import audioop
import base64
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional

from loguru import logger

from tau2.config import (
    DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT,
    DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT,
    DEFAULT_AUDIO_NATIVE_TICK_TIMEOUT_BUFFER,
)
from tau2.data_model.audio import TELEPHONY_AUDIO_FORMAT, AudioFormat
from tau2.data_model.message import ToolCall
from tau2.environment.tool import Tool
from tau2.voice.audio_native.adapter import DiscreteTimeAdapter
from tau2.voice.audio_native.alice.provider import (
    ALICE_WS_URL_ENV,
    DEFAULT_ALICE_MODEL,
    AliceRealtimeProvider,
    sanitize_endpoint_url,
)
from tau2.voice.audio_native.async_loop import BackgroundAsyncLoop
from tau2.voice.audio_native.openai.events import (
    AudioDeltaEvent,
    AudioDoneEvent,
    AudioTranscriptDeltaEvent,
    AudioTranscriptDoneEvent,
    FunctionCallArgumentsDoneEvent,
    ResponseCancelledEvent,
    ResponseDoneEvent,
    SpeechStartedEvent,
    SpeechStoppedEvent,
)
from tau2.voice.audio_native.tick_result import TickResult
from tau2.voice.utils.transcript_utils import get_proportional_text

# Peak PCM16 amplitude above which played agent audio counts as speech
# (matches the Phonic and OpenAI Live adapters).
_SPEECH_PEAK_THRESHOLD = 32

# Conservative upper bound on English speaking rate (characters / second) used
# ONLY to cap text if an utterance is interrupted before its final audio frame
# arrives, so unplayed words are never released on a mid-stream cut.
_INTERRUPT_MAX_CPS = 14.0


def mark_played_speech(result: TickResult) -> None:
    """Classify the tick as speech from the agent audio actually played."""
    pcm = audioop.ulaw2lin(result.agent_audio_data, 2)
    result.contains_speech = bool(pcm) and audioop.max(pcm, 2) > _SPEECH_PEAK_THRESHOLD


def run_settings(env: Mapping[str, str] | None = None) -> dict:
    """Agent settings recorded in ``agent_info.llm_args`` (credentials stripped)."""
    env = os.environ if env is None else env
    return {"endpoint": sanitize_endpoint_url(env.get(ALICE_WS_URL_ENV))}


@dataclass
class _Clause:
    text: str
    start_byte: int
    end_byte: Optional[int] = None
    chars_shown: int = 0


class PlayedClauseTranscript:
    """Per-utterance transcript released strictly as its audio plays on tau2 ticks.

    Implements the ``get_transcript_for_audio(audio_bytes_to_play)`` protocol
    invoked by ``get_proportional_transcript``.
    """

    def __init__(self, item_id: str, bytes_per_second: int = 8000) -> None:
        self.item_id = item_id
        self.bytes_per_second = max(1, int(bytes_per_second))
        self.audio_bytes_received = 0
        self.audio_bytes_played = 0
        self._last_chunk_bytes = 0
        self._clauses: List[_Clause] = []
        self._interrupted = False
        self._audio_closed = False

    def add_audio(self, num_bytes: int) -> None:
        """Record newly arrived audio bytes for this utterance."""
        if self._interrupted or num_bytes <= 0:
            return
        self._last_chunk_bytes = num_bytes
        self.audio_bytes_received += num_bytes

    def add_transcript(self, delta: str) -> None:
        """Record an incoming clause transcript delta at its audio start offset."""
        if self._interrupted or not delta:
            return
        prev_end = self._clauses[-1].start_byte if self._clauses else 0
        clause_start = max(prev_end, self.audio_bytes_received - self._last_chunk_bytes)
        if not self._clauses:
            clause_start = 0
        if self._clauses and self._clauses[-1].end_byte is None:
            self._clauses[-1].end_byte = max(self._clauses[-1].start_byte, clause_start)
        self._clauses.append(_Clause(text=delta, start_byte=clause_start))
        self._last_chunk_bytes = 0

    def close_audio(self) -> None:
        """Mark the utterance's audio stream complete and close the final clause span."""
        self._audio_closed = True
        if self._clauses and self._clauses[-1].end_byte is None:
            last = self._clauses[-1]
            last.end_byte = max(last.start_byte, self.audio_bytes_received)

    def interrupt(self) -> None:
        """Freeze the utterance on barge-in so no unplayed words can ever leak."""
        if self._interrupted:
            return
        self._interrupted = True
        if self._clauses and self._clauses[-1].end_byte is None:
            last = self._clauses[-1]
            min_est_bytes = int(
                (len(last.text) / _INTERRUPT_MAX_CPS) * self.bytes_per_second
            )
            span = max(self.audio_bytes_received - last.start_byte, min_est_bytes, 1)
            last.end_byte = last.start_byte + span

    def _reveal_up_to_played(self) -> str:
        parts: List[str] = []
        for clause in self._clauses:
            if clause.chars_shown >= len(clause.text):
                continue
            if clause.end_byte is None:
                # Hold text until this clause's byte span is closed so words
                # never appear ahead of spoken audio.
                break
            if self.audio_bytes_played <= clause.start_byte:
                break
            span = clause.end_byte - clause.start_byte
            if span <= 0 or self.audio_bytes_played >= clause.end_byte:
                parts.append(clause.text[clause.chars_shown :])
                clause.chars_shown = len(clause.text)
            else:
                chunk, new_pos = get_proportional_text(
                    transcript=clause.text,
                    total_duration=span,
                    audio_played=self.audio_bytes_played - clause.start_byte,
                    start_char=clause.chars_shown,
                )
                if chunk:
                    parts.append(chunk)
                clause.chars_shown = new_pos
                break
        return "".join(parts)

    def get_transcript_for_audio(self, audio_bytes_to_play: int) -> str:
        """Advance played byte cursor and return only words covered by played audio."""
        if audio_bytes_to_play > 0:
            self.audio_bytes_played += audio_bytes_to_play
        return self._reveal_up_to_played()

    def drain_completed(self) -> str:
        """Flush already-played text if audio closed or was interrupted on a tick with no new chunks."""
        if not (self._audio_closed or self._interrupted):
            return ""
        return self._reveal_up_to_played()


class DiscreteTimeAliceAdapter(DiscreteTimeAdapter):
    """Discrete-time telephony adapter for the A.L.I.C.E. voice agent."""

    def __init__(
        self,
        tick_duration_ms: int,
        send_audio_instant: bool = False,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        provider: Optional[AliceRealtimeProvider] = None,
        audio_format: Optional[AudioFormat] = None,
    ) -> None:
        if reasoning_effort is not None:
            raise ValueError(
                "alice reasoning is configured on the endpoint; "
                "--reasoning-effort is not supported"
            )
        if audio_format is not None and audio_format != TELEPHONY_AUDIO_FORMAT:
            raise ValueError(
                f"alice speaks telephony audio (8 kHz mu-law) only, got {audio_format}"
            )
        super().__init__(
            tick_duration_ms=tick_duration_ms,
            audio_format=audio_format or TELEPHONY_AUDIO_FORMAT,
            send_audio_instant=send_audio_instant,
        )
        self._chunk_size = int(
            self.audio_format.bytes_per_second * self._voip_interval_ms / 1000
        )
        self.model = model or DEFAULT_ALICE_MODEL
        self.reasoning_effort = None
        self._provider = provider
        self._owns_provider = provider is None
        self._bg_loop = BackgroundAsyncLoop()
        self._connected = False
        self._response_items: Dict[str, str] = {}
        self._active_item_id: Optional[str] = None

    @property
    def provider(self) -> AliceRealtimeProvider:
        if self._provider is None:
            self._provider = AliceRealtimeProvider(model=self.model)
        return self._provider

    @property
    def is_connected(self) -> bool:
        return self._connected and self._bg_loop.is_running

    def _get_transcript(self, item_id: str) -> PlayedClauseTranscript:
        ut = self._utterance_transcripts.get(item_id)
        if ut is None:
            ut = PlayedClauseTranscript(
                item_id=item_id,
                bytes_per_second=self.audio_format.bytes_per_second,
            )
            self._utterance_transcripts[item_id] = ut
        return ut

    def connect(
        self,
        system_prompt: str,
        tools: List[Tool],
        vad_config: Any = None,
        modality: str = "audio",
    ) -> None:
        if modality != "audio":
            raise ValueError(f"alice supports audio modality only, got {modality!r}")
        if self._connected:
            logger.warning("Already connected, disconnecting first")
            self.disconnect()

        self._bg_loop.start()
        try:
            self._bg_loop.run_coroutine(
                self._async_connect(system_prompt, tools, modality),
                timeout=DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT,
            )
            self._connected = True
            logger.info(
                f"DiscreteTimeAliceAdapter connected "
                f"(model={self.model}, tick={self.tick_duration_ms}ms, "
                f"bytes_per_tick={self.bytes_per_tick})"
            )
        except Exception as exc:
            logger.error(f"Failed to connect to A.L.I.C.E. endpoint: {exc}")
            try:
                self._bg_loop.run_coroutine(
                    self.provider.disconnect(),
                    timeout=DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT,
                )
            except Exception as cleanup_err:
                logger.debug(
                    f"Ignoring cleanup disconnect error after failed connect: {cleanup_err}"
                )
            self._bg_loop.stop()
            raise RuntimeError(
                f"Failed to connect to A.L.I.C.E. endpoint: {exc}"
            ) from exc

    async def _async_connect(
        self, system_prompt: str, tools: List[Tool], modality: str
    ) -> None:
        await self.provider.connect()
        await self.provider.configure_session(
            system_prompt=system_prompt,
            tools=tools,
            modality=modality,
            audio_format=self.audio_format,
        )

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
                logger.warning(f"Error during A.L.I.C.E. disconnect: {exc}")
        self._bg_loop.stop()
        self._connected = False
        self._tick_count = 0
        self._cumulative_user_audio_ms = 0
        self._response_items.clear()
        self._active_item_id = None
        self.clear_buffers()
        logger.info("DiscreteTimeAliceAdapter disconnected")

    async def _async_disconnect(self) -> None:
        if self._owns_provider and self._provider is not None:
            await self.provider.disconnect()

    def run_tick(
        self, user_audio: bytes, tick_number: Optional[int] = None
    ) -> TickResult:
        if not self.is_connected:
            raise RuntimeError(
                "Not connected to A.L.I.C.E. endpoint. Call connect() first."
            )
        if tick_number is None:
            tick_number = self._tick_count
        self._tick_count = tick_number + 1

        try:
            result = self._bg_loop.run_coroutine(
                self._async_run_tick(user_audio, tick_number),
                timeout=self.tick_duration_ms / 1000
                + DEFAULT_AUDIO_NATIVE_TICK_TIMEOUT_BUFFER,
            )
        except Exception as exc:
            logger.error(f"Error in A.L.I.C.E. run_tick (tick={tick_number}): {exc}")
            raise

        # Flush any utterance whose audio finished on an earlier tick than audio.done.
        drained: List[str] = []
        for ut in self._utterance_transcripts.values():
            if isinstance(ut, PlayedClauseTranscript):
                tail = ut.drain_completed()
                if tail:
                    drained.append(tail)
        if drained:
            tail_text = "".join(drained)
            result.proportional_transcript = (
                f"{result.proportional_transcript}{tail_text}"
                if result.proportional_transcript
                else tail_text
            )

        mark_played_speech(result)
        return result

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
        for event in events:
            await self._process_event(result, event)

    def _interrupt_item(
        self,
        result: TickResult,
        item_id: Optional[str],
        *,
        audio_start_ms: Optional[int],
    ) -> int:
        """Truncate unplayed audio and transcript for ``item_id``, returning cumulative played ms."""
        discarded = 0
        if self._buffered_agent_audio:
            discarded += sum(len(chunk[0]) for chunk in self._buffered_agent_audio)
            self._buffered_agent_audio.clear()

        # Compute exact audio bytes actually played in this tick before interruption
        # and physically trim result.agent_audio_chunks so zero unplayed audio
        # leaks into Step 7's buffer_excess_audio, Step 8's transcript, or mark_played_speech.
        if audio_start_ms is not None:
            tick_duration_ms = (
                result.bytes_per_tick / self.audio_format.bytes_per_second
            ) * 1000.0
            pos_ms = max(
                0.0,
                min(
                    float(
                        audio_start_ms - result.cumulative_user_audio_at_tick_start_ms
                    ),
                    tick_duration_ms,
                ),
            )
            keep_bytes = int(pos_ms * self.audio_format.bytes_per_second / 1000.0)
            kept_chunks: List[tuple[bytes, Optional[str]]] = []
            remaining = keep_bytes
            for data, cid in result.agent_audio_chunks:
                if remaining <= 0:
                    discarded += len(data)
                elif len(data) <= remaining:
                    kept_chunks.append((data, cid))
                    remaining -= len(data)
                else:
                    kept_chunks.append((data[:remaining], cid))
                    discarded += len(data) - remaining
                    remaining = 0
            result.agent_audio_chunks = kept_chunks
            result.was_truncated = True
            result.skip_item_id = item_id
            result.interruption_audio_start_ms = audio_start_ms
            result.truncated_audio_bytes += discarded
        else:
            if item_id is not None:
                result.skip_item_id = item_id
            result.was_truncated = True
            result.truncated_audio_bytes += discarded

        played_in_tick = sum(
            len(data)
            for data, cid in result.agent_audio_chunks
            if item_id is None or cid == item_id
        )
        prev_played = 0
        if item_id is not None:
            ut = self._utterance_transcripts.get(item_id)
            if isinstance(ut, PlayedClauseTranscript):
                prev_played = ut.audio_bytes_played
                ut.interrupt()
        total_played_bytes = prev_played + played_in_tick
        return int(total_played_bytes / self.audio_format.bytes_per_second * 1000)

    async def _process_event(self, result: TickResult, event: Any) -> None:
        result.events.append(event)

        if isinstance(event, AudioDeltaEvent):
            item_id = getattr(event, "item_id", None)
            response_id = getattr(event, "response_id", None)
            decoded = base64.b64decode(event.delta)

            if result.skip_item_id is not None:
                if item_id == result.skip_item_id:
                    result.truncated_audio_bytes += len(decoded)
                    return
                result.skip_item_id = None

            result.agent_audio_chunks.append((decoded, item_id))
            if item_id:
                self._active_item_id = item_id
                if response_id:
                    self._response_items[response_id] = item_id
                self._get_transcript(item_id).add_audio(len(decoded))

        elif isinstance(event, AudioTranscriptDeltaEvent):
            item_id = getattr(event, "item_id", None)
            response_id = getattr(event, "response_id", None)
            if item_id and event.delta:
                if result.skip_item_id is not None and item_id == result.skip_item_id:
                    return
                self._active_item_id = item_id
                if response_id:
                    self._response_items[response_id] = item_id
                self._get_transcript(item_id).add_transcript(event.delta)

        elif isinstance(event, AudioDoneEvent):
            item_id = getattr(event, "item_id", None)
            if item_id:
                ut = self._utterance_transcripts.get(item_id)
                if isinstance(ut, PlayedClauseTranscript):
                    ut.close_audio()

        elif isinstance(event, AudioTranscriptDoneEvent):
            logger.debug(f"A.L.I.C.E. transcript done for item {event.item_id}")

        elif isinstance(event, SpeechStartedEvent):
            result.vad_events.append("speech_started")
            has_agent_audio = bool(
                result.agent_audio_chunks or self._buffered_agent_audio
            )
            if has_agent_audio:
                last_item_id = None
                if result.agent_audio_chunks:
                    last_item_id = result.agent_audio_chunks[-1][1]
                elif self._buffered_agent_audio:
                    last_item_id = self._buffered_agent_audio[-1][1]
                audio_start_ms = (
                    event.audio_start_ms if event.audio_start_ms is not None else 0
                )
                audio_end_ms = self._interrupt_item(
                    result, last_item_id, audio_start_ms=audio_start_ms
                )
                if last_item_id is not None:
                    await self.provider.truncate_item(
                        item_id=last_item_id,
                        content_index=0,
                        audio_end_ms=audio_end_ms,
                    )

        elif isinstance(event, ResponseCancelledEvent):
            response_id = getattr(event, "response_id", None)
            item_id = (
                self._response_items.get(response_id)
                if response_id
                else self._active_item_id
            )
            if item_id is not None and result.skip_item_id != item_id:
                ut = self._utterance_transcripts.get(item_id)
                if isinstance(ut, PlayedClauseTranscript):
                    ut.interrupt()
                if self._buffered_agent_audio:
                    kept = []
                    for chunk in self._buffered_agent_audio:
                        if chunk[1] == item_id:
                            result.truncated_audio_bytes += len(chunk[0])
                        else:
                            kept.append(chunk)
                    self._buffered_agent_audio = kept
                result.skip_item_id = item_id
                result.was_truncated = True

        elif isinstance(event, SpeechStoppedEvent):
            result.vad_events.append("speech_stopped")

        elif isinstance(event, FunctionCallArgumentsDoneEvent):
            if event.call_id and event.name:
                try:
                    arguments = json.loads(event.arguments) if event.arguments else {}
                except json.JSONDecodeError:
                    arguments = {}
                result.tool_calls.append(
                    ToolCall(
                        id=event.call_id,
                        name=event.name,
                        arguments=arguments,
                    )
                )

        elif isinstance(event, ResponseDoneEvent):
            response_id = getattr(event, "response_id", None)
            item_id = self._response_items.get(response_id) if response_id else None
            if item_id:
                ut = self._utterance_transcripts.get(item_id)
                if isinstance(ut, PlayedClauseTranscript):
                    ut.close_audio()
