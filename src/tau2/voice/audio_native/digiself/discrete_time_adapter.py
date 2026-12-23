"""Discrete-time adapter for DigiSelf's Speech to Speech API (digiself).

DigiSelf runs the call on the wall clock: it listens to the caller's audio as
it arrives, detects speech and turn ends itself, and paces the agent's audio
in real time. The orchestrator, however, can block between ticks for seconds
(the user simulator's LLM and TTS, a tool). The adapter therefore keeps two
clocks apart:

- Caller audio. A background pump sends one 20 ms frame of PCM16 16 kHz every
  20 ms for the whole call: the audio the ticks hand over, or silence when
  none is queued. Each tick's 8 kHz u-law audio is converted with a
  windowed-sinc filter (``CallerAudioUpsampler``), since the session's
  input is 16 kHz. A second pump reads server events continuously
  and stamps each with its arrival time.
- Simulated time. Ticks keep to a wall-clock grid while the orchestrator keeps
  up (``realtime_pacing``): a tick entered up to the send cushion late still
  starts on the grid, so simulated time runs at the speed of the pump and the
  caller's audio is not broken up by the orchestrator's own overhead. A tick
  entered later than that means the orchestrator was blocked: simulated time
  stood still, the pump sent silence, and the grid restarts there. Simulated
  time never catches up, so the caller's audio is never sent in a burst and
  never falls behind the ticks.

Agent audio is placed in the tick at the offset at which it arrived. Audio
that arrives ahead of playback (the server sends about 100 ms ahead) queues
behind what is already queued; a gap in the stream is kept as silence, so a
reply starts inside its tick where it began and pauses stay pauses. Audio that
arrived while the orchestrator was blocked is all due when the next tick
starts: it is queued and played in order, one tick of audio per tick. Nothing
is dropped. Gaps are only kept while nothing is queued, so the queue shrinks
by every pause in the agent's speech and has played out before the caller
answers a finished reply (see README.md for why, and for what a cut does to
it).

Events are applied in ``_process_event``; the reply bookkeeping and the paced
transcript are in ``pacing.py``.
"""

import asyncio
import json
from typing import Any, List, Optional, Tuple

from loguru import logger

from tau2.config import (
    DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT,
    DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT,
    DEFAULT_AUDIO_NATIVE_TICK_TIMEOUT_BUFFER,
    DEFAULT_DIGISELF_AUDIO_LEAD_MS,
    DEFAULT_DIGISELF_INPUT_SAMPLE_RATE,
    DEFAULT_DIGISELF_MODEL,
    DEFAULT_DIGISELF_OUTPUT_SAMPLE_RATE,
    DEFAULT_DIGISELF_PLAYOUT_JITTER_MS,
    DEFAULT_DIGISELF_SEND_CUSHION_MS,
    DEFAULT_DIGISELF_TRANSCRIPT_REVEAL_CPS,
    TELEPHONY_ULAW_SILENCE,
)
from tau2.data_model.audio import TELEPHONY_AUDIO_FORMAT, AudioFormat
from tau2.data_model.message import ToolCall
from tau2.environment.tool import Tool
from tau2.voice.audio_native.adapter import DiscreteTimeAdapter
from tau2.voice.audio_native.async_loop import BackgroundAsyncLoop
from tau2.voice.audio_native.audio_converter import StreamingTelephonyConverter
from tau2.voice.audio_native.avartha_pipecat.caller_audio import CallerAudioUpsampler
from tau2.voice.audio_native.digiself import events as ev
from tau2.voice.audio_native.digiself.pacing import ReplyLedger
from tau2.voice.audio_native.digiself.provider import DigiSelfProvider, session_extra
from tau2.voice.audio_native.phonic.discrete_time_adapter import mark_played_speech
from tau2.voice.audio_native.tick_result import TickResult

AudioChunk = Tuple[bytes, Optional[str]]


def parse_tool_arguments(arguments: Any) -> dict:
    """Tool arguments as a dict; anything unparseable becomes {} (logged)."""
    if isinstance(arguments, dict):
        return arguments
    if not arguments:
        return {}
    try:
        parsed = json.loads(arguments) if isinstance(arguments, str) else None
    except ValueError:
        parsed = None
    if not isinstance(parsed, dict):
        logger.warning("DigiSelf: tool arguments are not a JSON object")
        return {}
    return parsed


# tau2 reasoning effort -> the session's intelligence level.
_INTELLIGENCE_LEVELS = {
    "minimal": "standard",
    "low": "standard",
    "medium": "standard",
    "high": "high",
    "xhigh": "high",
}


def run_settings() -> dict:
    """The adapter settings a saved run must record (its ``agent_info.llm_args``).

    The transcript reveal cap changes what the caller sees, and
    ``DIGISELF_SESSION_EXTRA`` changes the session; neither is in the run config,
    so runs that differ in them would otherwise save identical configs.
    """
    return {
        "transcript_reveal_cps": DEFAULT_DIGISELF_TRANSCRIPT_REVEAL_CPS,
        "session_extra": session_extra(),
    }


class DiscreteTimeDigiSelfAdapter(DiscreteTimeAdapter):
    """Tick-based adapter for one DigiSelf session per call."""

    # A send clock this far behind drops the frames it missed rather than
    # sending them in a burst.
    _MAX_SEND_LAG_S = 0.2

    def __init__(
        self,
        tick_duration_ms: int,
        send_audio_instant: bool = False,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        audio_format: Optional[AudioFormat] = None,
        provider: Optional[DigiSelfProvider] = None,
        language: Optional[str] = None,
        transcript_reveal_cps: float = DEFAULT_DIGISELF_TRANSCRIPT_REVEAL_CPS,
    ):
        """Initialize the adapter (no connection is made).

        Args:
            tick_duration_ms: Duration of each tick in milliseconds.
            send_audio_instant: Accepted for interface compatibility; the pump
                always streams in real time.
            model: The model of the session, sent in the URL and recorded with
                the results.
            reasoning_effort: tau2 reasoning effort, mapped to the session's
                intelligence level (high/xhigh -> high, lower -> standard).
                None leaves the level to the server.
            audio_format: Only telephony (8 kHz u-law) is supported.
            provider: Optional provider; created from the environment if None.
            language: The call's language (``en`` when None).
            transcript_reveal_cps: Transcript reveal cap in characters per
                second of agent audio played (0 = proportional reveal only).
        """
        if (
            reasoning_effort is not None
            and reasoning_effort not in _INTELLIGENCE_LEVELS
        ):
            raise ValueError(
                f"Unsupported reasoning_effort for DigiSelf: {reasoning_effort}"
            )
        if audio_format is not None and audio_format != TELEPHONY_AUDIO_FORMAT:
            raise ValueError(
                f"DigiSelf supports only telephony audio (8 kHz u-law), got {audio_format}"
            )
        super().__init__(
            tick_duration_ms,
            audio_format=audio_format,
            send_audio_instant=send_audio_instant,
        )
        self.model = model or DEFAULT_DIGISELF_MODEL
        self.intelligence_level = _INTELLIGENCE_LEVELS.get(reasoning_effort or "")
        self.language = language
        self.transcript_reveal_cps = transcript_reveal_cps
        # Ticks start on a wall-clock grid; _resync_after_stall restarts it
        # when the orchestrator was blocked.
        self.realtime_pacing = True
        self._max_tick_lag_s = DEFAULT_DIGISELF_SEND_CUSHION_MS / 1000

        pcm_bytes_per_ms = DEFAULT_DIGISELF_INPUT_SAMPLE_RATE * 2 // 1000
        self._frame_bytes = pcm_bytes_per_ms * self._voip_interval_ms
        self._cushion_bytes = pcm_bytes_per_ms * DEFAULT_DIGISELF_SEND_CUSHION_MS
        self._jitter_bytes = self._telephony_bytes_for(
            DEFAULT_DIGISELF_PLAYOUT_JITTER_MS
        )
        self._input_converter = CallerAudioUpsampler(DEFAULT_DIGISELF_INPUT_SAMPLE_RATE)
        self._output_converter = StreamingTelephonyConverter(
            input_sample_rate=DEFAULT_DIGISELF_INPUT_SAMPLE_RATE,
            output_sample_rate=DEFAULT_DIGISELF_OUTPUT_SAMPLE_RATE,
        )
        self._replies = ReplyLedger(
            self._utterance_transcripts,
            self.transcript_reveal_cps,
            self.audio_format.bytes_per_second,
            lead_bytes=self._telephony_bytes_for(DEFAULT_DIGISELF_AUDIO_LEAD_MS),
        )
        self._provider = provider
        self._owns_provider = provider is None
        self._bg_loop = BackgroundAsyncLoop()
        self._connected = False

        self._pumping = False
        self._pump_tasks: List[asyncio.Task] = []
        self._pump_error: Optional[BaseException] = None
        self._reset_call_state()

    def _telephony_bytes_for(self, milliseconds: float) -> int:
        return int(self.audio_format.bytes_per_second * milliseconds / 1000)

    def _reset_call_state(self) -> None:
        # Caller audio (PCM16 16 kHz) waiting for the send clock.
        self._send_buf = bytearray()
        # The send clock ran dry (the call's start, or a stall): the next
        # tick's audio goes out one cushion later.
        self._refill_cushion = True
        # Server events and their arrival times, for the next tick.
        self._inbox: List[Tuple[float, ev.DigiSelfEvent]] = []
        # Audio of a reply that began in a tick that also cut the agent.
        self._after_cut: List[AudioChunk] = []
        self._dispatched_calls: set[str] = set()
        # The odd byte of an agent audio delta that ended inside a sample.
        self._pcm_tail: Tuple[Optional[str], bytes] = (None, b"")
        self._replies.reset()
        self._input_converter.reset()
        self._output_converter.reset()
        self._frames_sent = 0
        self._silent_frames_sent = 0
        self._stalls = 0
        self._stalled_s = 0.0
        self._max_queued_bytes = 0

    @property
    def provider(self) -> DigiSelfProvider:
        if self._provider is None:
            self._provider = DigiSelfProvider(
                model=self.model,
                intelligence_level=self.intelligence_level,
                language=self.language,
            )
        return self._provider

    @property
    def is_connected(self) -> bool:
        return self._connected and self._bg_loop.is_running

    # -----------------------------------------------------------------------
    # Lifecycle
    # -----------------------------------------------------------------------

    def connect(
        self,
        system_prompt: str,
        tools: List[Tool],
        vad_config: Any = None,
        modality: str = "audio",
    ) -> None:
        """Open the session and start the pumps; ``vad_config`` is unused
        (DigiSelf detects speech and turn ends itself)."""
        if modality != "audio":
            raise ValueError(
                f"DigiSelf supports only modality='audio', got {modality!r}"
            )
        if self._connected:
            logger.warning("Already connected, disconnecting first")
            self.disconnect()
        self._bg_loop.start()
        try:
            self._bg_loop.run_coroutine(
                self._async_connect(system_prompt, tools),
                timeout=self.provider.handshake_timeout_s
                + DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT,
            )
        except Exception as e:
            logger.error(f"DiscreteTimeDigiSelfAdapter failed to connect: {e}")
            self._bg_loop.stop()
            raise RuntimeError(f"Failed to connect to DigiSelf: {e}") from e
        self._connected = True
        logger.info(
            f"DiscreteTimeDigiSelfAdapter connected (tick={self.tick_duration_ms}ms, "
            f"bytes_per_tick={self.bytes_per_tick})"
        )

    async def _async_connect(self, system_prompt: str, tools: List[Tool]) -> None:
        await self.provider.connect(system_prompt, tools)
        self._reset_call_state()
        self._pump_error = None
        self._pumping = True
        self._pump_tasks = [
            asyncio.create_task(self._pump_send()),
            asyncio.create_task(self._pump_recv()),
        ]

    def disconnect(self) -> None:
        """Close the session; the usage ledger survives for collection."""
        if not self._connected:
            return
        if self._bg_loop.is_running:
            try:
                self._bg_loop.run_coroutine(
                    self._async_disconnect(),
                    timeout=DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT,
                )
            except Exception as e:
                logger.warning(f"Error during DigiSelf disconnect: {e}")
        self._bg_loop.stop()
        self._connected = False
        self._tick_count = 0
        self._cumulative_user_audio_ms = 0
        stats = self.transport_stats()
        logger.info(
            "DiscreteTimeDigiSelfAdapter disconnected: caller audio sent for "
            f"{stats['sent_s']:.1f}s, of it {stats['silence_sent_s']:.1f}s silence "
            f"with no tick audio queued; {stats['stalls']} stalls of the "
            f"orchestrator, {stats['stalled_s']:.1f}s; agent audio queue peaked "
            f"at {stats['max_queued_s']:.2f}s"
        )
        self.clear_buffers()

    async def _async_disconnect(self) -> None:
        self._pumping = False
        tasks, self._pump_tasks = self._pump_tasks, []
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if self._owns_provider and self._provider is not None:
            await self._provider.disconnect()

    def clear_buffers(self) -> None:
        super().clear_buffers()
        self._reset_call_state()

    def transport_stats(self) -> dict:
        """How the two clocks ran in this call (for logs and tests)."""
        frame_s = self._voip_interval_ms / 1000
        return {
            "sent_s": self._frames_sent * frame_s,
            "silence_sent_s": self._silent_frames_sent * frame_s,
            "stalls": self._stalls,
            "stalled_s": self._stalled_s,
            "max_queued_s": self._max_queued_bytes / self.audio_format.bytes_per_second,
        }

    # -----------------------------------------------------------------------
    # Ticks
    # -----------------------------------------------------------------------

    def run_tick(
        self, user_audio: bytes, tick_number: Optional[int] = None
    ) -> TickResult:
        if not self.is_connected:
            raise RuntimeError("Not connected to DigiSelf. Call connect() first.")
        if tick_number is None:
            tick_number = self._tick_count
        self._tick_count = tick_number + 1
        try:
            return self._bg_loop.run_coroutine(
                self._run_tick_on_grid(user_audio, tick_number),
                timeout=self.tick_duration_ms / 1000
                + DEFAULT_AUDIO_NATIVE_TICK_TIMEOUT_BUFFER,
            )
        except Exception as e:
            logger.error(f"Error in run_tick (tick={tick_number}): {e}")
            raise

    async def _run_tick_on_grid(
        self, user_audio: bytes, tick_number: int
    ) -> TickResult:
        self._resync_after_stall()
        result = await self._async_run_tick(user_audio, tick_number)
        # The agent spoke in this tick if the audio it played is not silence.
        mark_played_speech(result)
        return result

    def _resync_after_stall(self) -> None:
        """Restart the tick grid if the orchestrator came back too late for it.

        Up to the send cushion late, the tick still starts on the grid (and
        ends early), so simulated time keeps pace with the send clock. Later
        than that the orchestrator was blocked: simulated time stood still,
        and running the missed ticks now would hand the send clock a burst of
        caller audio it could only send late.
        """
        due = self._next_tick_start
        if due is None:
            return
        late = asyncio.get_running_loop().time() - due
        if late > self._max_tick_lag_s:
            self._next_tick_start = None
            self._refill_cushion = True
            self._stalls += 1
            self._stalled_s += late

    async def _flush_pending_tool_results(self) -> None:
        if not self._pending_tool_results:
            return
        self._raise_if_lost()
        results = [
            (call_id, output) for call_id, output, _, _ in self._pending_tool_results
        ]
        respond = any(request for _, _, request, _ in self._pending_tool_results)
        await self.provider.send_tool_results(results, request_response=respond)
        self._pending_tool_results.clear()

    async def _execute_tick(
        self,
        user_audio: bytes,
        tick_number: int,
        result: TickResult,
        tick_start: float,
    ) -> None:
        self._raise_if_lost()
        self._queue_caller_audio(self._input_converter.convert_input(user_audio))
        if self._after_cut:
            result.agent_audio_chunks[:0] = self._after_cut
            self._after_cut = []
        remaining = (
            tick_start
            + self.tick_duration_ms / 1000
            - asyncio.get_running_loop().time()
        )
        if remaining > 0:
            await asyncio.sleep(remaining)
        for offset, event in self._arrivals(tick_start):
            self._process_event(result, event, offset)
        # A call that dropped during this tick fails this tick, after its last
        # events (an error event among them) were logged.
        self._raise_if_lost()
        self._finish_tick(result)

    def _arrivals(self, tick_start: float) -> List[Tuple[int, ev.DigiSelfEvent]]:
        """The events received since the last tick, each with the offset in
        this tick's audio (in bytes) at which it arrived. Events from before
        the tick, such as those of a stall, are due at its start."""
        arrived, self._inbox = self._inbox, []
        return [
            (
                min(
                    self.bytes_per_tick,
                    max(0, self._telephony_bytes_for((at - tick_start) * 1000)),
                ),
                event,
            )
            for at, event in arrived
        ]

    def _finish_tick(self, result: TickResult) -> None:
        if result.was_truncated:
            # buffer_excess_audio discards what a cut tick cannot play. Audio
            # still here came after the cut, of a later reply: it waits.
            self._after_cut = self._take_excess(result)
        queued = result.agent_audio_bytes - self.bytes_per_tick
        self._max_queued_bytes = max(self._max_queued_bytes, queued)
        keys = {key for _, key in result.agent_audio_chunks if key}
        # Replies with text to show although none of their audio plays in this
        # tick: get_proportional_transcript asks only replies that have a chunk.
        marks = self._replies.spoken_tails(keys)
        # A pause inside a reply stays in the reply's utterance.
        speaking = self._replies.find(self._replies.streaming)
        if (
            speaking is not None
            and speaking.item_id not in keys
            and speaking.item_id not in marks
            and speaking.audio_bytes_played > 0
            and not speaking.truncated
        ):
            marks.append(speaking.item_id)
        result.agent_audio_chunks[:0] = [(b"", key) for key in marks]

    def _take_excess(self, result: TickResult) -> List[AudioChunk]:
        """Remove and return the audio beyond one tick."""
        kept: List[AudioChunk] = []
        excess: List[AudioChunk] = []
        room = self.bytes_per_tick
        for data, key in result.agent_audio_chunks:
            if room >= len(data):
                kept.append((data, key))
            else:
                if room > 0:
                    kept.append((data[:room], key))
                excess.append((data[max(room, 0) :], key))
            room -= len(data)
        result.agent_audio_chunks = kept
        return excess

    # -----------------------------------------------------------------------
    # Realtime pumps
    # -----------------------------------------------------------------------

    def _queue_caller_audio(self, pcm: bytes) -> None:
        if self._refill_cushion:
            # The send clock has been sending silence. The caller's audio
            # starts one cushion later, so that the ticks that follow can be
            # a little late without breaking it up.
            missing = self._cushion_bytes - len(self._send_buf)
            if missing > 0:
                self._send_buf[:0] = bytes(missing)
            self._refill_cushion = False
        self._send_buf.extend(pcm)

    async def _pump_send(self) -> None:
        """Send one frame of caller audio, or of silence, every 20 ms."""
        interval = self._voip_interval_ms / 1000
        size = self._frame_bytes
        silence = bytes(size)
        loop = asyncio.get_running_loop()
        due = loop.time()
        while self._pumping:
            buffered = self._send_buf
            if len(buffered) >= size:
                frame = bytes(buffered[:size])
                del buffered[:size]
            else:
                frame = silence
                self._silent_frames_sent += 1
            try:
                await self.provider.send_audio(frame)
            except Exception as e:
                self._pump_failed(e)
                return
            self._frames_sent += 1
            due += interval
            delay = due - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
            elif delay < -self._MAX_SEND_LAG_S:
                due = loop.time()

    async def _pump_recv(self) -> None:
        """Collect events continuously, including while the orchestrator blocks."""
        loop = asyncio.get_running_loop()
        while self._pumping:
            try:
                event = await self.provider.recv_event()
            except Exception as e:
                self._pump_failed(e)
                return
            if event is not None:
                self._inbox.append((loop.time(), event))

    def _pump_failed(self, error: BaseException) -> None:
        if self._pumping and self._pump_error is None:
            self._pump_error = error

    def _raise_if_lost(self) -> None:
        """An established call dropped. Raising marks the simulation as an
        infrastructure error, as the other providers' adapters do."""
        if self._pump_error is None:
            return
        reason = str(self._pump_error)
        last_error = self.provider.last_error
        if last_error is not None:
            reason += f"; last error: {last_error.describe()}"
        raise RuntimeError(f"DigiSelf connection lost: {reason}")

    # -----------------------------------------------------------------------
    # Events
    # -----------------------------------------------------------------------

    def _process_event(
        self, result: TickResult, event: ev.DigiSelfEvent, offset: int
    ) -> None:
        """Apply one event; ``offset`` is where in the tick's audio it arrived."""
        result.events.append(event)
        replies = self._replies
        if isinstance(event, ev.DigiSelfAudioDelta):
            self._on_audio(result, event, offset)
        elif isinstance(event, ev.DigiSelfTranscriptDelta):
            tracker = replies.transcript(replies.key(event.response_id))
            if event.text and not tracker.truncated:
                tracker.add_transcript(event.text)
        elif isinstance(event, ev.DigiSelfTranscriptDone):
            replies.transcript(replies.key(event.response_id)).spoken = event.transcript
        elif isinstance(event, ev.DigiSelfResponseCreated):
            replies.open(event.response_id)
        elif isinstance(event, ev.DigiSelfAudioDone):
            replies.audio_done(event.response_id)
        elif isinstance(event, ev.DigiSelfResponseDone):
            self._on_response_done(result, event, offset)
        elif isinstance(event, ev.DigiSelfSpeech):
            self._on_speech(result, event, offset)
        elif isinstance(event, ev.DigiSelfToolCall):
            self._on_tool_call(result, event)
        elif isinstance(event, ev.DigiSelfError):
            logger.error(f"DigiSelf error: {event.describe()}")
        else:
            logger.debug(f"DigiSelf event ignored: {event.type}")

    def _on_audio(
        self, result: TickResult, event: ev.DigiSelfAudioDelta, offset: int
    ) -> None:
        key = self._replies.key(event.response_id)
        tracker = self._replies.transcript(key)
        pcm = (self._pcm_tail[1] if self._pcm_tail[0] == key else b"") + event.audio
        self._pcm_tail = (key, pcm[len(pcm) - len(pcm) % 2 :])
        pcm = pcm[: len(pcm) - len(pcm) % 2]
        if tracker.truncated:
            # The rest of a reply that was cut: counted, never played.
            result.truncated_audio_bytes += (
                len(pcm)
                * self.audio_format.bytes_per_second
                // (2 * DEFAULT_DIGISELF_OUTPUT_SAMPLE_RATE)
            )
            return
        audio = self._output_converter.convert_output(pcm)
        if not audio:
            return
        self._replies.streaming = key
        # More audio: the reply is not over, whatever was reported before.
        tracker.completed = False
        if result.skip_item_id is not None and result.skip_item_id != key:
            result.skip_item_id = None
        pause = offset - result.agent_audio_bytes
        if pause >= self._jitter_bytes:
            # Nothing was queued when this audio arrived: the agent was silent
            # until here.
            result.agent_audio_chunks.append((TELEPHONY_ULAW_SILENCE * pause, None))
        result.agent_audio_chunks.append((audio, key))
        tracker.add_audio(len(audio))

    def _on_speech(
        self, result: TickResult, event: ev.DigiSelfSpeech, offset: int
    ) -> None:
        if event.type == ev.SPEECH_STOPPED:
            result.vad_events.append("speech_stopped")
            return
        result.vad_events.append("speech_started")
        # The server's barge-in signal: it reports the caller's speech while
        # the agent speaks only once it has decided that the reply stops.
        speaking = self._replies.streaming
        cut = self._cut_queued_audio(result, offset)
        if not cut and speaking is None:
            return  # the agent was silent: the caller's own turn
        result.vad_events.append("interrupted")
        for key in {*cut, speaking} - {None}:
            self._replies.transcript(key).truncated = True
        self._replies.streaming = None
        result.skip_item_id = speaking
        self._mark_cut(result)

    def _on_response_done(
        self, result: TickResult, event: ev.DigiSelfResponseDone, offset: int
    ) -> None:
        key = self._replies.close(event.response_id)
        tracker = self._replies.find(key)
        if tracker is None:
            return  # a reply without speech, such as one that only calls tools
        already_cut = tracker.truncated
        if event.status not in (None, ev.COMPLETED) and event.transcript is not None:
            # What a reply that did not complete said is in its closing event.
            # response.output_audio_transcript.done holds the reply's whole
            # text; of a reply the server takes back after its first audio,
            # none of that counts.
            tracker.spoken = event.transcript
            tracker.spoken_known = False
        tracker.end(event.status)
        if event.status is None or event.status == ev.COMPLETED:
            return
        # Cut short or taken back by the server: what is queued of it is never
        # played. A reply taken back before any audio leaves nothing to mark.
        cut = self._cut_queued_audio(result, offset, only=key)
        if cut or (tracker.audio_bytes_received > 0 and not already_cut):
            result.vad_events.append("interrupted")
            self._mark_cut(result)

    def _cut_queued_audio(
        self, result: TickResult, offset: int, only: Optional[str] = None
    ) -> dict[str, int]:
        """Discard the agent audio queued from ``offset`` of this tick on.

        Audio before ``offset`` has played. ``only`` restricts the cut to one
        reply. Returns the bytes discarded per reply.
        """
        kept: List[AudioChunk] = []
        discarded: dict[str, int] = {}
        end = 0
        for data, key in result.agent_audio_chunks:
            start, end = end, end + len(data)
            if only is not None and key != only:
                kept.append((data, key))
                continue
            played = max(0, min(len(data), offset - start))
            if played:
                kept.append((data[:played], key))
            if key is not None and played < len(data):
                discarded[key] = discarded.get(key, 0) + len(data) - played
        result.agent_audio_chunks = kept
        result.truncated_audio_bytes += sum(discarded.values())
        return discarded

    def _mark_cut(self, result: TickResult) -> None:
        result.was_truncated = True
        # The next reply starts a fresh audio stream.
        self._output_converter.reset()
        self._pcm_tail = (None, b"")

    def _on_tool_call(self, result: TickResult, event: ev.DigiSelfToolCall) -> None:
        if not (event.call_id and event.name):
            logger.warning(
                f"DigiSelf: tool call without call_id or name ({event.type})"
            )
            return
        if event.call_id in self._dispatched_calls:
            return  # the server reports each call in two events
        self._dispatched_calls.add(event.call_id)
        result.tool_calls.append(
            ToolCall(
                id=event.call_id,
                name=event.name,
                arguments=parse_tool_arguments(event.arguments),
            )
        )
        logger.debug(f"DigiSelf tool call: {event.name}({event.call_id})")
