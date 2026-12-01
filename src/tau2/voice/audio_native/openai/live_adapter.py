"""Connect Live media to Sierra's voice simulator tick interface."""

import audioop
import base64
import hashlib
from collections import deque
from pathlib import Path

from tau2.config import DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE
from tau2.data_model.audio import TELEPHONY_AUDIO_FORMAT, AudioFormat
from tau2.data_model.live_config import LiveConfig
from tau2.data_model.transcript import LiveTranscriptFragment, LiveTranscriptTick
from tau2.data_model.usage import UsageRecord
from tau2.voice.audio_native.async_loop import BackgroundAsyncLoop
from tau2.voice.audio_native.audio_converter import StreamingTelephonyConverter
from tau2.voice.audio_native.openai.discrete_time_adapter import (
    DiscreteTimeOpenAIAdapter,
)
from tau2.voice.audio_native.openai.events import AudioDeltaEvent, ResponseDoneEvent
from tau2.voice.audio_native.openai.live_provider import (
    LiveInputTranscriptDelta,
    LiveTranscriptDelta,
    OpenAILiveProvider,
)
from tau2.voice.audio_native.tick_result import TickResult


class DiscreteTimeOpenAILiveAdapter(DiscreteTimeOpenAIAdapter):
    def __init__(
        self,
        *,
        tick_duration_ms: int,
        model: str,
        config: LiveConfig,
        reasoning_effort: str | None = None,
        send_audio_instant: bool = False,
        audio_format: AudioFormat | None = None,
        trace_path: Path | None = None,
    ) -> None:
        if audio_format is not None and audio_format != TELEPHONY_AUDIO_FORMAT:
            raise ValueError("The Live adapter expects 8 kHz mu-law telephony audio")
        super().__init__(
            tick_duration_ms=tick_duration_ms,
            # Queue the tick once; the WebRTC track already clocks its 20 ms frames.
            send_audio_instant=True,
            provider=OpenAILiveProvider(
                model=model,
                config=config,
                reasoning_effort=reasoning_effort,
                trace_path=trace_path,
            ),
            audio_format=audio_format,
        )
        self.model = model
        self.realtime_pacing = True
        # One encoder runs at a time; leave a second slot for DNS/setup work.
        self._bg_loop = BackgroundAsyncLoop(executor_workers=2)
        self._live_config = config
        self._live_reasoning_effort = reasoning_effort
        self._trace_path = trace_path
        self._owns_provider = True
        self._session_counter = 0
        self._transcript_deltas: deque[LiveTranscriptDelta] = deque()
        self._played_audio_bytes = 0
        self._received_audio_bytes = 0
        self._received_audio_hash = hashlib.sha256()
        self._played_audio_hash = hashlib.sha256()
        self._max_buffered_audio_bytes = 0
        self._converter = StreamingTelephonyConverter(
            input_sample_rate=DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE,
            output_sample_rate=DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE,
        )
        self._chunk_size = int(
            DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE * 2 * self._voip_interval_ms / 1000
        )

    def connect(self, system_prompt, tools, vad_config=None, modality="audio") -> None:
        if self.is_connected:
            self.disconnect()
        if self.provider._closing:
            self._provider = OpenAILiveProvider(
                model=self.model,
                config=self._live_config,
                reasoning_effort=self._live_reasoning_effort,
                trace_path=self._trace_path,
            )
        super().connect(system_prompt, tools, vad_config, modality)
        self._session_counter += 1

    def _make_audio_usage_record(self) -> UsageRecord | None:
        """Cumulative session-audio meter for OpenAI Live ($/min WebRTC session).

        In the discrete-time simulation, cumulative user audio equals elapsed
        session audio time. Cumulative semantics + per-session scope keep
        re-reads and the final flush at disconnect from double counting.
        """
        if self._cumulative_user_audio_ms <= 0:
            return None
        return UsageRecord(
            provider="openai_live",
            model=self.model or self.provider.model,
            component="realtime",
            semantics="cumulative",
            scope_id=f"audio-session-{self._session_counter}",
            audio_input_seconds=self._cumulative_user_audio_ms / 1000,
        )

    def get_usage_records(self) -> list[UsageRecord]:
        """Ledger records plus the live session-audio meter (if connected)."""
        records = super().get_usage_records()
        live_audio = self._make_audio_usage_record()
        if live_audio is not None:
            records.append(live_audio)
        return records

    async def _execute_tick(
        self, user_audio: bytes, tick_number: int, result: TickResult, tick_start: float
    ) -> None:
        result.live_transcript = LiveTranscriptTick(
            session_id=self.provider.session_id or "unconnected"
        )
        await super()._execute_tick(
            self._converter.convert_input(user_audio), tick_number, result, tick_start
        )

    async def _process_event(self, result: TickResult, event: object) -> None:
        if isinstance(event, LiveInputTranscriptDelta):
            # Live does not expose a separate VAD event. A timed input transcript
            # delta is its structured indication that user speech was detected.
            result.events.append(event)
            result.vad_events.append("speech_started")
            if result.live_transcript is not None:
                result.live_transcript.fragments.append(
                    LiveTranscriptFragment(
                        event_id=event.event_id,
                        speaker="caller",
                        text=event.delta,
                        start_ms=event.start_ms,
                        end_ms=event.end_ms,
                    )
                )
            return
        if isinstance(event, LiveTranscriptDelta):
            result.events.append(event)
            self._transcript_deltas.append(event)
            return
        if isinstance(event, AudioDeltaEvent):
            audio = self._converter.convert_output(base64.b64decode(event.delta))
            self._received_audio_bytes += len(audio)
            self._received_audio_hash.update(audio)
            event = event.model_copy(
                update={"delta": base64.b64encode(audio).decode("ascii")}
            )
        if isinstance(event, ResponseDoneEvent):
            result.events.append(event)
            if event.usage:
                # Informational only: OpenAI Live bills the active WebRTC session
                # per audio-minute (see _make_audio_usage_record), not per token.
                record = UsageRecord.from_openai_realtime_usage(
                    event.usage,
                    provider="openai_live",
                    model=self.model or self.provider.model,
                    scope_id=event.response_id,
                )
                record.billable = False
                self.record_usage(record)
            return
        await super()._process_event(result, event)

    def run_tick(self, user_audio: bytes, tick_number: int | None = None) -> TickResult:
        result = super().run_tick(user_audio, tick_number)
        self._played_audio_bytes += len(result.agent_audio_data)
        self._played_audio_hash.update(result.agent_audio_data)
        self._max_buffered_audio_bytes = max(
            self._max_buffered_audio_bytes,
            self._received_audio_bytes - self._played_audio_bytes,
        )
        # Compare sample durations across PCM16 ingress and mu-law playback.
        played_pcm_bytes = (
            self._played_audio_bytes
            * DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE
            * 2
            // self.audio_format.bytes_per_second
        )
        text = []
        while (
            self._transcript_deltas
            and self._transcript_deltas[0].audio_position_bytes <= played_pcm_bytes
        ):
            fragment = self._transcript_deltas.popleft()
            text.append(fragment.delta)
            if result.live_transcript is not None:
                result.live_transcript.fragments.append(
                    LiveTranscriptFragment(
                        event_id=fragment.event_id,
                        speaker="agent",
                        text=fragment.delta,
                        start_ms=fragment.start_ms,
                        end_ms=fragment.end_ms,
                        ingress_audio_bytes=fragment.audio_position_bytes,
                    )
                )
        result.proportional_transcript = "".join(text)
        # WebRTC also transports silence. Classify the delivered audio, without
        # deleting quiet frames or changing the shared tick buffering lifecycle.
        pcm = audioop.ulaw2lin(result.agent_audio_data, 2)
        result.contains_speech = bool(pcm) and audioop.max(pcm, 2) > 32
        if result.live_transcript is not None:
            frame_bytes = self.audio_format.sample_rate * 2 // 50
            for offset in range(0, len(pcm), frame_bytes):
                frame = pcm[offset : offset + frame_bytes]
                if audioop.max(frame, 2) > 32:
                    result.live_transcript.speech_intervals_ms.append(
                        (
                            offset * 500 / self.audio_format.sample_rate,
                            (offset + len(frame)) * 500 / self.audio_format.sample_rate,
                        )
                    )
        return result

    async def _async_disconnect(self) -> None:
        delivered_and_pending = self._played_audio_hash.copy()
        buffered_bytes = 0
        for audio, _ in self._buffered_agent_audio:
            delivered_and_pending.update(audio)
            buffered_bytes += len(audio)
        self.provider._record(
            "audio_delivery",
            {
                "received_bytes": self._received_audio_bytes,
                "played_bytes": self._played_audio_bytes,
                "buffered_bytes": buffered_bytes,
                "audio_preserved_in_order": (
                    delivered_and_pending.digest() == self._received_audio_hash.digest()
                    and self._played_audio_bytes + buffered_bytes
                    == self._received_audio_bytes
                ),
                "max_buffer_ms": self._max_buffered_audio_bytes
                * 1000
                / self.audio_format.bytes_per_second,
            },
        )
        await super()._async_disconnect()

    def disconnect(self) -> None:
        if self._connected:
            audio_record = self._make_audio_usage_record()
            if audio_record is not None:
                self._usage_records.append(audio_record)
        super().disconnect()
        self._converter.reset()

    def clear_buffers(self) -> None:
        super().clear_buffers()
        self._transcript_deltas.clear()
        self._played_audio_bytes = 0
        self._received_audio_bytes = 0
        self._received_audio_hash = hashlib.sha256()
        self._played_audio_hash = hashlib.sha256()
        self._max_buffered_audio_bytes = 0
