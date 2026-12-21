"""Provider-agnostic tick result classes for discrete-time audio native interaction.

This module provides the core data structures for tick-based full-duplex simulation:
- UtteranceTranscript: Tracks audio/text for proportional distribution
- TickResult: Contains all events and audio for a single tick

These classes are provider-agnostic and used by DiscreteTimeAudioNativeAgent
regardless of the underlying provider (OpenAI, Gemini, etc.).
"""

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from tau2.config import DEFAULT_TELEPHONY_RATE, TELEPHONY_ULAW_SILENCE
from tau2.data_model.message import ToolCall, join_item_text, ordered_transcript_parts
from tau2.data_model.transcript import LiveTranscriptTick
from tau2.data_model.usage import UsageRecord
from tau2.voice.utils.transcript_utils import get_proportional_text


class UtteranceTranscript(BaseModel):
    """Tracks transcript for one utterance, distributing text proportionally.

    As audio streams in, we track total audio bytes and transcript text.
    When playing back, we distribute transcript proportionally across audio.

    This allows showing text at roughly the same rate as speech, even when
    audio and text arrive at different rates from the API.
    """

    model_config = ConfigDict(frozen=False)

    item_id: str
    audio_bytes_received: int = 0
    transcript_received: str = ""
    audio_bytes_played: int = 0
    transcript_chars_shown: int = 0

    def add_audio(self, num_bytes: int) -> None:
        """Track audio bytes received for this utterance."""
        self.audio_bytes_received += num_bytes

    def add_transcript(self, text: str) -> None:
        """Track transcript text received for this utterance."""
        self.transcript_received += text

    def get_transcript_for_audio(self, audio_bytes_to_play: int) -> str:
        """Get proportional transcript text for this audio chunk."""
        self.audio_bytes_played += audio_bytes_to_play

        if self.audio_bytes_received == 0 or not self.transcript_received:
            return ""

        text, self.transcript_chars_shown = get_proportional_text(
            transcript=self.transcript_received,
            total_duration=self.audio_bytes_received,
            audio_played=self.audio_bytes_played,
            start_char=self.transcript_chars_shown,
        )
        return text


@dataclass(slots=True)
class TranscriptFragment:
    """One item's history state, relative to its most recent audible tick."""

    last: str | None = None
    pending: str = ""
    prefix_length: int = 0


class TickResult(BaseModel):
    """Events and audio collected during a single tick.

    This class is provider-agnostic and tracks both RAW and PADDED audio:

    RAW AUDIO (actual audio received from API):
        - agent_audio_chunks: Raw chunks with item IDs
        - agent_audio_data: Property that joins raw chunks
        - agent_audio_bytes: Property for raw byte count

    PADDED AUDIO (for simulation playback):
        - get_played_agent_audio(): Returns exactly bytes_per_tick bytes,
          padded with silence if needed

    Use raw audio to detect if agent actually spoke (agent_audio_bytes > 0).
    Use padded audio for time-aligned simulation output.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # --- Tick identification ---
    tick_number: int = Field(description="1-indexed tick number")

    # --- User audio sent this tick ---
    audio_sent_bytes: int = Field(description="Bytes of user audio sent this tick")
    audio_sent_duration_ms: float = Field(
        description="Duration of user audio sent (ms)"
    )
    user_audio_data: bytes = Field(
        default=b"",
        description="Raw user audio bytes sent this tick",
        exclude=True,  # Exclude from serialization due to large size
    )

    # --- Events received this tick ---
    # Provider-agnostic: stores raw events from any provider
    events: List[Any] = Field(
        default_factory=list,
        description="All API events received during this tick (provider-specific types)",
        exclude=True,  # Exclude from serialization (may contain bytes)
    )
    live_transcript: LiveTranscriptTick | None = None

    # --- VAD events (provider-agnostic) ---
    # Normalized VAD event types detected this tick:
    #   - "speech_started": User started speaking (OpenAI/xAI/Nova)
    #   - "speech_stopped": User stopped speaking (OpenAI/xAI/Nova)
    #   - "interrupted": User interrupted agent (Gemini)
    vad_events: List[str] = Field(
        default_factory=list,
        description="VAD event types this tick: 'speech_started', 'speech_stopped', 'interrupted'",
    )

    # --- Tool calls extracted this tick ---
    # Provider-agnostic: adapters populate this from their specific event types
    tool_calls: List[ToolCall] = Field(
        default_factory=list,
        description="Tool calls detected during this tick",
    )

    # --- Usage records reported this tick ---
    # Provider-agnostic: adapters populate this from their usage/billing events.
    # Intentionally serialized (unlike `events`) so usage survives into the
    # trajectory via AssistantMessage.raw_data.
    usage_records: List[UsageRecord] = Field(
        default_factory=list,
        description="Normalized provider usage reported during this tick",
    )

    # --- Raw agent audio (unpadded) ---
    contains_speech: Optional[bool] = Field(
        default=None,
        description="Speech activity for continuous media; None uses the legacy audio-presence rule",
    )
    # These store the actual audio received from the API, without padding.
    # Use these to detect if agent actually spoke.
    agent_audio_chunks: List[Tuple[bytes, Optional[str]]] = Field(
        default_factory=list,
        description="Raw audio chunks from agent: (data, item_id)",
        exclude=True,
        # Exclude from serialization due to large size
    )

    # --- Transcript ---
    proportional_transcript: str = Field(
        default="",
        description="Transcript text proportional to audio played this tick",
    )
    transcript_parts: dict[str, str] | None = Field(
        default=None,
        exclude_if=lambda parts: not parts,
        description="Per-item fragments for a frame shared by multiple audio items",
    )
    transcript_audible_items: list[str] | None = Field(
        default=None,
        exclude_if=lambda keys: keys is None,
        description="Audible runs in playback order when different from the physical item IDs.",
    )
    transcript_splits: dict[str, list[int]] = Field(
        default_factory=dict,
        exclude_if=lambda cuts: not cuts,
        description="Character offsets between runs of the same item in this tick",
    )
    transcript_revision_splits: dict[str, list[int]] = Field(
        default_factory=dict,
        exclude_if=lambda cuts: not cuts,
        description="Updated offsets for an interleaved tick receiving late text",
    )
    transcript_revisions: dict[str, str] = Field(
        default_factory=dict,
        exclude_if=lambda revisions: not revisions,
        description="Confirmed replacements for an item's last audible fragment",
    )

    # Realtime only. Each confirmed item maps to newly released text,
    # excluding any previous fragment included in its replacement.
    _confirmed_deltas: dict[str, str] | None = PrivateAttr(default=None)

    # --- Interruption tracking ---
    was_truncated: bool = Field(
        default=False, description="True if agent was interrupted this tick"
    )
    truncated_audio_bytes: int = Field(
        default=0, description="Bytes of agent audio discarded due to interruption"
    )
    truncation_applied: bool = Field(
        default=False,
        exclude=True,
        description="Interrupted audio has been removed. Later chunks can play normally.",
    )
    skip_item_id: Optional[str] = Field(
        default=None,
        exclude=True,
        description="Item ID to skip audio from after truncation",
    )

    # --- Tick-based interruption info (for accurate timing) ---
    interruption_audio_start_ms: Optional[int] = Field(
        default=None,
        description="Position in cumulative user audio buffer where interruption was detected",
    )
    cumulative_user_audio_at_tick_start_ms: int = Field(
        default=0,
        description="Cumulative user audio sent to API before this tick started (ms)",
    )
    bytes_per_tick: int = Field(
        default=0,
        description="Expected audio bytes per tick. Required for get_played_agent_audio()",
    )
    bytes_per_second: int = Field(
        default=DEFAULT_TELEPHONY_RATE,
        description="Audio bytes per second (sample_rate * bytes_per_sample). "
        "Used for duration calculations. Default is 8000 (8kHz μ-law).",
    )

    # --- Timing info ---
    tick_sim_duration_ms: float = Field(
        default=0.0, description="Simulated audio duration for this tick (ms)"
    )

    # --- Silence byte for padding (provider/format-specific) ---
    silence_byte: bytes = Field(
        default=TELEPHONY_ULAW_SILENCE,
        description="Silence byte value for audio padding. Default is μ-law silence.",
        exclude=True,
    )

    # =========================================================================
    # RAW AUDIO PROPERTIES (unpadded - use for speech detection)
    # =========================================================================

    @property
    def has_provider_activity(self) -> bool:
        """True if any non-timeout events were received this tick.

        Use this to detect provider stalls - if has_provider_activity is False
        for multiple consecutive ticks, the provider may be unresponsive.

        This works across all providers by checking for events with type != "timeout".
        Timeout events are synthetic events indicating no API events arrived during
        the tick's collection window.
        """
        for event in self.events:
            # Check both 'type' and 'event_type' for cross-provider compatibility
            # (most providers use 'type', but Nova uses 'event_type')
            event_type = getattr(event, "type", None) or getattr(
                event, "event_type", None
            )
            if event_type and event_type != "timeout":
                return True
        return False

    def render_parts(self, parts: dict[str, str]) -> str:
        order = self.transcript_audible_items
        if order is None:
            order = list(parts)
        runs = ordered_transcript_parts(parts, order, self.transcript_splits)
        return join_item_text(text for _, text in runs)

    def for_history(
        self, active: bool, fragments: dict[str, TranscriptFragment]
    ) -> "TickResult":
        """Align Realtime text with the activity decision used to record this tick.

        Each item remembers its last active fragment (even an empty one)
        and any text still waiting for a place in history. An inactive frame
        consumes media time without becoming a target for later corrections.
        """
        if self._confirmed_deltas is None or self.live_transcript is not None:
            return self

        parts = dict(self.transcript_parts or {})
        ids = self.item_ids
        if len(ids) == 1:
            parts[ids[0]] = self.proportional_transcript
        splits = self.transcript_splits.copy()
        revision_splits = self.transcript_revision_splits.copy()
        for key, text in parts.items():
            fragment = fragments.setdefault(key, TranscriptFragment())
            if active and (
                self.transcript_audible_items is None
                or key in self.transcript_audible_items
            ):
                # The adapter counts only this tick's characters. History
                # can also carry a prefix buffered on an earlier silent tick.
                fragment.prefix_length = len(fragment.pending)
                fragment.last = parts[key] = fragment.pending + text
                fragment.pending = ""
                if fragment.prefix_length and key in splits:
                    splits[key] = [i + fragment.prefix_length for i in splits[key]]
            else:
                parts[key] = ""
                fragment.pending += text

        for key, delta in self._confirmed_deltas.items():
            if key not in fragments:
                continue
            fragment = fragments[key]
            self.transcript_revisions.pop(key, None)
            if fragment.last is not None and (fragment.pending or delta):
                fragment.last += fragment.pending + delta
                fragment.pending = ""
                self.transcript_revisions[key] = fragment.last
                if fragment.prefix_length and key in revision_splits:
                    revision_splits[key] = [
                        i + fragment.prefix_length for i in revision_splits[key]
                    ]

        # Retain adapter-relative offsets on the original for repeated replay.
        result = self
        if (
            splits != self.transcript_splits
            or revision_splits != self.transcript_revision_splits
        ):
            result = self.model_copy(
                update={
                    "transcript_splits": splits,
                    "transcript_revision_splits": revision_splits,
                }
            )
        if not parts:
            return result
        text = result.render_parts(parts)
        if text == self.proportional_transcript and (
            len(parts) == 1 or parts == self.transcript_parts
        ):
            return result
        return result.model_copy(
            update={
                "proportional_transcript": text,
                "transcript_parts": parts if len(parts) > 1 else None,
            }
        )

    @property
    def item_ids(self) -> List[str]:
        """Get unique item_ids that contributed audio to this tick, in order.

        Returns the item_ids (utterance IDs) in the sequence they first appeared,
        with duplicates removed. Multiple audio delta chunks from the same utterance
        will only appear once.
        """
        seen = set()
        result = []
        for _, item_id in self.agent_audio_chunks:
            if item_id and item_id not in seen:
                seen.add(item_id)
                result.append(item_id)
        return result

    @property
    def agent_audio_bytes(self) -> int:
        """Total bytes of raw (unpadded) agent audio received this tick."""
        return sum(len(data) for data, _ in self.agent_audio_chunks)

    @property
    def agent_audio_data(self) -> bytes:
        """Raw (unpadded) agent audio data. Use for speech detection."""
        return b"".join(data for data, _ in self.agent_audio_chunks)

    # =========================================================================
    # PADDED AUDIO METHOD (use for playback/stereo overlay)
    # =========================================================================

    @property
    def interruption_offset_bytes(self) -> int:
        """Map an input timestamp to a clamped byte position in this tick."""
        if self.interruption_audio_start_ms is None:
            return self.bytes_per_tick
        elapsed_ms = (
            self.interruption_audio_start_ms
            - self.cumulative_user_audio_at_tick_start_ms
        )
        return min(
            self.bytes_per_tick, max(0, elapsed_ms * self.bytes_per_second // 1000)
        )

    def get_played_agent_audio(self) -> bytes:
        """Return one tick of playback, padding any unused time with silence."""
        if self.bytes_per_tick <= 0:
            raise ValueError(
                f"bytes_per_tick must be > 0, got {self.bytes_per_tick}. "
                "TickResult must be created with valid bytes_per_tick."
            )

        # Some adapters mark a cut without trimming the raw chunks themselves.
        limit = self.bytes_per_tick
        if self.was_truncated and not self.truncation_applied:
            limit = self.interruption_offset_bytes
        audio = self.agent_audio_data[:limit]
        return audio + self.silence_byte * (self.bytes_per_tick - len(audio))

    def truncate_agent_audio(
        self,
        item_id: Optional[str],
        audio_start_ms: int,
        cumulative_user_audio_at_tick_start_ms: int,
        bytes_per_tick: int,
    ) -> int:
        """Keep the unpadded audio heard before a timed interruption.

        Args:
            item_id: The item ID to skip future audio from.
            audio_start_ms: Cumulative position in user audio buffer where
                speech was detected.
            cumulative_user_audio_at_tick_start_ms: Cumulative user audio sent
                before this tick started.
            bytes_per_tick: Bytes per tick for calculating played audio.

        Returns:
            Bytes that were received but won't be 'played'.
        """
        self.was_truncated = True
        self.truncation_applied = True
        self.skip_item_id = item_id
        self.interruption_audio_start_ms = audio_start_ms
        self.cumulative_user_audio_at_tick_start_ms = (
            cumulative_user_audio_at_tick_start_ms
        )
        self.bytes_per_tick = bytes_per_tick

        # Trim once, before computing the transcript, speech flag or provider
        # receipt. Audio arriving for a new item later in this tick can survive.
        self.agent_audio_chunks, tail = _split_audio(
            self.agent_audio_chunks, self.interruption_offset_bytes
        )
        discarded = sum(len(data) for data, _ in tail)
        self.truncated_audio_bytes += discarded
        return discarded

    def summary(self) -> str:
        """Generate a summary of this tick (timing shown separately after pause)."""
        event_counts: dict[str, int] = {}
        for event in self.events:
            event_type = type(event).__name__
            event_counts[event_type] = event_counts.get(event_type, 0) + 1

        parts = [f"Tick {self.tick_number}"]
        parts.append(
            f"  Sent: {self.audio_sent_bytes} bytes ({self.audio_sent_duration_ms:.0f}ms)"
        )
        parts.append(f"  Events: {len(self.events)}")
        for event_type, count in sorted(event_counts.items()):
            parts.append(f"    - {event_type}: {count}")
        if self.agent_audio_bytes > 0:
            played_ms = self.agent_audio_bytes * 1000 / self.bytes_per_second
            parts.append(
                f"  Agent audio: {self.agent_audio_bytes} bytes ({played_ms:.0f}ms)"
            )
        if self.was_truncated:
            truncated_ms = (self.truncated_audio_bytes / self.bytes_per_second) * 1000
            parts.append(
                f"  ⚡ INTERRUPTED: {self.truncated_audio_bytes} bytes ({truncated_ms:.0f}ms) discarded"
            )
        # Show proportional transcript text for this tick's audio
        if self.proportional_transcript:
            transcript = self.proportional_transcript
            # Truncate long transcripts for display
            if len(transcript) > 100:
                display_text = transcript[:100] + "..."
            else:
                display_text = transcript
            # Show as a nicely formatted quote
            parts.append(f'  📝 Transcript: "{display_text}"')
        # Show tool calls if any
        if self.tool_calls:
            parts.append(f"  🔧 Tool calls: {len(self.tool_calls)}")
            for tc in self.tool_calls:
                parts.append(f"    - {tc.name}({tc.id})")
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Shared helper functions used by multiple discrete-time adapters
# ---------------------------------------------------------------------------


def _split_audio(
    chunks: List[Tuple[bytes, Optional[str]]], limit: int
) -> tuple[List[Tuple[bytes, Optional[str]]], List[Tuple[bytes, Optional[str]]]]:
    """Split once at a byte boundary, preserving item ownership and order."""
    for index, (data, item_id) in enumerate(chunks):
        if len(data) <= limit:
            limit -= len(data)
            continue
        head, tail = chunks[:index], chunks[index:]
        if limit:
            head.append((data[:limit], item_id))
            tail[0] = (data[limit:], item_id)
        return head, tail
    return chunks, []


def buffer_excess_audio(
    result: TickResult,
    bytes_per_tick: int,
) -> List[Tuple[bytes, Optional[str]]]:
    """Keep one tick of raw audio and return the overflow for later playback.

    Adapters that mark an interruption without filtering the queue still
    discard overflow. An applied cut already removed the affected audio.
    """
    result.agent_audio_chunks, overflow = _split_audio(
        result.agent_audio_chunks, bytes_per_tick
    )
    if result.was_truncated and not result.truncation_applied:
        result.truncated_audio_bytes += sum(len(data) for data, _ in overflow)
        return []
    return overflow


def audio_bytes_by_item(
    chunks: List[Tuple[bytes, Optional[str]]],
) -> dict[str, int]:
    """Count unpadded bytes for each identified item in playback order."""
    totals: dict[str, int] = {}
    for data, item_id in chunks:
        if item_id:
            totals[item_id] = totals.get(item_id, 0) + len(data)
    return totals


def get_proportional_transcript(
    agent_audio_chunks: List[Tuple[bytes, Optional[str]]],
    utterance_transcripts: dict[str, UtteranceTranscript],
    item_id_map: Optional[dict[str, str]] = None,
    *,
    parts: Optional[dict[str, str]] = None,
) -> str:
    """Compute proportional transcript for the audio chunks played this tick.

    Args:
        agent_audio_chunks: The ``(data, item_id)`` pairs kept for this tick.
        utterance_transcripts: Mapping of item/content IDs to their
            ``UtteranceTranscript`` trackers.
        item_id_map: Optional mapping from the ID carried on audio chunks to
            the ID used as key in *utterance_transcripts*.  Nova needs this
            because it sends text and audio under different content IDs.
        parts: If supplied, retain the split in a mixed frame for later corrections.
    """
    if not agent_audio_chunks:
        return ""

    transcript_parts: list[str] = []
    totals = audio_bytes_by_item(agent_audio_chunks)
    for item_id, audio_bytes in totals.items():
        lookup_id = item_id_map.get(item_id, item_id) if item_id_map else item_id
        if lookup_id in utterance_transcripts:
            ut = utterance_transcripts[lookup_id]
            text = ut.get_transcript_for_audio(audio_bytes)
            if parts is not None and len(totals) > 1:
                parts[item_id] = text
            if text:
                transcript_parts.append(text)

    return join_item_text(transcript_parts)
