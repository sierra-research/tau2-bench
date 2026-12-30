"""Transcript pacing: the caller never sees agent words before they are spoken.

A reply's text arrives in pieces, and its audio is paced in real time. The
default reveal (``UtteranceTranscript``) shows text in proportion to the
reply's audio played over audio received, which can show words before they
are spoken. ``ReplyTranscript`` builds on the smallest adapter's cap
(``PacedUtteranceTranscript``: after ``s`` seconds of a reply's audio have
played, at most ``floor(15 * s)`` of its characters are shown, with the
proportional rule as a second limit) and adds:

- A piece is held until the audio that had been received when it arrived has
  played, and is then shown at the same rate, counted from there. The cap
  alone counts from the start of the reply, so after a slowly spoken passage
  it would let a run of later text through early.
- When a reply ends ``completed`` and all of its audio has played, the rest of
  its text is shown, as for smallest.
- When a reply ends cut short (``cancelled``), the ``transcript`` of its
  closing ``response.done`` is the part that was spoken. It replaces the text
  not shown yet, so words the agent never reached are never shown. If the cut
  discarded no more audio than the server sends ahead of playback, the caller
  heard all of it and the rest of it is shown; otherwise it is shown in
  proportion to the audio played.
- A completed reply whose queued audio the adapter cut is treated the same
  way: its rest is shown only if the cut discarded no more than that lead.

A rate of 0 restores the default proportional reveal.
"""

from typing import Optional

from pydantic import Field

from tau2.voice.audio_native.digiself.events import COMPLETED
from tau2.voice.audio_native.smallest.pacing import (
    PacedUtteranceTranscript,
    rate_cap_chars,
)
from tau2.voice.audio_native.tick_result import UtteranceTranscript
from tau2.voice.utils.transcript_utils import get_proportional_text


def text_after(text: str, shown: str) -> Optional[str]:
    """The part of ``text`` after ``shown``, comparing without whitespace.

    None when ``text`` does not start with ``shown``.
    """
    position = 0
    for char in shown:
        if char.isspace():
            continue
        while position < len(text) and text[position].isspace():
            position += 1
        if position >= len(text) or text[position] != char:
            return None
        position += 1
    rest = text[position:]
    return rest.lstrip() if shown[-1:].isspace() else rest


class ReplyTranscript(PacedUtteranceTranscript):
    """The text of one DigiSelf reply, shown no faster than it is spoken.

    Audio bytes are counted in the adapter's external format. ``completed`` and
    ``truncated`` are set from how the reply ended (``end``), or ``truncated``
    by the adapter when it cuts the reply's audio.
    """

    piece_starts: list[tuple[int, int]] = Field(
        default_factory=list,
        description="For each text delta: the characters before it and the "
        "reply's audio bytes received before it.",
    )
    spoken: Optional[str] = Field(
        default=None,
        description="The reply's text as the server reports it.",
    )
    spoken_known: bool = Field(
        default=False,
        description="The text of a cut reply now ends where the server says "
        "the speech ended.",
    )
    lead_bytes: int = Field(
        default=0,
        description="Audio the server sends ahead of playback: a cut that "
        "discards no more than this lost nothing the server counted as spoken.",
    )

    def add_transcript(self, text: str) -> None:
        self.piece_starts.append(
            (len(self.transcript_received), self.audio_bytes_received)
        )
        super().add_transcript(text)

    def end(self, status: Optional[str]) -> None:
        """The reply is over: ``completed``, or cut short (anything else).

        A reply the adapter already cut stays cut. Without a status the reply
        is left open (the paced reveal still applies).
        """
        if status is None:
            return
        if status != COMPLETED:
            self.cut_short()
        elif not self.truncated:
            self.completed = True
            if not self.transcript_received and self.spoken:
                # A server that sent no deltas: the text is shown at the end.
                self.add_transcript(self.spoken)

    def cut_short(self) -> None:
        """The server stopped the reply: only what it reports as spoken remains."""
        self.truncated = True
        if self.spoken is None or self.spoken_known:
            return
        shown = self.transcript_received[: self.transcript_chars_shown]
        rest = text_after(self.spoken, shown)
        # Text already shown cannot be taken back. If it is not how the spoken
        # text starts, nothing is added to it.
        self.transcript_received = shown + (rest or "")
        self.piece_starts = [
            start
            for start in self.piece_starts
            if start[0] < len(self.transcript_received)
        ]
        self.spoken_known = rest is not None

    @property
    def heard_to_the_cut(self) -> bool:
        """All audio of a cut reply played, but for what the server sends ahead."""
        return (
            0 < self.audio_bytes_received <= self.audio_bytes_played + self.lead_bytes
        )

    @property
    def has_spoken_tail(self) -> bool:
        """Text still held back although all of it has been spoken."""
        if self.reveal_chars_per_s <= 0 or self.transcript_chars_shown >= len(
            self.transcript_received
        ):
            return False
        if self.truncated:
            # The text is known to be what was spoken (the server's report of
            # a cut reply, or a reply it had completed) and the cut discarded
            # nothing the caller had yet to hear.
            return (self.spoken_known or self.completed) and self.heard_to_the_cut
        return self.completed and self.audio_fully_played

    def _piece_limit(self) -> int:
        """Most characters that may be shown, piece by piece.

        The pieces whose earlier audio has played, the latest of them at the
        reveal rate counted from that audio.
        """
        limit = 0
        for chars, audio_bytes in self.piece_starts:
            if audio_bytes >= self.audio_bytes_played:
                return min(
                    limit, chars
                )  # the audio received before this piece has not played
            limit = chars + (
                rate_cap_chars(
                    self.reveal_chars_per_s,
                    self.audio_bytes_played - audio_bytes,
                    self.bytes_per_second,
                )
                or 0
            )
        return limit

    def get_transcript_for_audio(self, audio_bytes_to_play: int) -> str:
        """Text revealed by playing ``audio_bytes_to_play`` more bytes (may be 0)."""
        self.audio_bytes_played += audio_bytes_to_play
        text = self.transcript_received
        if self.audio_bytes_received == 0 or not text:
            return ""
        start = self.transcript_chars_shown
        if self.has_spoken_tail:
            end = len(text)
        else:
            spoken_bytes = self.audio_bytes_received
            if self.spoken_known:
                # The spoken text covers the audio up to the server's cut.
                spoken_bytes = max(
                    self.audio_bytes_played, spoken_bytes - self.lead_bytes
                )
            _, end = get_proportional_text(
                transcript=text,
                total_duration=spoken_bytes,
                audio_played=self.audio_bytes_played,
                start_char=start,
            )
            cap = rate_cap_chars(
                self.reveal_chars_per_s, self.audio_bytes_played, self.bytes_per_second
            )
            if cap is not None:
                end = max(start, min(end, cap, self._piece_limit()))
        self.transcript_chars_shown = end
        return text[start:end]


class ReplyLedger:
    """Which reply each event belongs to, and how each reply ended.

    DigiSelf tags every audio and transcript delta with the ``response_id`` of
    its reply, and one reply is one spoken utterance (the speech after a tool
    call is a new reply). The ledger maps replies to ``ReplyTranscript`` entries
    in the adapter's shared transcript dict.
    """

    def __init__(
        self,
        transcripts: dict[str, UtteranceTranscript],
        reveal_chars_per_s: float,
        bytes_per_second: int,
        lead_bytes: int,
    ):
        self._transcripts = transcripts
        self._cps = reveal_chars_per_s
        self._bps = bytes_per_second
        self._lead_bytes = lead_bytes
        self.reset()

    def reset(self) -> None:
        # Replies created and not yet done, oldest first.
        self._open: dict[str, None] = {}
        # The reply whose audio is arriving: from its first audio until
        # response.output_audio.done or response.done.
        self.streaming: Optional[str] = None
        self._unnamed = 0

    def key(self, response_id: Optional[str]) -> str:
        """Utterance key of an event: its reply id, else the newest open reply."""
        if response_id:
            return response_id
        if self._open:
            return next(reversed(self._open))
        return self.open(None)

    def open(self, response_id: Optional[str]) -> str:
        """A reply started (``response.created``)."""
        if not response_id:
            self._unnamed += 1
            response_id = f"digiself_response_{self._unnamed}"
        self._open[response_id] = None
        return response_id

    def transcript(self, key: str) -> ReplyTranscript:
        tracker = self._transcripts.get(key)
        if not isinstance(tracker, ReplyTranscript):
            tracker = ReplyTranscript(
                item_id=key,
                reveal_chars_per_s=self._cps,
                bytes_per_second=self._bps,
                lead_bytes=self._lead_bytes,
            )
            self._transcripts[key] = tracker
        return tracker

    def find(self, key: Optional[str]) -> Optional[ReplyTranscript]:
        tracker = self._transcripts.get(key) if key else None
        return tracker if isinstance(tracker, ReplyTranscript) else None

    def audio_done(self, response_id: Optional[str]) -> None:
        if response_id is None or response_id == self.streaming:
            self.streaming = None

    def close(self, response_id: Optional[str]) -> Optional[str]:
        """``response.done``: returns the reply's key, None if there is none."""
        key = response_id or next(reversed(self._open), None)
        if key is None:
            return None
        self._open.pop(key, None)
        self.audio_done(key)
        return key

    def spoken_tails(self, keys_with_audio: set[str]) -> list[str]:
        """Replies whose held-back text must be shown on a tick that plays none
        of their audio (a reply whose last audio played before it was done)."""
        return [
            key
            for key, tracker in self._transcripts.items()
            if key not in keys_with_audio
            and isinstance(tracker, ReplyTranscript)
            and tracker.has_spoken_tail
        ]
