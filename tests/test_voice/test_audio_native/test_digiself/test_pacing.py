"""The digiself transcript reveal: agent text is shown no faster than it is spoken.

These tests pin the rule of ``ReplyTranscript``: the smallest cap (at most
floor(rate * seconds played) characters per reply), each piece of text
counted from the audio received when it arrived, the held-back rest shown once a completed reply has played in full, and
for a reply cut short exactly the text the server reports as spoken, as far as
its audio played.
"""

from tau2.voice.audio_native.digiself.pacing import (
    ReplyLedger,
    ReplyTranscript,
    text_after,
)
from tau2.voice.audio_native.smallest.pacing import PacedUtteranceTranscript
from tau2.voice.audio_native.tick_result import UtteranceTranscript

BPS = 8000  # 8 kHz u-law, 1 byte per sample
TICK = 1600  # 200 ms
CPS = 15.0  # 3 characters per 200 ms tick
LEAD = 800  # 100 ms
SENTENCE = "I can change that flight for you."  # 33 characters


def reply(cps: float = CPS) -> ReplyTranscript:
    return ReplyTranscript(
        item_id="r1", reveal_chars_per_s=cps, bytes_per_second=BPS, lead_bytes=LEAD
    )


def speak(tracker, text: str, ticks: int) -> list[str]:
    """Add ``text``, then ``ticks`` ticks of audio in real time."""
    tracker.add_transcript(text)
    shown = []
    for _ in range(ticks):
        tracker.add_audio(TICK)
        shown.append(tracker.get_transcript_for_audio(TICK))
    return shown


def test_one_piece_is_shown_as_by_the_smallest_cap():
    theirs = PacedUtteranceTranscript(item_id="r1", bytes_per_second=BPS)
    expected = [SENTENCE[i : i + 3] for i in range(0, 33, 3)]
    assert speak(reply(), SENTENCE, 11) == speak(theirs, SENTENCE, 11) == expected


def test_a_piece_waits_for_the_audio_received_before_it():
    # 1 s of audio has been received when the second piece arrives. The cap
    # alone has 15 characters to give once that second has played and shows
    # "Which ord" with the tick that plays 0.8-1.0 s.
    cap_only = PacedUtteranceTranscript(item_id="r1", bytes_per_second=BPS)
    ours = reply()
    shown = {"cap": [], "ours": []}
    for name, tracker in (("cap", cap_only), ("ours", ours)):
        tracker.add_transcript("Sure. ")
        for tick in range(15):
            tracker.add_audio(TICK)
            if tick == 4:  # the second piece, with 1 s of audio received
                tracker.add_transcript("Which order is it?")
            shown[name].append(tracker.get_transcript_for_audio(TICK))
    assert "".join(shown["cap"][:5]) == "Sure. Which ord"
    assert "".join(shown["ours"][:5]) == "Sure. "
    # The second piece is then shown at the reveal rate, counted from there.
    assert shown["ours"][5:11] == ["Whi", "ch ", "ord", "er ", "is ", "it?"]
    assert not any(shown["ours"][11:])


def test_text_that_arrived_early_still_waits_for_the_cap():
    # Both pieces arrive before any audio: nothing holds the second one back,
    # so the reveal is the cap's, never faster.
    tracker = reply()
    tracker.add_transcript("Sure. ")
    assert speak(tracker, "Which order is it?", 3) == ["Sur", "e. ", "Whi"]


def test_completed_reply_shows_its_rest_once_all_audio_played():
    # A voice faster than the cap: 33 characters in 1 s.
    tracker = reply()
    assert "".join(speak(tracker, SENTENCE, 5)) == SENTENCE[:15]
    assert not tracker.has_spoken_tail  # not known to be over yet
    tracker.end("completed")
    assert tracker.has_spoken_tail
    assert tracker.get_transcript_for_audio(0) == SENTENCE[15:]
    assert not tracker.has_spoken_tail


def test_completed_reply_keeps_its_rest_while_audio_is_still_queued():
    tracker = reply()
    tracker.add_transcript(SENTENCE)
    tracker.add_audio(5 * TICK)  # all received at once (a stall)
    tracker.end("completed")
    shown = [tracker.get_transcript_for_audio(TICK) for _ in range(5)]
    assert shown[:4] == ["I c", "an ", "cha", "nge"]
    assert shown[4] == SENTENCE[12:]  # with the last audio


def test_cut_reply_shows_exactly_what_the_server_says_was_spoken():
    # The reply had more text than was spoken; the cut discarded only the
    # 100 ms the server had sent ahead of playback.
    tracker = reply()
    speak(tracker, "Sure. ", 2)
    tracker.add_transcript("Which order is it? ")
    tracker.add_audio(4 * TICK + LEAD)
    shown = "Sure. " + "".join(tracker.get_transcript_for_audio(TICK) for _ in range(4))
    tracker.add_transcript("I can look it up.")  # never reached
    tracker.spoken = "Sure. Which order is"
    assert shown == "Sure. Which order "  # the cap is behind the voice
    tracker.end("cancelled")
    assert tracker.truncated and tracker.spoken_known
    assert tracker.transcript_received == "Sure. Which order is"
    assert tracker.has_spoken_tail
    assert shown + tracker.get_transcript_for_audio(0) == "Sure. Which order is"
    assert tracker.get_transcript_for_audio(0) == ""


def test_cut_that_discarded_a_queue_shows_only_the_share_that_played():
    # A stall queued 3 s of the reply; the caller cut in after 1 s of it.
    tracker = reply()
    tracker.add_transcript(SENTENCE)
    tracker.add_audio(15 * TICK)
    shown = "".join(tracker.get_transcript_for_audio(TICK) for _ in range(5))
    tracker.spoken = SENTENCE  # the server had sent, and counted, all of it
    tracker.end("cancelled")
    assert not tracker.heard_to_the_cut and not tracker.has_spoken_tail
    # A third of the audio played: a third of the text, never the rest.
    assert shown + tracker.get_transcript_for_audio(0) == SENTENCE[:12]
    assert tracker.get_transcript_for_audio(0) == ""


def test_reply_cut_by_the_adapter_stays_cut_when_the_server_says_completed():
    tracker = reply()
    speak(tracker, SENTENCE, 2)
    tracker.truncated = True  # the adapter cut its queued audio
    tracker.spoken = SENTENCE
    tracker.end("completed")
    assert not tracker.completed and not tracker.spoken_known
    assert not tracker.has_spoken_tail
    assert tracker.get_transcript_for_audio(0) == ""


def test_completed_reply_cut_in_its_last_100ms_still_shows_all_of_its_text():
    # The server had finished the reply; the caller spoke while the audio it
    # had sent ahead of playback was still queued, and the adapter cut that.
    tracker = reply()
    tracker.add_transcript("Done.")
    tracker.add_audio(TICK + LEAD)
    tracker.end("completed")
    assert tracker.get_transcript_for_audio(TICK) == "Don"
    tracker.truncated = True  # 100 ms discarded
    assert tracker.has_spoken_tail
    assert tracker.get_transcript_for_audio(0) == "e."
    # One byte more than the server sends ahead: words may have been lost.
    longer = reply()
    longer.add_transcript("Done.")
    longer.add_audio(TICK + LEAD + 1)
    longer.end("completed")
    longer.get_transcript_for_audio(TICK)
    longer.truncated = True
    assert not longer.has_spoken_tail


def test_spoken_text_that_disagrees_with_what_was_shown_adds_nothing():
    tracker = reply()
    shown = "".join(speak(tracker, SENTENCE, 2))
    tracker.spoken = "Sorry, one moment."
    tracker.end("cancelled")
    assert tracker.transcript_received == shown == "I can "
    assert not tracker.spoken_known and not tracker.has_spoken_tail


def test_reply_taken_back_before_any_audio_shows_nothing():
    tracker = reply()
    tracker.add_transcript("Let me check.")
    tracker.spoken = ""
    tracker.end("cancelled")
    assert tracker.transcript_received == ""
    assert tracker.get_transcript_for_audio(0) == "" and not tracker.has_spoken_tail


def test_completed_reply_without_text_deltas_shows_its_text_at_the_end():
    tracker = reply()
    tracker.add_audio(2 * TICK)
    assert tracker.get_transcript_for_audio(TICK) == ""
    tracker.spoken = "Done."
    tracker.end("completed")
    assert tracker.get_transcript_for_audio(TICK) == "Done."


def test_text_after_compares_without_whitespace():
    assert text_after("Sure. Which order", "Sure. Whi") == "ch order"
    assert text_after("Sure. Which order", "Sure.Whi") == "ch order"
    assert text_after("Sure. Which order", "Sure. ") == "Which order"
    assert text_after("Sure. Which order", "") == "Sure. Which order"
    assert text_after("Sure.", "Sure.") == ""
    assert text_after("Sure.", "Sure. Which") is None
    assert text_after("Sorry.", "Sure.") is None


def test_rate_zero_restores_the_proportional_reveal():
    ours, upstream = reply(cps=0), UtteranceTranscript(item_id="r1")
    for tracker in (ours, upstream):
        tracker.add_transcript("Sure. ")
        tracker.add_audio(2 * TICK)
        tracker.add_transcript("Which order is it?")
        tracker.add_audio(3 * TICK)
    for _ in range(5):
        assert ours.get_transcript_for_audio(TICK) == upstream.get_transcript_for_audio(
            TICK
        )
    assert not ours.has_spoken_tail


def test_ledger_keys_replies_and_finds_those_with_text_to_show():
    transcripts: dict = {}
    ledger = ReplyLedger(transcripts, CPS, BPS, lead_bytes=LEAD)
    assert ledger.open("r1") == "r1" and ledger.key(None) == "r1"
    tracker = ledger.transcript("r1")
    assert transcripts["r1"] is tracker and tracker.lead_bytes == LEAD
    speak(tracker, SENTENCE, 5)
    ledger.streaming = "r1"
    assert ledger.spoken_tails(set()) == []
    assert ledger.close("r1") == "r1" and ledger.streaming is None
    tracker.end("completed")
    assert ledger.spoken_tails(set()) == ["r1"]
    assert ledger.spoken_tails({"r1"}) == []  # its audio plays in this tick
    assert ledger.close(None) is None  # nothing open
    assert ledger.key(None) == "digiself_response_1"  # an unnamed reply
    assert ledger.find("unknown") is None and ledger.find(None) is None
