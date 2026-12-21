"""Text ownership on mixed playback ticks and across transcript views."""

from itertools import product
from types import SimpleNamespace

import pytest

from tau2.data_model.message import AssistantMessage, Tick, UserMessage
from tau2.utils.transcript.linearization import consolidate_messages
from tau2.utils.transcript.views import (
    build_agent_turns,
    extract_spoken_turns,
    speech_messages,
)


def frame(**pieces):
    return AssistantMessage(
        role="assistant",
        content=" ".join(s for s in pieces.values() if s) or None,
        utterance_ids=list(pieces),
        raw_data={"transcript_parts": pieces} if len(pieces) > 1 else None,
    )


def views(chunks):
    ticks = [
        Tick(tick_id=n, timestamp="t", agent_chunk=m) for n, m in enumerate(chunks)
    ]
    copy = [Tick.model_validate_json(t.model_dump_json()) for t in ticks]
    sim = SimpleNamespace(ticks=copy)
    yield [m.content for m in speech_messages(copy) if m.content]
    yield [m.text for m in build_agent_turns(sim)]
    yield [m.text for m in extract_spoken_turns(sim)]


@pytest.mark.parametrize("splits", list(product(range(3), repeat=4)))
def test_text_owners_survive_mixed_frames(splits):
    # Four audio items overlap consecutive pairs of ticks. A boundary
    # can fall before, between or after the two characters of each item.
    (a, b), (c, d), (e, f), (g, h) = [
        (word[:i], word[i:]) for word, i in zip(("50", "20", "31", "45"), splits)
    ]
    chunks = [frame(w=a), frame(w=b, x=c), frame(x=d, y=e), frame(y=f, z=g), frame(z=h)]
    before = [m.model_dump() for m in chunks]
    direct = AssistantMessage.merge_chunks(chunks)
    stepwise = consolidate_messages(chunks)
    assert len(stepwise) == 1
    partial = chunks[0]
    for chunk in chunks[1:]:
        partial = AssistantMessage.merge_chunks([partial, chunk])
        partial = AssistantMessage.model_validate_json(partial.model_dump_json())
    for result in (direct, stepwise[0], partial):
        assert result.content == "50 20 31 45"
        assert result.utterance_ids == ["w", "x", "y", "z"]
    for words in views(chunks):
        assert " ".join(words) == "50 20 31 45"
    assert before == [m.model_dump() for m in chunks]


def test_empty_frame_between_text_and_first_mixed_tick():
    out = consolidate_messages([frame(a="50"), frame(b=""), frame(b="20", c="31")])
    assert out[0].content == "50 20 31"


def test_first_mixed_frame_follows_two_single_item_ticks():
    chunks = [frame(a="50"), frame(b="20"), frame(b="", c="31")]
    assert consolidate_messages(chunks)[0].content == "50 20 31"
    assert AssistantMessage.merge_chunks(chunks).content == "50 20 31"
    for words in views(chunks):
        assert " ".join(words) == "50 20 31"


def test_same_item_across_mixed_frames_stays_one_number():
    chunks = [frame(a="50", b="2"), frame(b="0", c="31")]
    for words in views(chunks):
        assert words == ["50 20 31"]


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        {"b": "20"},
        {"a": None, "b": "20"},
        {"a": "50", "b": "20"},
        {"a": "", "b": "20", "z": ""},
    ],
)
def test_untrusted_parts_preserve_legacy_merge(bad):
    chunks = [frame(a="50"), frame(a="", b="20")]
    chunks[1].raw_data = {"transcript_parts": bad}
    assert AssistantMessage.merge_chunks(chunks).content == "5020"
    assert list(views(chunks)) == [["5020"]] * 3


def test_user_chunks_keep_their_own_spacing_policy():
    chunks = [
        UserMessage(role="user", content="1", utterance_ids=["a"]),
        UserMessage(
            role="user",
            content="2",
            utterance_ids=["a", "b"],
            raw_data={"transcript_parts": {"a": "", "b": "2"}},
        ),
    ]
    assert UserMessage.merge_chunks(chunks).content == "12"


def test_unicode_and_internal_spaces():
    chunks = [frame(a="五十元"), frame(a="", b="twenty dollars")]
    assert list(views(chunks)) == [["五十元 twenty dollars"]] * 3


@pytest.mark.parametrize("second", ["20", "50", " 20"])
def test_empty_mixed_frame_preserves_text_owners(second):
    left, gap, right = frame(a="50"), frame(a="", b=""), frame(b=second)
    expected = "50 " + second.strip()
    chunks = [left, gap, right]
    merge = AssistantMessage.merge_chunks
    assert merge(chunks).content == expected
    assert consolidate_messages(chunks)[0].content == expected
    for words in views(chunks):
        assert " ".join(words) == expected

    def restored(*messages):
        return AssistantMessage.model_validate_json(
            merge(list(messages)).model_dump_json()
        )

    assert merge([restored(left, gap), right]).content == expected
    assert merge([left, restored(gap, right)]).content == expected
    assert consolidate_messages([left, restored(gap), right])[0].content == expected


@pytest.mark.parametrize("first, second", [("50", " "), ("50 ", "2")])
def test_mixed_text_boundary_preserves_existing_space(first, second):
    chunks = [
        frame(a=first),
        frame(a="", b=second),
        frame(b="20" if second == " " else "0"),
    ]
    assert consolidate_messages(chunks)[0].content == "50 20"
    for words in views(chunks):
        assert words == ["50 20"]


@pytest.mark.parametrize("parts", [None, {"a": ""}, {"a": "", "b": "2"}])
def test_unverified_empty_mixed_frame_keeps_legacy_spacing(parts):
    gap = frame(a="", b="")
    gap.raw_data = {"transcript_parts": parts}
    assert (
        consolidate_messages([frame(a="50"), gap, frame(b="20")])[0].content == "5020"
    )


@pytest.mark.parametrize("left,right", [("50", "20"), ("50 ", "20"), ("50", "\t20")])
def test_two_empty_bridges_survive_regrouping(left, right):
    chunks = [frame(a=left), frame(a="", b=""), frame(b="", c=""), frame(c=right)]
    expected = "50\t20" if right.startswith("\t") else "50 20"
    merge = AssistantMessage.merge_chunks
    middle = merge(chunks[1:3])
    assert not middle.content
    assert middle.utterance_ids == ["a", "b", "c"]
    restored = AssistantMessage.model_validate_json(middle.model_dump_json())
    for sequence in (chunks, [chunks[0], restored, chunks[-1]]):
        assert merge(sequence).content == expected
        assert consolidate_messages(sequence)[0].content == expected


def test_empty_mixed_tick_is_not_a_separator_within_one_number():
    chunks = [frame(a="50"), frame(a="", b=""), frame(a="20")]
    assert consolidate_messages(chunks)[0].content == "5020"


def test_caller_audio_ids_do_not_override_legacy_merging():
    chunks = [
        UserMessage(
            role="user",
            content=c.content,
            utterance_ids=c.utterance_ids,
            raw_data=c.raw_data,
        )
        for c in [frame(a="50"), frame(a="", b=""), frame(b="20")]
    ]
    assert consolidate_messages(chunks)[0].content == "5020"


@pytest.mark.parametrize("group", ["forward", "backward", "both"])
@pytest.mark.parametrize("first, second", [("50", "20"), ("50", "50")])
def test_empty_audio_at_aligned_item_boundary(group, first, second):
    def spoken(item, text):
        return AssistantMessage(
            role="assistant",
            content=text,
            contains_speech=True,
            raw_data={"proportional_transcript": text or ""},
            utterance_ids=[item],
        )

    chunks = [spoken("a", first)]
    if group in ("backward", "both"):
        chunks.append(spoken("a", None))
    if group in ("forward", "both"):
        chunks.append(spoken("b", None))
    chunks.append(spoken("b", second))
    expected = f"{first} {second}"
    assert consolidate_messages(chunks)[0].content == expected
    for reverse in (False, True):
        it = iter(reversed(chunks) if reverse else chunks)
        value = next(it)
        for new in it:
            value = AssistantMessage.merge_chunks(
                [new, value] if reverse else [value, new]
            )
            value = AssistantMessage.model_validate_json(value.model_dump_json())
        assert value.content == expected
    for texts in views(chunks):
        assert " ".join(texts) == expected


@pytest.mark.parametrize(
    "gap_id, audible, expected",
    [("a", True, "5020"), ("b", True, "50 20"), ("b", False, "5020")],
)
def test_single_owner_audio_gap_needs_evidence(gap_id, audible, expected):
    gap = AssistantMessage(
        role="assistant",
        content=None,
        contains_speech=audible,
        raw_data={"proportional_transcript": ""},
        utterance_ids=[gap_id],
    )
    chunks = [frame(a="50"), gap, frame(**{gap_id: "20"})]
    assert consolidate_messages(chunks)[0].content == expected


def test_grouped_single_item_gap_retains_evidence_after_serialization():
    gap = AssistantMessage(
        role="assistant",
        content=None,
        contains_speech=True,
        raw_data={"proportional_transcript": ""},
        utterance_ids=["b"],
    )
    pair = AssistantMessage.merge_chunks([gap, gap])
    saved = AssistantMessage.model_validate_json(pair.model_dump_json())
    assert (
        consolidate_messages([frame(a="50"), saved, frame(b="20")])[0].content
        == "50 20"
    )
    legacy = gap.model_copy(update={"raw_data": {"transcript_parts": {"b": ""}}})
    assert (
        consolidate_messages([frame(a="50"), legacy, frame(b="20")])[0].content
        == "5020"
    )


@pytest.mark.parametrize(
    "left,right,expected",
    [
        ("50", " 20", "50 20"),
        ("50 ", "20", "50 20"),
        ("50", "　20", "50　20"),
        ("50 ", " 20", "50  20"),
    ],
)
def test_aligned_items_reuse_existing_whitespace_after_folding(left, right, expected):
    def pair(key, value):
        chunks = [
            AssistantMessage(
                role="assistant",
                content=piece,
                utterance_ids=[key],
                raw_data={"proportional_transcript": piece},
            )
            for piece in (value[:1], value[1:])
        ]
        merged = AssistantMessage.merge_chunks(chunks)
        assert merged.content == value
        return AssistantMessage.model_validate_json(merged.model_dump_json())

    assert (
        consolidate_messages([pair("a", left), pair("b", right)])[0].content == expected
    )


def test_legacy_mixed_text_keeps_its_owners_and_original_spaces():
    # Previously rendered frames already contain the extra separator.
    old = frame(a="50", b=" 2")
    assert old.content == "50  2"
    merged = AssistantMessage.merge_chunks([old, frame(b="0", c="31")])
    assert merged.content == "50  20 31"
    assert merged.raw_data["transcript_edges"] == ["a", "c", True]
