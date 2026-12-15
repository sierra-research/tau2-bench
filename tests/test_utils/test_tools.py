import pytest

from tau2.data_model.message import ToolCall
from tau2.utils.tools import parse_functional_tool_call, to_functional_format

ROUND_TRIP_STRINGS = [
    "plain",
    "it's",
    'say "hi"',
    "both ' and \"",
    r"C:\new\table",
    r"a\'b",
    "trailing\\",
    "line1\nline2",
    "cr\r\nlf",
    "tab\there",
    "",
]


@pytest.mark.parametrize("value", ROUND_TRIP_STRINGS)
def test_string_argument_round_trips(value):
    call = ToolCall(name="f", arguments={"x": value})
    parsed = parse_functional_tool_call(to_functional_format(call))
    assert parsed.name == "f"
    assert parsed.arguments == {"x": value}


@pytest.mark.parametrize("value", ROUND_TRIP_STRINGS)
def test_nested_string_round_trips(value):
    call = ToolCall(name="f", arguments={"x": [value], "y": {"k": value}})
    parsed = parse_functional_tool_call(to_functional_format(call))
    assert parsed.arguments == {"x": [value], "y": {"k": value}}


def test_simple_formatting_is_unchanged():
    call = ToolCall(
        name="search",
        arguments={"origin": "NYC", "n": 2, "ok": True, "none": None},
    )
    assert to_functional_format(call) == (
        "search(n=2, none=None, ok=True, origin='NYC')"
    )
    assert to_functional_format(ToolCall(name="refresh", arguments={})) == "refresh()"
