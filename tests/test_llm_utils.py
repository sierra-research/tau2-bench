from types import SimpleNamespace

import pytest

import tau2.utils.llm_utils as llm_utils
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from tau2.environment.tool import Tool, as_tool
from tau2.utils.llm_utils import generate


@pytest.fixture
def model() -> str:
    return "gpt-4o-mini"


@pytest.fixture
def messages() -> list[Message]:
    messages = [
        SystemMessage(role="system", content="You are a helpful assistant."),
        UserMessage(role="user", content="What is the capital of the moon?"),
    ]
    return messages


@pytest.fixture
def tool() -> Tool:
    def calculate_square(x: int) -> int:
        """Calculate the square of a number.
            Args:
            x (int): The number to calculate the square of.
        Returns:
            int: The square of the number.
        """
        return x * x

    return as_tool(calculate_square)


@pytest.fixture
def tool_call_messages() -> list[Message]:
    messages = [
        SystemMessage(role="system", content="You are a helpful assistant."),
        UserMessage(
            role="user",
            content="What is the square of 5? Just give me the number, no explanation.",
        ),
    ]
    return messages


@pytest.mark.live_api
def test_generate_no_tool_call(model: str, messages: list[Message]):
    response = generate(model, messages)
    assert isinstance(response, AssistantMessage)
    assert response.content is not None


@pytest.mark.live_api
def test_generate_tool_call(model: str, tool_call_messages: list[Message], tool: Tool):
    response = generate(model, tool_call_messages, tools=[tool])
    assert isinstance(response, AssistantMessage)
    assert len(response.tool_calls) == 1
    assert response.tool_calls[0].name == "calculate_square"
    assert response.tool_calls[0].arguments == {"x": 5}
    follow_up_messages = [
        response,
        ToolMessage(role="tool", id=response.tool_calls[0].id, content="25"),
    ]
    response = generate(
        model,
        tool_call_messages + follow_up_messages,
        tools=[tool],
    )
    assert isinstance(response, AssistantMessage)
    assert response.tool_calls is None
    assert response.content == "25"


def test_gpt_5_5_xhigh_uses_responses_api_and_preserves_system_turns(
    monkeypatch: pytest.MonkeyPatch, tool: Tool
):
    captured = {}

    def fake_completion(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        role="assistant", content="Done", tool_calls=None
                    ),
                )
            ],
            to_dict=lambda: {},
        )

    monkeypatch.setattr(llm_utils, "completion", fake_completion)
    monkeypatch.setattr(llm_utils, "get_response_cost", lambda response: 0.0)
    monkeypatch.setattr(
        llm_utils,
        "get_response_usage",
        lambda response: {"prompt_tokens": 1, "completion_tokens": 1},
    )
    monkeypatch.setattr(llm_utils, "_write_llm_log", lambda *args, **kwargs: None)

    response = generate(
        "gpt-5.5",
        [
            SystemMessage(role="system", content="You are a customer."),
            UserMessage(role="user", content="Hello"),
            SystemMessage(role="system", content="The agent is silent."),
        ],
        tools=[tool],
        reasoning_effort="xhigh",
        extra_body={"metadata": {"source": "test"}},
    )

    assert response.content == "Done"
    assert captured["model"] == "openai/responses/gpt-5.5"
    assert captured["extra_body"] == {
        "metadata": {"source": "test"},
        "reasoning": {"effort": "xhigh"},
    }
    assert "reasoning_effort" not in captured
    assert captured["messages"][0]["content"] == "You are a customer."
    assert captured["messages"][2]["content"] == [
        {"type": "text", "text": "The agent is silent."}
    ]
    assert captured["tools"] == [tool.openai_schema]


def _bridge_response(output_items: list):
    from litellm import ModelResponse
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )
    from litellm.types.llms.openai import ResponsesAPIResponse

    raw_response = ResponsesAPIResponse(
        id="resp_test",
        object="response",
        created_at=0,
        model="gpt-5.5",
        output=output_items,
        status="completed",
    )
    handler = LiteLLMResponsesTransformationHandler()
    return handler.transform_response(
        model="gpt-5.5",
        raw_response=raw_response,
        model_response=ModelResponse(),
        logging_obj=None,  # type: ignore[arg-type]
        request_data={},
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        encoding=None,
    )


@pytest.mark.parametrize(
    "output_kind,expected_content,expected_calls",
    [
        ("text_only", "Done.", None),
        ("one_call", None, [("cancel_reservation", {"reservation_id": "Z7GOZK"})]),
        (
            "text_and_one_call",
            "Thank you for confirming. I'm cancelling reservation Z7GOZK now.",
            [("cancel_reservation", {"reservation_id": "Z7GOZK"})],
        ),
        (
            "text_and_several_calls",
            "Updating both settings now.",
            [
                ("toggle_airplane_mode", {}),
                ("toggle_data", {"enabled": False}),
            ],
        ),
    ],
)
def test_responses_bridge_preserves_text_and_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
    output_kind: str,
    expected_content: str | None,
    expected_calls: list[tuple[str, dict]] | None,
):
    from openai.types.responses import (
        ResponseFunctionToolCall,
        ResponseOutputMessage,
        ResponseOutputText,
    )

    msg = ResponseOutputMessage(
        id="msg_1",
        role="assistant",
        status="completed",
        type="message",
        content=[
            ResponseOutputText(
                type="output_text",
                text=expected_content or "",
                annotations=[],
            )
        ],
    )
    fc1 = ResponseFunctionToolCall(
        id="fc_1",
        call_id="call_1",
        name="cancel_reservation",
        arguments='{"reservation_id": "Z7GOZK"}',
        type="function_call",
        status="completed",
    )
    fc2 = ResponseFunctionToolCall(
        id="fc_2",
        call_id="call_2",
        name="toggle_airplane_mode",
        arguments="{}",
        type="function_call",
        status="completed",
    )
    fc3 = ResponseFunctionToolCall(
        id="fc_3",
        call_id="call_3",
        name="toggle_data",
        arguments='{"enabled": false}',
        type="function_call",
        status="completed",
    )
    outputs = {
        "text_only": [msg],
        "one_call": [fc1],
        "text_and_one_call": [msg, fc1],
        "text_and_several_calls": [msg, fc2, fc3],
    }[output_kind]

    monkeypatch.setattr(
        llm_utils, "completion", lambda **kwargs: _bridge_response(outputs)
    )
    monkeypatch.setattr(llm_utils, "get_response_cost", lambda response: 0.0)
    monkeypatch.setattr(llm_utils, "get_response_usage", lambda response: None)
    monkeypatch.setattr(llm_utils, "_write_llm_log", lambda *args, **kwargs: None)

    reply = generate("gpt-5.5", [UserMessage(role="user", content="Please proceed.")])

    assert reply.content == expected_content
    if expected_calls is None:
        assert reply.tool_calls is None
    else:
        assert reply.tool_calls is not None
        assert [(tc.name, tc.arguments) for tc in reply.tool_calls] == expected_calls
        litellm_msg = llm_utils.to_litellm_messages([reply])[0]
        assert litellm_msg["content"] == expected_content
        assert [tc["function"]["name"] for tc in litellm_msg["tool_calls"]] == [
            name for name, _ in expected_calls
        ]


def test_responses_bridge_preserves_multiple_text_and_call_choices_in_order(
    monkeypatch: pytest.MonkeyPatch,
):
    from openai.types.responses import (
        ResponseFunctionToolCall,
        ResponseOutputMessage,
        ResponseOutputText,
    )

    outputs = [
        ResponseOutputMessage(
            id="msg_1",
            role="assistant",
            status="completed",
            type="message",
            content=[
                ResponseOutputText(
                    type="output_text", text="First note.", annotations=[]
                )
            ],
        ),
        ResponseOutputMessage(
            id="msg_2",
            role="assistant",
            status="completed",
            type="message",
            content=[
                ResponseOutputText(
                    type="output_text", text="Second note.", annotations=[]
                )
            ],
        ),
        ResponseFunctionToolCall(
            id="fc_1",
            call_id="call_1",
            name="first_tool",
            arguments='{"n": 1}',
            type="function_call",
            status="completed",
        ),
        ResponseFunctionToolCall(
            id="fc_2",
            call_id="call_2",
            name="second_tool",
            arguments='{"n": 2}',
            type="function_call",
            status="completed",
        ),
    ]
    monkeypatch.setattr(
        llm_utils, "completion", lambda **kwargs: _bridge_response(outputs)
    )
    monkeypatch.setattr(llm_utils, "get_response_cost", lambda response: 0.0)
    monkeypatch.setattr(llm_utils, "get_response_usage", lambda response: None)
    monkeypatch.setattr(llm_utils, "_write_llm_log", lambda *args, **kwargs: None)

    reply = generate("gpt-5.5", [UserMessage(role="user", content="Go.")])

    assert reply.content == "First note.\nSecond note."
    assert reply.tool_calls is not None
    assert [(tc.name, tc.arguments) for tc in reply.tool_calls] == [
        ("first_tool", {"n": 1}),
        ("second_tool", {"n": 2}),
    ]


def test_non_bridge_multi_choice_uses_only_first_choice(
    monkeypatch: pytest.MonkeyPatch,
):
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(
                    role="assistant", content="First choice", tool_calls=None
                ),
            ),
            SimpleNamespace(
                finish_reason="tool_calls",
                message=SimpleNamespace(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        SimpleNamespace(
                            id="call_other",
                            function=SimpleNamespace(name="other_tool", arguments="{}"),
                        )
                    ],
                ),
            ),
        ],
        to_dict=lambda: {},
    )
    monkeypatch.setattr(llm_utils, "completion", lambda **kwargs: response)
    monkeypatch.setattr(llm_utils, "get_response_cost", lambda response: 0.0)
    monkeypatch.setattr(llm_utils, "get_response_usage", lambda response: None)
    monkeypatch.setattr(llm_utils, "_write_llm_log", lambda *args, **kwargs: None)

    reply = generate(
        "openai/gpt-4.1",
        [UserMessage(role="user", content="Hello")],
        extra_body={"n": 2},
    )

    assert reply.content == "First choice"
    assert reply.tool_calls is None
