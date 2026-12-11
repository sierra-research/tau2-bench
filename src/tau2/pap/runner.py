"""Run one direct customer turn through an existing half-duplex agent."""

from typing import Protocol

from tau2.agent.base_agent import HalfDuplexAgent
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    UserMessage,
)
from tau2.environment.environment import Environment


class TurnRunner(Protocol):
    """Produce one customer-facing assistant reply."""

    def respond(self, message: UserMessage) -> AssistantMessage:
        """Run the agent until it replies instead of calling another tool."""
        ...


class HalfDuplexTurnRunner:
    """Execute the stock agent/tool loop without a user simulator."""

    def __init__(self, agent: HalfDuplexAgent, environment: Environment):
        self.agent = agent
        self.environment = environment
        self.state = agent.get_init_state()

    def respond(self, message: UserMessage) -> AssistantMessage:
        incoming = message
        while True:
            response, self.state = self.agent.generate_next_message(
                incoming, self.state
            )
            if not response.tool_calls:
                return response
            tool_messages = [
                self.environment.get_response(call) for call in response.tool_calls
            ]
            if len(tool_messages) == 1:
                incoming = tool_messages[0]
            else:
                incoming = MultiToolMessage(role="tool", tool_messages=tool_messages)
