"""Stock LLMAgent metadata for a remote Codex-subscription gateway."""

from dataclasses import dataclass
from typing import Optional
from uuid import uuid4

from tau2.agent.base_agent import ValidAgentInputMessage
from tau2.agent.llm_agent import LLMAgent, LLMAgentState
from tau2.data_model.message import AssistantMessage
from tau2.environment.tool import Tool

CODEX_MODEL = "gpt-6-luna"


@dataclass
class StockCodexTransport:
    """Harness identity for one full-history, store-false conversation."""

    session_id: str
    turn_count: int = 0


class StockCodexAgent(LLMAgent):
    """Use the stock prompt path with subscription-only response metadata."""

    def __init__(
        self,
        tools: list[Tool],
        domain_policy: str,
        llm: Optional[str] = None,
        llm_args: Optional[dict] = None,
        session_id: Optional[str] = None,
    ):
        if llm != CODEX_MODEL:
            raise ValueError(f"StockCodexAgent requires exact model {CODEX_MODEL}")
        args = dict(llm_args or {})
        if not args.get("api_base") or not args.get("api_key"):
            raise ValueError(
                "StockCodexAgent requires a configured gateway api_base and api_key"
            )
        args.update(
            {
                "model_info": {"mode": "responses"},
                "stream": True,
                "num_retries": 0,
            }
        )
        extra_body = dict(args.get("extra_body") or {})
        extra_body["store"] = False
        args["extra_body"] = extra_body
        super().__init__(
            tools=tools,
            domain_policy=domain_policy,
            llm=f"openai/responses/{CODEX_MODEL}",
            llm_args=args,
        )
        self.transport = StockCodexTransport(session_id or f"stock-{uuid4()}")

    def generate_next_message(
        self, message: ValidAgentInputMessage, state: LLMAgentState
    ) -> tuple[AssistantMessage, LLMAgentState]:
        response, state = super().generate_next_message(message, state)
        self.transport.turn_count += 1
        raw = response.raw_data or {}
        raw.update(
            {
                "provider": "codex_subscription_gateway",
                "session_id": self.transport.session_id,
                "turn": self.transport.turn_count,
                "requested_model": CODEX_MODEL,
                "observed_model": raw.get("model", "unreported"),
                "cost": None,
                "metering": "subscription",
            }
        )
        response.raw_data = raw
        response.cost = None
        return response, state
