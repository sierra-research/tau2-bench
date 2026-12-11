"""Stock LLMAgent wiring for OpenAI and Anthropic remote gateways."""

from typing import Optional
from uuid import uuid4

from tau2.agent.base_agent import ValidAgentInputMessage
from tau2.agent.llm_agent import LLMAgent, LLMAgentState
from tau2.data_model.message import AssistantMessage
from tau2.environment.tool import Tool

DEFAULT_TARGET_MODEL = "gpt-6-luna"


def model_spec(model: str | None) -> tuple[str, str, str]:
    """Return the provider, provider model ID, and LiteLLM model ID."""
    requested = model or DEFAULT_TARGET_MODEL
    if requested.startswith(("haiku-", "sonnet-", "opus-")):
        provider_model = f"claude-{requested.replace('.', '-')}"
        return "anthropic", provider_model, f"anthropic/{provider_model}"
    if requested.startswith("anthropic/"):
        provider_model = requested.removeprefix("anthropic/")
        if provider_model:
            return "anthropic", provider_model, requested
    if requested.startswith("gpt-"):
        return "openai", requested, f"openai/responses/{requested}"
    if requested.startswith("openai/responses/"):
        provider_model = requested.removeprefix("openai/responses/")
        if provider_model:
            return "openai", provider_model, requested
    if requested.startswith("openai/"):
        provider_model = requested.removeprefix("openai/")
        if provider_model:
            return "openai", provider_model, f"openai/responses/{provider_model}"
    raise ValueError(f"Unsupported gateway model {requested!r}")


class StockGatewayAgent(LLMAgent):
    """Use the stock prompt path with subscription-only response metadata."""

    def __init__(
        self,
        tools: list[Tool],
        domain_policy: str,
        llm: Optional[str] = None,
        llm_args: Optional[dict] = None,
        session_id: Optional[str] = None,
    ):
        self.requested_model = llm or DEFAULT_TARGET_MODEL
        self.provider, self.provider_model, wire_model = model_spec(llm)
        args = dict(llm_args or {})
        if not args.get("api_base") or not args.get("api_key"):
            raise ValueError(
                "StockGatewayAgent requires a configured gateway api_base and api_key"
            )
        args.update({"stream": True, "num_retries": 0})
        if self.provider == "openai":
            args["model_info"] = {"mode": "responses"}
            extra_body = dict(args.get("extra_body") or {})
            extra_body["store"] = False
            args["extra_body"] = extra_body
        super().__init__(
            tools=tools,
            domain_policy=domain_policy,
            llm=wire_model,
            llm_args=args,
        )
        self.session_id = session_id or f"stock-{uuid4()}"
        self.turn_count = 0

    def generate_next_message(
        self, message: ValidAgentInputMessage, state: LLMAgentState
    ) -> tuple[AssistantMessage, LLMAgentState]:
        response, state = super().generate_next_message(message, state)
        self.turn_count += 1
        raw = response.raw_data or {}
        raw.update(
            {
                "provider": (
                    "codex_subscription_gateway"
                    if self.provider == "openai"
                    else "claude_subscription_gateway"
                ),
                "session_id": self.session_id,
                "turn": self.turn_count,
                "requested_model": self.requested_model,
                "provider_model": self.provider_model,
                "observed_model": raw.get("model", "unreported"),
                "cost": None,
                "metering": "subscription",
            }
        )
        response.raw_data = raw
        response.cost = None
        return response, state
