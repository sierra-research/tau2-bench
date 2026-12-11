"""Stock LLMAgent wiring for OpenAI and Anthropic remote gateways."""

from dataclasses import dataclass
from typing import Optional
from uuid import uuid4

from tau2.agent.base_agent import ValidAgentInputMessage
from tau2.agent.llm_agent import LLMAgent, LLMAgentState
from tau2.agent.stock_codex_agent import CODEX_MODEL
from tau2.data_model.message import AssistantMessage
from tau2.environment.tool import Tool

ANTHROPIC_MODEL_ALIASES = {
    "haiku-5.5": "claude-haiku-5-5",
    "sonnet-5.5": "claude-sonnet-5-5",
    "opus-5.5": "claude-opus-5-5",
}
SUPPORTED_TARGET_MODELS = (
    CODEX_MODEL,
    "gpt-6.1-sol",
    "gpt-6.2-sol",
    *ANTHROPIC_MODEL_ALIASES,
)


@dataclass(frozen=True)
class TargetModel:
    """The requested identity and its provider-native model ID."""

    id: str
    provider: str
    provider_model: str

    @property
    def litellm_model(self) -> str:
        if self.provider == "openai":
            return f"openai/responses/{self.provider_model}"
        return f"anthropic/{self.provider_model}"


def resolve_target_model(model: str | None) -> TargetModel:
    """Resolve short aliases and explicit provider model references."""
    requested = model or CODEX_MODEL
    if requested in ANTHROPIC_MODEL_ALIASES:
        return TargetModel(requested, "anthropic", ANTHROPIC_MODEL_ALIASES[requested])
    if requested.startswith("gpt-"):
        return TargetModel(requested, "openai", requested)
    if requested.startswith("openai/responses/"):
        return TargetModel(
            requested, "openai", requested.removeprefix("openai/responses/")
        )
    if requested.startswith("openai/"):
        return TargetModel(requested, "openai", requested.removeprefix("openai/"))
    if requested.startswith("anthropic/"):
        provider_model = requested.removeprefix("anthropic/")
        if provider_model:
            return TargetModel(requested, "anthropic", provider_model)
    raise ValueError(
        f"Unsupported gateway model {requested!r}; use a gpt-* ID, an Anthropic "
        "5.5 alias, or an explicit openai/... or anthropic/... reference"
    )


@dataclass
class StockGatewayTransport:
    """Harness identity for one full-history subscription conversation."""

    session_id: str
    provider: str
    turn_count: int = 0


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
        self.target = resolve_target_model(llm)
        args = dict(llm_args or {})
        if not args.get("api_base") or not args.get("api_key"):
            raise ValueError(
                "StockGatewayAgent requires a configured gateway api_base and api_key"
            )
        args.update({"stream": True, "num_retries": 0})
        if self.target.provider == "openai":
            args["model_info"] = {"mode": "responses"}
            extra_body = dict(args.get("extra_body") or {})
            extra_body["store"] = False
            args["extra_body"] = extra_body
        super().__init__(
            tools=tools,
            domain_policy=domain_policy,
            llm=self.target.litellm_model,
            llm_args=args,
        )
        self.transport = StockGatewayTransport(
            session_id or f"stock-{uuid4()}", self.target.provider
        )

    def generate_next_message(
        self, message: ValidAgentInputMessage, state: LLMAgentState
    ) -> tuple[AssistantMessage, LLMAgentState]:
        response, state = super().generate_next_message(message, state)
        self.transport.turn_count += 1
        raw = response.raw_data or {}
        raw.update(
            {
                "provider": (
                    "codex_subscription_gateway"
                    if self.target.provider == "openai"
                    else "claude_subscription_gateway"
                ),
                "session_id": self.transport.session_id,
                "turn": self.transport.turn_count,
                "requested_model": self.target.id,
                "provider_model": self.target.provider_model,
                "observed_model": raw.get("model", "unreported"),
                "cost": None,
                "metering": "subscription",
            }
        )
        response.raw_data = raw
        response.cost = None
        return response, state
