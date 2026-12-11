"""OpenAI-only compatibility wrapper for the remote agentgateway client."""

from pathlib import Path

from tau2.agent.remote_gateway import RemoteGateway, RemoteGatewayError

CodexGatewayError = RemoteGatewayError


class CodexSubscriptionGateway(RemoteGateway):
    """Retain the original OpenAI gateway interface without a local process."""

    def __init__(
        self,
        *,
        gateway_client=None,
        base_url: str | None = None,
        admin_token_file: str | Path | None = None,
        run_id: str | None = None,
    ):
        super().__init__(
            providers=("openai",),
            gateway_client=gateway_client,
            base_url=base_url,
            admin_token_file=admin_token_file,
            run_id=run_id,
        )


__all__ = ["CodexGatewayError", "CodexSubscriptionGateway"]
