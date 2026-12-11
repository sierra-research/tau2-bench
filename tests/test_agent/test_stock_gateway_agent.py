import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

import httpx
import pytest

from tau2.agent.llm_agent import LLMAgent
from tau2.agent.remote_gateway import (
    GatewayAdminClient,
    RemoteGateway,
    RemoteGatewayError,
)
from tau2.agent.stock_gateway_agent import (
    DEFAULT_TARGET_MODEL,
    StockGatewayAgent,
    model_spec,
)
from tau2.data_model.message import UserMessage


class FakeRemoteGateway:
    local_port = 18780

    def __init__(self, providers=("openai", "anthropic")):
        self.providers = providers
        self.registrations = []
        self.unregistrations = []

    def register(self, run_id, token, providers):
        self.registrations.append((run_id, token, providers))

    def unregister(self, run_id):
        self.unregistrations.append(run_id)


class FakeAnthropic(BaseHTTPRequestHandler):
    seen = {}
    path_seen = None
    run_token_seen = None

    def do_POST(self):
        type(self).path_seen = self.path
        type(self).run_token_seen = self.headers.get("x-api-key")
        type(self).seen = json.loads(
            self.rfile.read(int(self.headers["Content-Length"]))
        )
        model = type(self).seen["model"]
        events = [
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": None,
                    "usage": {"input_tokens": 10, "output_tokens": 0},
                },
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "OK"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 2},
            },
            {"type": "message_stop"},
        ]
        body = "".join(
            f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def _stock_prompt() -> str:
    return LLMAgent(tools=[], domain_policy="STOCK POLICY", llm="unused").system_prompt


@pytest.mark.parametrize(
    ("alias", "provider", "provider_model", "wire_model"),
    [
        ("gpt-6-luna", "openai", "gpt-6-luna", "openai/responses/gpt-6-luna"),
        ("gpt-6.1-sol", "openai", "gpt-6.1-sol", "openai/responses/gpt-6.1-sol"),
        ("gpt-6.2-sol", "openai", "gpt-6.2-sol", "openai/responses/gpt-6.2-sol"),
        ("haiku-5.5", "anthropic", "claude-haiku-5-5", "anthropic/claude-haiku-5-5"),
        ("sonnet-5.5", "anthropic", "claude-sonnet-5-5", "anthropic/claude-sonnet-5-5"),
        ("opus-5.5", "anthropic", "claude-opus-5-5", "anthropic/claude-opus-5-5"),
    ],
)
def test_target_model_mapping(alias, provider, provider_model, wire_model):
    actual_provider, actual_model, actual_wire = model_spec(alias)

    assert actual_provider == provider
    assert actual_model == provider_model
    assert actual_wire == wire_model


def test_explicit_provider_models_and_default():
    assert model_spec(None)[1] == DEFAULT_TARGET_MODEL
    assert model_spec("openai/responses/gpt-custom")[2] == (
        "openai/responses/gpt-custom"
    )
    assert model_spec("openai/gpt-custom")[1] == "gpt-custom"
    assert model_spec("anthropic/claude-custom")[2] == ("anthropic/claude-custom")
    legacy = StockGatewayAgent(
        tools=[],
        domain_policy="STOCK POLICY",
        llm=DEFAULT_TARGET_MODEL,
        llm_args={"api_base": "http://127.0.0.1:9000", "api_key": "local"},
    )
    assert legacy.system_prompt == _stock_prompt()
    with pytest.raises(ValueError, match="Unsupported gateway model"):
        model_spec("unsupported")


def test_openai_agent_preserves_stock_prompt_and_uses_responses_wire():
    agent = StockGatewayAgent(
        tools=[],
        domain_policy="STOCK POLICY",
        llm="gpt-6.1-sol",
        llm_args={"api_base": "http://127.0.0.1:9000", "api_key": "local"},
    )

    assert agent.system_prompt == _stock_prompt()
    assert agent.llm == "openai/responses/gpt-6.1-sol"
    assert agent.llm_args["stream"] is True
    assert agent.llm_args["model_info"] == {"mode": "responses"}
    assert agent.llm_args["extra_body"]["store"] is False


def test_anthropic_agent_preserves_stock_prompt_and_uses_native_wire():
    agent = StockGatewayAgent(
        tools=[],
        domain_policy="STOCK POLICY",
        llm="sonnet-5.5",
        llm_args={"api_base": "http://127.0.0.1:9000", "api_key": "local"},
    )

    assert agent.system_prompt == _stock_prompt()
    assert agent.llm == "anthropic/claude-sonnet-5-5"
    assert agent.llm_args["stream"] is True
    assert "model_info" not in agent.llm_args
    assert "extra_body" not in agent.llm_args


def test_gateway_registers_openai_and_anthropic_without_model_calls():
    remote = FakeRemoteGateway()
    gateway = RemoteGateway(
        providers=("openai", "anthropic"),
        gateway_client=remote,
        base_url="http://gateway.test",
    )

    assert gateway.provider_names == ("openai", "anthropic")
    assert gateway.api_base == gateway.provider_api_base("openai")
    assert gateway.provider_api_base("anthropic") != gateway.api_base
    assert remote.registrations == [
        (gateway.run_id, gateway.api_key, ["openai", "anthropic"])
    ]
    gateway.close()
    assert remote.unregistrations == [gateway.run_id]

    with pytest.raises(RemoteGatewayError, match="does not configure providers"):
        RemoteGateway(
            providers=("anthropic",),
            gateway_client=FakeRemoteGateway(("openai",)),
            base_url="http://gateway.test",
        )


def test_admin_client_registers_directly_with_existing_auth(tmp_path):
    token_file = tmp_path / "gateway-admin.token"
    token_file.write_text("fake-admin-token")
    calls = []

    def administer(request):
        calls.append(
            (
                request.method,
                request.url.path,
                request.headers["authorization"],
                json.loads(request.content) if request.content else None,
            )
        )
        return httpx.Response(200, json={})

    client = GatewayAdminClient(
        "https://gateway.test",
        ("openai", "anthropic"),
        admin_token_file=token_file,
        transport=httpx.MockTransport(administer),
    )
    client.register("tau2-offline", "fake-run-token", ["openai", "anthropic"])
    client.unregister("tau2-offline")

    assert calls == [
        (
            "PUT",
            "/admin/runs/tau2-offline",
            "Bearer fake-admin-token",
            {
                "token": "fake-run-token",
                "providers": ["openai", "anthropic"],
            },
        ),
        (
            "DELETE",
            "/admin/runs/tau2-offline",
            "Bearer fake-admin-token",
            None,
        ),
    ]


def test_remote_admin_client_registers_and_unregisters_offline(tmp_path):
    token_file = tmp_path / "admin-token"
    token_file.write_text("fake-admin-token")
    calls = []

    def handler(request):
        calls.append(
            (
                request.method,
                request.url.path,
                request.headers.get("authorization") == "Bearer fake-admin-token",
                json.loads(request.content) if request.content else None,
            )
        )
        return httpx.Response(200, json={})

    client = GatewayAdminClient(
        "https://gateway.example",
        ("openai", "anthropic"),
        admin_token_file=token_file,
        transport=httpx.MockTransport(handler),
    )
    client.register("run.test", "fake-run-token", ["openai", "anthropic"])
    client.unregister("run.test")

    assert calls == [
        (
            "PUT",
            "/admin/runs/run.test",
            True,
            {"token": "fake-run-token", "providers": ["openai", "anthropic"]},
        ),
        ("DELETE", "/admin/runs/run.test", True, None),
    ]


def test_anthropic_prompt_and_response_pass_through_gateway():
    server = HTTPServer(("127.0.0.1", 0), FakeAnthropic)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    gateway = RemoteGateway(
        providers=("anthropic",),
        gateway_client=FakeRemoteGateway(("anthropic",)),
        base_url=f"http://127.0.0.1:{server.server_port}",
    )
    try:
        agent = StockGatewayAgent(
            tools=[],
            domain_policy="STOCK POLICY",
            llm="haiku-5.5",
            llm_args={
                "api_base": gateway.provider_api_base("anthropic"),
                "api_key": gateway.api_key,
            },
            session_id="test-anthropic-session",
        )
        response, _ = agent.generate_next_message(
            UserMessage(role="user", content="Reply with exactly OK."),
            agent.get_init_state(),
        )
    finally:
        gateway.close()
        server.shutdown()
        server.server_close()

    assert response.content == "OK", response.raw_data
    assert response.cost is None
    assert response.raw_data["provider"] == "claude_subscription_gateway"
    assert response.raw_data["requested_model"] == "haiku-5.5"
    assert response.raw_data["provider_model"] == "claude-haiku-5-5"
    assert response.raw_data["observed_model"] == "claude-haiku-5-5"
    assert FakeAnthropic.path_seen == f"/runs/{gateway.run_id}/anthropic/v1/messages"
    assert FakeAnthropic.run_token_seen == gateway.api_key
    assert FakeAnthropic.seen["model"] == "claude-haiku-5-5"
    assert FakeAnthropic.seen["system"] == [{"type": "text", "text": _stock_prompt()}]
    assert FakeAnthropic.seen["messages"] == [
        {
            "role": "user",
            "content": [{"type": "text", "text": "Reply with exactly OK."}],
        }
    ]


def test_admin_client_uses_ssh_without_local_token_file():
    with patch("tau2.agent.remote_gateway.subprocess.run") as run:
        run.return_value = subprocess.CompletedProcess([], 0)
        client = GatewayAdminClient(
            "http://127.0.0.1:18780",
            ("openai",),
            ssh_host="dev-vm",
        )
        client.register("tau2-offline", "fake-run-token", ["openai"])
        client.unregister("tau2-offline")

        first = run.call_args_list[0]
        assert "dev-vm" in first.args[0]
        assert json.loads(first.kwargs["input"]) == [
            "PUT",
            "tau2-offline",
            {"token": "fake-run-token", "providers": ["openai"]},
        ]
        assert (
            run.call_args_list[1].kwargs["input"] == '["DELETE", "tau2-offline", null]'
        )
