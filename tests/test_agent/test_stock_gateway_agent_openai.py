import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from tau2.agent.llm_agent import LLMAgent
from tau2.agent.remote_gateway import RemoteGateway
from tau2.agent.stock_gateway_agent import DEFAULT_TARGET_MODEL, StockGatewayAgent
from tau2.data_model.message import UserMessage


class FakeRemoteGateway:
    providers = ("openai",)

    def register(self, run_id, token, providers):
        self.registration = (run_id, token, providers)

    def unregister(self, run_id):
        self.unregistered = run_id


class FakeChatGPT(BaseHTTPRequestHandler):
    seen = {}
    path_seen = None
    authorization_seen = None

    def do_POST(self):
        type(self).path_seen = self.path
        type(self).authorization_seen = self.headers.get("authorization")
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen = payload
        item = {
            "id": "msg_1",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "OK", "annotations": []}],
        }
        response = {
            "id": "resp_1",
            "object": "response",
            "created_at": 1796949000,
            "status": "completed",
            "model": DEFAULT_TARGET_MODEL,
            "output": [item],
            "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
        }
        events = [
            {
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "delta": "OK",
                "sequence_number": 1,
            },
            {
                "type": "response.output_text.done",
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "text": "OK",
                "sequence_number": 2,
            },
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": item,
                "sequence_number": 3,
            },
            {"type": "response.completed", "response": response, "sequence_number": 4},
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


def test_stock_agent_preserves_llm_agent_prompt():
    agent = StockGatewayAgent(
        tools=[],
        domain_policy="STOCK POLICY",
        llm=DEFAULT_TARGET_MODEL,
        llm_args={"api_base": "http://127.0.0.1:9000", "api_key": "local"},
    )

    assert agent.system_prompt == _stock_prompt()


def test_stock_prompt_and_response_pass_through_gateway():
    server = HTTPServer(("127.0.0.1", 0), FakeChatGPT)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    remote = FakeRemoteGateway()
    gateway = RemoteGateway(
        gateway_client=remote,
        base_url=f"http://127.0.0.1:{server.server_port}",
    )
    try:
        agent = StockGatewayAgent(
            tools=[],
            domain_policy="STOCK POLICY",
            llm=DEFAULT_TARGET_MODEL,
            llm_args={"api_base": gateway.api_base, "api_key": gateway.api_key},
            session_id="test-session",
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
    assert response.raw_data["provider"] == "codex_subscription_gateway"
    assert response.raw_data["requested_model"] == DEFAULT_TARGET_MODEL
    assert response.raw_data["observed_model"] == DEFAULT_TARGET_MODEL
    assert FakeChatGPT.path_seen == f"/runs/{gateway.run_id}/openai/responses"
    assert FakeChatGPT.authorization_seen == f"Bearer {gateway.api_key}"
    assert len(FakeChatGPT.seen["input"]) == 1
    assert FakeChatGPT.seen["instructions"] == _stock_prompt()
    assert FakeChatGPT.seen["store"] is False
    user = FakeChatGPT.seen["input"][0]
    assert user["role"] == "user"
    assert user["content"][0]["text"] == "Reply with exactly OK."
