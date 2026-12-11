# Poppy conversation adapter

`tau2.pap` exposes a stock half-duplex agent through Poppy 1.0 conversations. The agent and its tool schema, policy, and environment come from the existing domain; there is no additional prompt wrapper or simulated user.

## Components

- `runner.py` executes the existing agent/tool loop until the next customer-facing reply.
- `conversations.py` owns conversation identity, request-ID deduplication, event history, cursors, and close behavior without an HTTP dependency.
- `server.py` maps that state to FastAPI routes: start, message, events, and close. The initial implementation does not claim handoff or Direct Conversation support.

Each conversation gets a fresh agent. An injected environment determines whether state is shared across conversations.

## Development server

Run on loopback with the development Session decoder:

```sh
uv run python -m tau2.pap \
  --llm openai/gpt-6-luna \
  --llm-args '{"api_base":"http://127.0.0.1:9000","api_key":"local-run-token"}' \
  --allow-unverified-sessions
```

The explicit flag is required because `UnverifiedSessionValidator` decodes `iss`, `sub`, and `sid` without verifying the Session signature. It is for local development only. Other deployments must call `create_app` with a validator that authenticates the Session before using its claims.

The endpoint is `http://127.0.0.1:8000/poppy/conversations`. Requests require `Poppy-Version: 1.0` and a `Poppy-Session` header with those claims. A start returns `201` with `conversation_id`; messages and close return `202`; event reads return the event list, cursor, and conversation state. `wait` and `cursor` are supported on posts and reads. Repeating a start with the same request ID returns the existing conversation; changing the body or path returns `request_id_conflict`.

## Verification

```sh
uv run pytest tests/test_pap -q
uv run ruff check src/tau2/pap tests/test_pap
```

The tests exercise actual HTTP requests through FastAPI and execute an original airline tool through the half-duplex runner. The separate `pap_mcp` package in `chughtapan/pap-measurement-paper` exposes these Poppy operations to arbitrary MCP clients through FastMCP.
