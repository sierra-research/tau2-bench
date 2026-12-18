# Audio Native Providers

Full-duplex voice evaluation via provider-specific realtime APIs. Each provider connects to a different voice AI service and exposes the same `DiscreteTimeAdapter` interface to the simulation framework.

## Supported Providers

| Provider | Type | API | Model |
|----------|------|-----|-------|
| **openai** | Native audio | OpenAI Realtime API | gpt-realtime-1.5 |
| **openai_live** | Native audio | OpenAI GPT Live | gpt-live-1 |
| **gemini** | Native audio | Google Gemini Live | gemini-3.8-live-extended-thinking |
| **xai** | Native audio | xAI Grok Voice Agent | grok-voice-think-fast-2.0 |
| **nova** | Native audio | Amazon Nova Sonic | amazon.nova-2-sonic-v1:0 |
| **qwen** | Native audio | Alibaba Qwen Omni | qwen3-omni-flash-realtime |
| **avartha_pipecat** | Hosted voice agent | Avartha over Pipecat SmallWebRTC | Agent URL (`--avartha-base-url`) |
| **atoms** | Cascaded voice agent (smallest.ai) | Hosted Atoms endpoint over a Twilio media stream | electron-2.0 |
| **phonic** | Native audio | Phonic speech-to-speech | phonic-1 |
| **resia_fullplex** | Native audio | Resia Fullplex Live API (GPT-Live protocol, WebSocket) | resia-fullplex-1 |
| **smallest** | Hosted voice agent | Smallest AI Hydra over WebSocket | Label (`--audio-native-model`, default `hydra`) |
| **digiself** | Hosted voice agent | DigiSelf Speech to Speech over WebSocket | digiself-voice-1 (level by `--reasoning-effort`, default high) |
| **livekit** | Cascaded (STT→LLM→TTS) | LiveKit + Deepgram + OpenAI | Configurable |

## Architecture

```
DiscreteTimeAdapter (adapter.py)          ← shared base class
├── _async_run_tick()                     ← template method: buffering, transcript, timing
├── _send_audio_chunked()                 ← shared VoIP send helper
├── StreamingTelephonyConverter           ← shared audio format conversion (audio_converter.py)
│
├── gemini/discrete_time_adapter.py       ← implements _execute_tick + _flush_pending_tool_results
├── openai/discrete_time_adapter.py
├── xai/discrete_time_adapter.py
├── qwen/discrete_time_adapter.py
├── nova/discrete_time_adapter.py
├── avartha_pipecat/discrete_time_adapter.py
├── atoms/discrete_time_adapter.py       ← hosted Atoms bot over a Twilio media stream (see atoms/README.md)
├── phonic/discrete_time_adapter.py       ← realtime audio pump (see phonic/README.md)
├── smallest/discrete_time_adapter.py     ← Hydra over WebSocket, server-side turn-taking (see smallest/README.md)
├── digiself/discrete_time_adapter.py     ← realtime audio pump, server-side turn-taking (see digiself/README.md)
└── livekit/discrete_time_adapter.py      ← own run_tick (cascaded pipeline, different interaction model)
```

Each provider has:
- `provider.py` — WebSocket/API client (connect, send audio, receive events)
- `events.py` — Pydantic models for provider-specific event types
- `discrete_time_adapter.py` — Implements `_execute_tick()`: convert audio, send, receive, process events

The base class handles: TickResult creation, audio buffering/capping, proportional transcript distribution, barge-in buffer clearing, tool result queuing, tick timing enforcement, and cumulative state tracking.

## Avartha

Call a hosted Avartha agent over Pipecat SmallWebRTC (requires the `live`
extra and `AVARTHA_API_KEY`):

```bash
export AVARTHA_API_KEY=<your-api-key>
tau2 run --audio-native --benchmark none --domain retail \
  --audio-native-provider avartha_pipecat \
  --avartha-base-url https://<host>/inference/serverless/pipecat/v1/public/<agent_id> \
  --num-tasks 1
```

The adapter installs the domain policy as the call's prompt, registers the
domain tools, and records the call's session ID on each simulation. See the
[Avartha provider guide](avartha_pipecat/README.md) for the protocol,
options, and live test setup.

## Smallest

Call a Smallest AI Hydra speech-to-speech server over its `/v1/hydra`
WebSocket (requires the `voice` extra and `SMALLEST_WS_URL`):

```bash
export SMALLEST_WS_URL=wss://<host>/v1/hydra
tau2 run --audio-native --benchmark none --domain retail \
  --audio-native-provider smallest --audio-native-model <hydra-version> \
  --num-tasks 1
```

Hydra runs the conversation, including turn-taking, server-side; the adapter
sends the domain policy and tool schemas when the call starts, executes no
tools itself, and records Hydra's session ID on each simulation. See the
[Smallest provider guide](smallest/README.md) for the protocol, transcript
pacing, and live test setup.

## DigiSelf

Call DigiSelf's Speech to Speech API over its WebSocket (requires the `voice`
extra, `DIGISELF_API_KEY` and `DIGISELF_VOICE`):

```bash
export DIGISELF_VOICE=<voice-id>
tau2 run --audio-native --benchmark none --domain retail \
  --audio-native-provider digiself --num-tasks 1
```

DigiSelf runs the conversation, including turn-taking, server-side and on the
wall clock; the adapter sends the domain policy and tool schemas when the call
starts, streams the caller's audio in real time whatever the orchestrator is
doing, executes no tools itself, and records DigiSelf's session ID on each
simulation. See the [DigiSelf provider guide](digiself/README.md) for how
simulated and wall-clock time relate, transcript pacing, and the tests.

## Adding a New Provider

1. Create `provider.py` with `connect()`, `send_audio()`, `receive_events_for_duration()`, `send_tool_result()`
2. Create `events.py` with typed event models and a `parse_*_event()` function
3. Create `discrete_time_adapter.py` extending `DiscreteTimeAdapter`:
   - `__init__`: set up converter, chunk size, provider
   - `_execute_tick`: convert audio, send + receive concurrently, process events
   - `_flush_pending_tool_results`: send queued tool results to API
   - `connect` / `disconnect` / `run_tick` / `is_connected`: lifecycle (use `BackgroundAsyncLoop`)
4. Register in `adapter.py` `create_adapter()` factory
5. Add to `config.py` (model, sample rates, endpoints)
6. Run `test_provider_suite.py` to validate

## Testing

```bash
# Run suite for all available providers
uv run tests/test_voice/test_audio_native/run_provider_suite.py

# Run for a specific provider
uv run pytest tests/test_voice/test_audio_native/test_provider_suite.py -v -k gemini
```

See `test_provider_suite.py` docstring for architecture details.
