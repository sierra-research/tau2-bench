feat(voice): add minicpm_o5 audio-native provider (ModelBest MiniCPM-o 5.0)

Adds a transport adapter for **MiniCPM-o 5.0** realtime voice endpoints,
developed by [ModelBest](https://modelbest.cn) (面壁智能).

This is a pure WebSocket client that connects to any MiniCPM-o 5.0
compatible realtime voice agent; the endpoint handles its own ASR, TTS,
and internal orchestration behind a single WebSocket connection.

**Wire protocol:**
- 16 kHz float32 uplink via `input.append`
- 24 kHz float32 downlink via `response.spoken.delta`
- Standard tool-call flow (`response.tool_call.done` / `input.tool_result`)
- Protocol versions 4 and 5 (v5 adds `input_mode` and the omni video
  contract; audio event shapes are identical between versions)

**Configuration:**

| Env var | Description |
|---|---|
| `TAU2_O5_URL` | WebSocket URL of the MiniCPM-o 5.0 endpoint (required) |
| `TAU2_O5_GATEWAY_TOKEN` | Bearer token for authentication (required) |
| `TAU2_O5_PROTOCOL` | Protocol version, `"4"` or `"5"` (default: `"5"`) |
| `TAU2_O5_REF_AUDIO` | Path to a 16 kHz mono WAV reference voice (optional) |
| `TAU2_O5_QUEUE_TIMEOUT_S` | Seconds to wait for a worker slot (default: `600`) |

**Usage:**
```bash
export TAU2_O5_URL=wss://your-minicpm-endpoint.example.com/v1/realtime
export TAU2_O5_GATEWAY_TOKEN=your-token

tau2 run --audio-native --audio-native-provider minicpm_o5 \
  --audio-native-model MiniCPM-o-5.0 --domain airline
```

Includes offline unit tests (no endpoint needed to run the test suite).

🤖 Generated with [Claude Code](https://claude.com/claude-code)
