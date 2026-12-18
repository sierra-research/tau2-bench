# MiniCPM-o 5.0 Provider (ModelBest)

An audio-native provider for **MiniCPM-o 5.0** realtime voice endpoints,
developed by [ModelBest](https://modelbest.cn) (面壁智能).

## Overview

This is a **transport adapter** that connects the τ-bench discrete-time
simulation loop to a MiniCPM-o 5.0 compatible realtime voice agent via
WebSocket. The endpoint is expected to handle its own ASR, TTS, and
internal orchestration behind a single WebSocket connection.

## Configuration

| Environment variable | Description | Default |
|---|---|---|
| `TAU2_O5_URL` | WebSocket URL of the MiniCPM-o 5.0 endpoint | *(required)* |
| `TAU2_O5_GATEWAY_TOKEN` | Bearer token for authentication | *(required)* |
| `TAU2_O5_PROTOCOL` | Protocol version (`"4"` or `"5"`) | `"5"` |
| `TAU2_O5_REF_AUDIO` | Path to a 16 kHz mono WAV reference voice | *(optional)* |
| `TAU2_O5_QUEUE_TIMEOUT_S` | Seconds to wait for a worker slot | `600` |

## Usage

```bash
export TAU2_O5_URL=wss://your-minicpm-endpoint.example.com/v1/realtime
export TAU2_O5_GATEWAY_TOKEN=your-token

tau2 run --audio-native --audio-native-provider minicpm_o5 \
  --audio-native-model MiniCPM-o-5.0 --domain airline
```

## Wire protocol summary

- **Uplink audio**: 16 kHz float32, sent as `input.append` frames
- **Downlink audio**: 24 kHz float32, received in `response.spoken.delta`
- **Tool calls**: `response.tool_call.done` with `call: {name, arguments}`
- **Tool results**: `input.tool_result` with `{tool_call_id, content}`
- **Session lifecycle**: `session.init` → `session.created` → … → `session.closed`

## About ModelBest

[ModelBest](https://modelbest.cn) (面壁智能) develops the MiniCPM series of
efficient large language models, including MiniCPM-o, a multimodal omnimodel
supporting realtime voice interaction.
