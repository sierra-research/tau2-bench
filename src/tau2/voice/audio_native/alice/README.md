# A.L.I.C.E. (`alice`) Audio-Native Provider

Discrete-time telephony adapter for **A.L.I.C.E.** (**Project Alicization**), a cascaded full-duplex voice agent connected over WebSocket using 8 kHz G.711 μ-law telephony audio.

## Architecture & Honest Timing

1. **Transport**: Connects to `ALICE_WS_URL` (`ws://` or `wss://`) with an optional `Authorization: Bearer <ALICE_API_KEY>` header, speaking the OpenAI Realtime GA WebSocket protocol (`session.update`, `input_audio_buffer.append`, `response.output_audio.delta`, `response.output_audio_transcript.delta`, `response.function_call_arguments.done`, `conversation.item.create`, `conversation.item.truncate`).
2. **Played-Audio Transcript Alignment (`PlayedClauseTranscript`)**: A.L.I.C.E. streams audio clause by clause and emits each clause's text at clause onset. The adapter holds an open clause's words until its byte span `[start_byte, end_byte]` is closed (by the next clause's onset or `response.output_audio.done` / `response.done`) and then reveals text proportionally to audio actually played on τ-bench's 200 ms tick clock (bounded within at most one incoming audio chunk / tick).
3. **Exact Barge-In Truncation**: On `input_audio_buffer.speech_started` or `response.cancelled`, buffered unplayed audio is dropped, the active tick is truncated at `audio_start_ms`, cumulative played milliseconds are sent via `conversation.item.truncate`, and all unplayed words are permanently discarded.
4. **Played-PCM Speech Detection (`mark_played_speech`)**: Each tick's `contains_speech` flag is computed from the actually played audio decoded to PCM16 (peak amplitude `> 32`, matching the Phonic and OpenAI Live adapters), preventing leading or trailing TTS silence from being miscounted as speech.
5. **Cascaded Registration**: Registered under `AUDIO_NATIVE_PROVIDER_TYPES["alice"] = "cascaded"`, so τ-bench supplies its standard `CASCADED_MODEL_INSTRUCTION` alongside the unmodified domain policy and tool schemas.

## Environment Variables

| Variable | Required | Description |
| --- | :---: | --- |
| `ALICE_WS_URL` | Yes | WebSocket endpoint URL (e.g. `wss://host.example.com/v1/realtime` or `ws://127.0.0.1:19880/v1/realtime`). Credentials and query strings are stripped before recording `agent_info.llm_args`. |
| `ALICE_API_KEY` | No | Optional Bearer token sent in the `Authorization` header (never recorded in trajectories). |

## Usage

```bash
export ALICE_WS_URL="wss://your-alice-host.example.com/v1/realtime"
export ALICE_API_KEY="your-endpoint-token"

tau2 run --audio-native \
  --audio-native-provider alice \
  --audio-native-model alice \
  --benchmark voice-v1 \
  --speech-complexity regular \
  --save-to alice-voice-v1
```

## Component Licenses & Attributions (A.L.I.C.E. Evaluation Stack)

- **TTS**: Built with Fish Audio (`fishaudio/s2-pro`, Fish Audio Research License). Generated audio outputs must not be used to train, distill, or improve other foundation generative models.
- **Reference Voice**: The LJ Speech Dataset v1.1 (Public Domain, CC0).
- **Turn-Taking**: VoxTurn v1 (`CC BY-NC 4.0`, non-commercial research/benchmark evaluation) & Silero VAD (`MIT`).
- **ASR / Judge / Speaker Verification**: Qwen3-ASR-1.7B, Qwen3.8-27B, and CAM++ (`Apache-2.0`).
