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
└── livekit/discrete_time_adapter.py      ← own run_tick (cascaded pipeline, different interaction model)
```

Each provider has:
- `provider.py` — WebSocket/API client (connect, send audio, receive events)
- `events.py` — Pydantic models for provider-specific event types
- `discrete_time_adapter.py` — Implements `_execute_tick()`: convert audio, send, receive, process events

The base class handles: TickResult creation, audio buffering/capping, proportional transcript distribution, barge-in buffer clearing, tool result queuing, tick timing enforcement, and cumulative state tracking.

## OpenAI Realtime interruptions

The WebSocket adapter stops playback on `input_audio_buffer.speech_started`
by default. To keep detecting speech while the assistant continues speaking,
pass a VAD configuration to the adapter, `DiscreteTimeAudioNativeAgent`,
or `create_discrete_time_audio_native_agent` in Python.

```python
from tau2.voice.audio_native.openai import OpenAIVADConfig

vad = OpenAIVADConfig(interrupt_response=False)
adapter.connect(system_prompt, tools, vad_config=vad)
```

The same `vad_config=vad` keyword works with the agent factory, including
when it receives an `audio_native_config`. This Python setting applies to
both `server_vad` and `semantic_vad`. It leaves
`create_response` unchanged. Disabling automatic interruption does not
add an interruption policy. The application or endpoint must decide when
to cancel a response.

On `response.done` with `response.status == "cancelled"`, the adapter drops
unplayed audio for the matching response ID before releasing the next
transcript fragment. It reports the played duration of each affected item
via `conversation.item.truncate`. With automatic interruption enabled,
the adapter cuts at the reported `audio_start_ms` within the current tick.
This input timestamp includes the configured VAD prefix. It cannot undo
playback from earlier ticks. A timed onset protects the current tick's
audible prefix even if a closed item ends exactly at the onset. A
cancellation without a timestamp still drops later queued audio for
that response. A speech onset also stops the open audio streams of
concurrent responses, even between packets when their queues are empty.
The first known response ID owns an item. An audio end seals the media
but still allows trailing text. The first terminal response status closes
the response. Repeated terminal events remain visible in the event log
without changing playback or recording usage again.
Within one tick a matching `speech_stopped` permits a second cut for a
different input item with a later onset. The adapter remembers accepted
input item IDs even when nothing needed truncation. Repeating that ID
cannot cut a replacement response in this tick or the next.

Provider media advances playback time even on an inactive tick. Local
padding never counts toward the duration reported to the server. Only
active frames can receive a transcript correction. Text on inactive
media waits for the next active frame of the same item or confirmation
of its played prefix. Without a prior active frame there is no correction
target. Live captions follow their own delivery rules.

For each item, the adapter records a
new span when both audio and text have advanced. A text-only batch after
unpaired audio may include words for audio still in flight, even while
an earlier span is playing. The adapter waits for more audio, a media end
or confirmation. A media end can release text on a remaining audible
fragment. Revising a fragment already played requires confirmation.
This can delay text or leave it out if the stream stops without further
evidence. An explicit `completed` status on the output item or its
response can confirm the remaining text. The event name alone is
insufficient because a cancelled response also emits terminal events.
See the [Realtime server event reference](https://developers.openai.com/api/reference/resources/realtime/server-events/).

This evaluation client uses the first explicit item outcome available
before or at response closure. It reads that status from
`response.output_item.done` or the matching entry in `response.done`.
An explicitly completed item may correct its own played prefix even when
the parent is cancelled, incomplete or failed. An incomplete item cannot
use a successful parent to confirm its missing text. When item status is
absent, only a successful response can supply confirmation. A later item
notification cannot reopen a closed response. Snapshot text is never used.

At a timed cut the adapter seals the pairing at the speech event. Later
events in the same receive batch follow the same rule as later ticks.
A text-only arrival next to the cut can describe audio still in flight.
The adapter retains any earlier paired span and estimates the unresolved
tail once on confirmation. Media received after a cut can refine that
estimate but cannot resume playback. For example, 300 ms of a 400 ms
span with equally spaced markers AB followed by CD can produce ABC.
Byte offsets use integer ceiling division to keep exact boundaries exact.

If the audio already played in full, the adapter sends a replacement for
the last audible fragment in `raw_data["transcript_revisions"]`, keyed by
output item ID. The agent, the caller and the recorded trajectory apply it
to their own history. A shared frame keeps its per-item split in
`transcript_parts`. The original `proportional_transcript` remains available
for auditing. A correction does not mark a silent tick as speech, append a
new turn, or change a prompt already submitted for inference. A consumer
reading raw frame text alone must also process revisions to reconstruct
the final transcript.

Provider completion and local playback are separate. A closed item that
fits before the reported onset needs no cut. A live stream still needs
to stop between packets. If the endpoint subsequently confirms success,
only text up to the actual played position is eligible for a correction.
The remaining audio stays discarded. A zero-byte packet cannot claim
ownership of a frame or move a correction to another item.

For example, if 400 ms of a 600 ms span played, six equally spaced
markers yield four audible markers. A late completion can repair that
prefix without speaking on a silent tick. If an unpaired suffix arrived
in the cut batch itself, some audio was discarded and the media end is
unknown, a later bare status is ambiguous. Keep the earlier text boundary
until a media end establishes the span. Zero playback, an incomplete
item or an unsuccessful response alone cannot supply a correction.

Launa uses a service-wide cancellation. When a timed onset already
protected the audible prefix, its interruption notification discards only
subsequent audio. An item that finished exactly at the onset keeps its
text on the last audible tick. Launa can supply its own final transcript
without a separate OpenAI completion status.

For Realtime and Launa, playback and timed cuts count every byte. Each
item's text span starts at its first non-silent sample, including inside
a packet. Pauses within the span still count toward elapsed time. A
silent item cannot borrow another item's speech to show text or receive
a correction. If only trailing silence was cut, a successful completion
can still confirm all of the spoken text.

A shared tick keeps its physical item IDs. When audible order differs
or an item resumes within that tick, the recording also carries the
ordered runs and any character splits needed for replay. Late text
corrects the last audible tick for that item. It does not redistribute
a late transcript across earlier ticks.

Timing within a span is still an estimate without word timestamps. The
caller's turn-taking thresholds are unchanged.

With automatic interruption disabled, an already completed response can
finish playing even if new audio arrives. An application that needs to stop
that local backlog must handle it separately. Cancelling generation alone
cannot stop playback once generation has ended.
See [OpenAI's WebSocket interruption guidance](https://developers.openai.com/api/docs/guides/realtime-conversations#interruption-and-truncation).

## Transcript item boundaries

Agent, caller and scoring views preserve text ownership when an item
contributes audio with no new text. This includes shared ticks and adjacent
single-item ticks carrying explicit playback metadata. Existing spaces
are kept. A change of text owner inserts a single separator only when
neither fragment supplies whitespace. Older frames without evidence
use the original fallback.

The same separator rule applies when a later completion revises a shared
frame. Media completion alone cannot rewrite text on a drained item.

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
