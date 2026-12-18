# DigiSelf

The `digiself` provider connects τ-voice to DigiSelf's Speech to Speech API over
its WebSocket. DigiSelf runs the conversation on its server and on the wall
clock: voice detection, turn-taking and barge-in. τ-voice
sends the benchmark's system prompt and tool schemas when the call starts, and
benchmark tools execute in τ-voice: DigiSelf executes no tools.

## Setup

Install the `voice` extra and set the key and the agent's voice:

```bash
uv sync --extra voice
# Set DIGISELF_API_KEY through your secret-management mechanism.
export DIGISELF_VOICE=<voice-id>   # required
```

| Variable | Description |
|---|---|
| `DIGISELF_API_KEY` | Sent as `Authorization: Bearer <key>` (required). It is never logged |
| `DIGISELF_VOICE` | The agent's voice, a DigiSelf voice ID (required) |
| `DIGISELF_REALTIME_URL` | The API's WebSocket URL (default `wss://realtime-agent.digiself.tech/v1/realtime`). `ws://` is accepted only for a local server, so the key never travels in plaintext |
| `DIGISELF_SESSION_EXTRA` | A JSON object merged into the call's `session.update`, for experiments against a server that accepts further settings. A released run sets none; the run records the value |

`--audio-native-model` is a label recorded with the results (`digiself-voice-1`
by default); the API has one model, so the label is not sent.
`--reasoning-effort` selects the session's `intelligence_level`: `high` (the
default) and `xhigh` select `high`, lower values select `standard`. The run's
language is sent as the session's `language` (`en` unless `--language` says
otherwise). `--voice` is not supported (use `DIGISELF_VOICE`). Only telephony audio (8 kHz μ-law) is
supported.

## Evaluation

```bash
# The caller's LLM and TTS run beside the ticks (realtime generation, the default for digiself).
tau2 run --audio-native --audio-native-provider digiself --benchmark voice-v1

# The same with the standard caller, whose ticks block while it generates (see below).
tau2 run --audio-native --audio-native-provider digiself --benchmark voice-v1 \
  --no-realtime-generation
```

## Session

The call starts with one `session.update`: the system prompt as
`instructions`, the tools as `{"type": "function", name, description,
parameters}`, `tool_choice: "auto"`, the language, PCM16 input at 16 kHz and
output at 24 kHz, and the voice. It turns off the agent's own backchannels
(`backchannel: false`) and its speaking up after a silence
(`proactive_speech: "off"`). `connect` returns when the server answers
`session.updated`, within 30 s; an `error` or silence fails the connection.

The agent is never asked to speak first. τ-voice gives the caller the agent's
greeting as text ("Hi! How can I help you today?", one silent tick), so the
caller opens the call, and the adapter sends no `response.create` of its own.

DigiSelf's session ID is saved as `provider_session_id` on each simulation. The
adapter records no usage or cost for the agent.

## Simulated time and wall-clock time

τ-voice advances in ticks of simulated time (200 ms). Between two ticks the
orchestrator can block for seconds of wall-clock time: the user simulator's LLM
and TTS before the caller speaks, its listener checks while the agent speaks,
a tool. DigiSelf cannot be paused, so the adapter keeps the two clocks apart.

**Ticks keep to a wall-clock grid while the orchestrator keeps up.** A tick
that is entered up to 60 ms late still starts on the grid and ends early, so
five ticks take one second however long the orchestrator's own work takes
between them. A tick entered later than that means the orchestrator was
blocked: simulated time stood still for the stall, and the grid restarts at
that tick. Simulated time never catches up afterwards (running the missed
ticks at once would hand the server a burst of caller audio).

**The caller's audio is sent by a pump, on the wall clock.** Each tick's
8 kHz μ-law audio is converted to 16 kHz PCM16 with a windowed-sinc filter
(`CallerAudioUpsampler`, which leaves no mirror image of the voice above
4 kHz) and queued. The pump sends one 20 ms binary frame every 20 ms for the
whole call: queued audio, or digital silence when nothing is queued. At the
start of the call and after a stall the queue restarts 60 ms deep, so that the
ticks that follow can be up to 40 ms late without a gap in the caller's audio.
The caller's audio therefore leaves about 60 ms after its tick handed it over,
and that delay is part of every response time measured for the agent.

**While the orchestrator is blocked the agent hears silence**: zeros, at the
same 20 ms cadence, for exactly as long as the stall lasts. Before the caller
speaks, that is a caller who takes a few seconds to answer. The caller's own
audio is never held back, sped up or dropped.

A second pump reads the server's events continuously and stamps each with its
arrival time. The adapter logs the totals of both clocks when a call ends
(audio sent, silence sent, stalls, the longest agent-audio queue).

## Agent audio

The server paces a reply's audio in real time, about 100 ms ahead of playback,
and sends nothing between utterances. The adapter places audio in the tick at
the offset at which it arrived:

- Audio that arrives while earlier audio is still queued plays right after it.
  The 100 ms sent ahead therefore stay queued as a cushion against jitter.
- Audio that arrives when nothing is queued starts at its arrival offset, with
  silence before it. A reply starts inside its tick where it began, and a
  pause in the stream stays a pause. A gap under 40 ms counts as jitter.
- A silent tick inside a reply that is still being sent carries the reply's
  utterance ID, so the reply stays one utterance.

A tick is classified as speech from the audio it played (PCM16 peak above 32),
as in the Phonic and OpenAI Live adapters.

**Audio that arrives while the orchestrator is blocked** is all due when the
next tick starts. It is queued and played in order, one tick of audio per
tick, and nothing is dropped. The alternatives lose more: dropping it would
remove words the agent believes it said, and the reply's text would have to be
dropped with it; playing it faster would change the agent's voice. The queue
cannot grow from reply to reply. A gap in the server's stream is only kept
when nothing is queued, so every pause in the agent's speech shortens the
queue by its length, and the caller does not answer before the queue has
played out. Its length is at most the time the orchestrator was blocked during
one stretch of agent speech.

While audio is queued, the server is ahead of the caller by the length of the
queue. Two things follow, both limited to runs in which ticks block:

- When the caller barges in, the server counts as spoken some words the caller
  has not heard. The adapter discards that audio and never shows its text, but
  the agent's own record of the call includes it. The API has no event to
  report how much was played.
- The server may have finished a reply that is still queued here. It then
  reports the caller's next speech with `speech_started` as an ordinary turn,
  even if it is a backchannel; the adapter cuts the queue as for a barge-in.

With realtime generation, the default for this provider, the user simulator's
LLM and TTS run beside the ticks, the orchestrator does not block, simulated
time is wall-clock time, and the queue stays at the 100 ms the server sends
ahead. That is how a DigiSelf call runs outside the benchmark, and how Avartha
and OpenAI Live run by default. `--no-realtime-generation` selects the standard
caller. The saved run records the setting.

## Barge-in

DigiSelf decides barge-ins itself. While the agent is silent,
`input_audio_buffer.speech_started` marks the caller's speech. While the agent
speaks, the server sends it only once it has decided that the caller's words
stop the reply. The adapter therefore cuts on `speech_started` whenever agent
audio is queued or a reply is being sent: audio placed before the event's
arrival has played, the rest is discarded, and later audio of that reply is
skipped. A `response.done` with status `cancelled` does the same for its
reply; a reply taken back before any audio is not recorded as a cut.

## Tools

A tool call (`response.function_call_arguments.done`, repeated in the
`response.output_item.done` of its `function_call` item) becomes a τ-voice tool
call, once per `call_id`, on the tick in which it arrives. Results go back on
the next tick: one `conversation.item.create` (`function_call_output`) per
result, then one `response.create` for the batch.

## Transcript pacing

The caller never sees agent words before the audio that speaks them has
played. A reply's text arrives in pieces. The reveal is the smallest adapter's
cap, with one more rule per piece (`pacing.py`):

- After `s` seconds of a reply's audio have played, at most `floor(15 × s)`
  of its characters are shown, with the proportional rule as a second limit.
- A piece is held until the audio that had been received when it arrived has
  played, and is then shown at that rate, counted from there.
- When the reply ends `completed` and all of its audio has played, the rest of
  its text is shown.
- When the reply ends `cancelled`, the `transcript` of its closing
  `response.done` is the part that was spoken. It replaces the text not shown
  yet, so words the agent never reached are never shown. If the cut discarded
  no more than the 100 ms sent ahead, all of it is shown; otherwise it is
  shown in proportion to the audio played.
- A completed reply whose queued audio the adapter cut is treated the same
  way: the rest of its text is shown only if the cut discarded no more than
  those 100 ms.

Every saved run records the cap as
`info.agent_info.llm_args.transcript_reveal_cps` (15), next to `session_extra`,
the value of `DIGISELF_SESSION_EXTRA` (`{}` when it is not set).

## Tests

```bash
uv run pytest tests/test_voice/test_audio_native/test_digiself -q
```

The offline tests run the adapter against a fake DigiSelf server on the
loopback interface (`fake_digiself.py`), which speaks replies in real time as
the server does, and on scripted events with scripted arrival offsets.

Live provider suite:

```bash
DIGISELF_TEST_ENABLED=1 DIGISELF_VOICE=<voice-id> \
uv run pytest tests/test_voice/test_audio_native/test_provider_suite.py \
  -v -s -k digiself
```

In the live suite, `TestUsageReporting` fails by design: the adapter reports
no usage records, and the pricing table has no rate for DigiSelf.
