feat(leaderboard): add MiniCPM-o 5.0 (ModelBest) voice-v1 submission

## Summary

Adds a three-domain English voice (`voice-v1`) leaderboard submission for
**MiniCPM-o 5.0**, developed by [ModelBest](https://modelbest.cn) (面壁智能).

The evaluated system is a CPM-o Desktop voice agent with MiniCPM-o 5.0 as
the front-end voice model and gpt-6-astra (medium) as the backend model
for delegated tool work.

## Results

| Domain | Passed / scored | pass@1 |
|---|---:|---:|
| airline | 42 / 50 | 84.0% |
| retail | 91 / 114 | 79.8% |
| telecom | 106 / 111 | 95.5% |
| **Overall (equal mean)** | | **86.4** |

Telecom has 3 `infrastructure_error` simulations excluded from the
denominator by `compute_metrics`.

## Trajectories

https://huggingface.co/datasets/mb-liuyao/tau-voice-o5-modelbest-2026-12-11

The package contains `results.json`, `simulations/` and the canonical call
audio for every scored call (1,487 files, 4.2 GB).

## Configuration

| Item | Value |
|---|---|
| Benchmark | `voice-v1` (English frame `english-base-v1`) |
| Agent | `minicpm_o5` — CPM-o Desktop |
| User simulator | `openai/gpt-5.5`, reasoning low (v1.1) |
| Interruption / backchannel | `gpt-5.4-mini` |
| Semantic judge | `gpt-5.5`, low |
| NL-assertion judge | `gpt-5.4-mini-2026-03-17`, low |
| User TTS | `elevenlabs/eleven_v3` via TTS Center |
| Caller voices | Modelled on official personas (own voice IDs) |
| Tick / max steps | 0.2 s / 2400 s |
| Backend | `gpt-6-astra`, medium |

## Submission type: custom

The benchmark-side tasks, policies, tools, user simulator and judges are
unchanged (`modified_prompts: false`, `omitted_questions: false`). This
entry is custom for two reasons:

1. **Provider**: The submitted trajectories were produced by an earlier
   build of the CPM-o Desktop agent that routed the model's tool calls to τ² over a
   local tool bridge. The tools were executed by τ²'s orchestrator in the
   official environment — the same execution path and scoring as the
   standard tool-call flow — but the transport required a co-located
   bridge that maintainers cannot run with the released code. The
   companion adapter PR (#844) adds a standard `minicpm_o5` provider
   (`response.tool_call.done` / `input.tool_result` over WebSocket); we
   will rerun the three domains with it.

2. **Reviewer**: The default `claude-opus-4-5` hallucination reviewer was
   unavailable on our gateway at run time (`review_status=failed`, no calls
   rerun). An offline re-review with `claude-opus-4-5-20251101` flagged 2
   of the 275 scored simulations, both currently passing.

## Checklist

- [x] `submission.json` follows the schema and passes `tau2 submit validate`
- [x] `modality: "voice"`, `voice_config` present
- [x] `manifest.json` updated (`voice_submissions`)
- [x] regular speech complexity only
- [x] one trial per task, full 278-task frame
- [x] trajectory archive link (Hugging Face)
- [ ] `minicpm_o5` adapter merged (PR #844)
- [ ] standard rerun with adapter + default reviewer
