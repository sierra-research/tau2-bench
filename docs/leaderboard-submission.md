# Submission guide

This guide covers submitting results to the τ-bench leaderboard at
**[taubench.com](https://taubench.com)**. There are four paths, one per
benchmark generation:

| You ran | Package | Leaderboard tab | Section |
|---|---|---|---|
| `text-v1` (2.0 text, 18 cells) | `benchmark-submission.json` | 2.0 | [2.0 benchmarks](#20-benchmarks-text-v1-voice-v2-banking-and-entity) |
| `voice-v2` (2.0 voice, τ-i18n, 18 cells) | `benchmark-submission.json` + `benchmark-diagnostics.json` + `benchmark-quality.json` | 2.0 | [2.0 benchmarks](#20-benchmarks-text-v1-voice-v2-banking-and-entity) |
| `voice-v2-banking` / `voice-v2-entity` (6 languages) | `benchmark-submission.json` | 2.0 (Banking, Intake) | [Banking and τ-Entity](#banking-and-τ-entity-voice) |
| `voice-v1` (English voice, 3 domains) | `submission.json` | English voice | [voice-v1](#voice-v1-english-voice) |
| 1.x text or voice (v1.0.1) | `submission.json` | 1.x | [1.x submissions](#1x-submissions) |

1.x and 2.0 results are not comparable (see
[Comparing with v1.0.1](../CHANGELOG.md#upgrading-from-1x)), so they are shown on
separate leaderboard tabs. 1.x submissions are still accepted.

Every path ends the same way: validate locally, upload the trajectories to
external storage, and open a pull request. Terms such as *cell*, *frame* and
*judge* are defined in the [glossary](glossary.md).

## Rules for every submission

- **Same configuration throughout.** Use one agent model and one user simulator,
  with identical arguments, for every domain and cell.
- **Complete runs.** Do not filter tasks with `--num-tasks` or `--task-ids`. The
  2.0 commands refuse incomplete runs; for 1.x, each domain should appear once
  with all of its tasks.
- **Trials.** The 2.0 benchmarks and voice-v1 are scored at one trial (pass@1).
  For 1.x text, at least 4 trials per domain are strongly preferred.
- **Voice speech complexity.** Voice submissions use `--speech-complexity regular`
  (the default).
- **Use your own caller voices** for voice runs. See
  [Voice personas](voice-personas.md).

### Standard and custom submissions

A **standard** submission uses the default benchmark-side setup for its track:
the standard tasks, policies, tools, user simulator and evaluator, with no
benchmark-side changes to prompts, tools, orchestration, task selection or
grading, no access to hidden task data, and a model that was not trained on
τ-bench tasks, rewards or evaluation data. The system under test can be built
however you like behind the agent interface:

- **Text.** A general-purpose LLM through the default τ-bench agent scaffold.
  Adding a planner, router, extra agent, custom tool or modified control flow on
  the benchmark side makes the submission custom.
- **Voice.** One voice agent behind the standard τ-voice interface. Proprietary
  ASR and TTS, multiple models, internal prompts and tools, and routing are fine
  as long as they live inside the submitted system. A transport adapter that
  only connects the system to the standard interface is allowed.

A **custom** submission changes the benchmark-side setup, for example:

- multi-model routers, ensembles or additional agents in the benchmark-side code;
- tools beyond the standard tool set;
- modified orchestration, control flow, prompts or system instructions;
- a non-default user simulator, task selection, speech configuration or
  evaluation protocol;
- a model trained or fine-tuned on τ-bench domains, tasks, rewards or
  evaluation data.

Custom submissions must set `submission_type` to `"custom"`, explain the changes
in `methodology.notes`, link the implementation in `references`, and set
`methodology.verification.modified_prompts` to `true` if any benchmark prompt
changed.

---

## 2.0 benchmarks (text-v1, voice-v2, banking and entity)

A 2.0 submission is built from one saved matrix root. `tau2 submit prepare`
detects the benchmark from the root's `benchmark-frame.json`, so `--benchmark`
is optional; pass it only to assert which benchmark you expect. See
[Running the benchmark](running-the-benchmark.md) for run details.

### Voice-v2

```bash
# 1. Run the released voice benchmark. Repeat the same command (it resumes) to
#    fill missing calls; it also retries infrastructure errors.
tau2 run --audio-native --audio-native-model <model> --save-to voice-run

# 2. Judge every cell. Resumable: it judges only missing, stale and errored verdicts.
tau2 judges suite data/simulations/voice-run

# 3. Optional: check judge coverage without model calls.
tau2 judges summarize data/simulations/voice-run

# 4. Build the package. Refuses, with per-cell counts and fill commands, if incomplete.
tau2 submit prepare data/simulations/voice-run --output ./submissions \
  --metadata-file ./submitter.json

# 5. Recompute rewards, judge diagnostics and agent identity from the saved matrix.
tau2 submit validate ./submissions/<name> --results data/simulations/voice-run
```

`submitter.json` names the submission (see [Package metadata](#package-metadata)).
`prepare` writes the package to `./submissions/<name>/`, where `<name>` is
`{model_name}_{model_organization}_{submission_date}` in lowercase letters,
numbers and hyphens. voice-v2 and text-v1 names have no suffix. Banking and
entity packages add `_banking` or `_entity`, so that one agent's three packages
can share their metadata (see [Banking and τ-Entity](#banking-and-τ-entity-voice)).

`prepare` refuses unless every cell's rewards are complete and every applicable
judge measure in every cell has a usable saved verdict. It reads saved results
and verdicts only; it never calls a model. An incomplete run exits with code 1
and a message like this:

```
Error: Submission is incomplete for voice-v2 (data/simulations/voice-run).
Rewards: 60/900 calls lack a scored reward (60 missing, 0 unscored).
Rewards: 6 infrastructure-errored calls are excluded from the score, not counted as gaps.
  pt-retail: 10 missing, 2 errored (excluded)
  ko-telecom: 50 missing
Judges: 1/18 cells have applicable measures without a usable saved verdict.
  zh-airline: naturalness 48/50 judged (2 not judged)
To fill the gaps:
  - Rerun the original `tau2 run ... --save-to <root>` command with --auto-resume: ...
  - Then run `tau2 judges suite data/simulations/voice-run`: it judges only missing, stale and errored verdicts.
```

Calls that ended in an infrastructure error (`termination_reason:
infrastructure_error`) do not block a package. They are harness faults, not
model failures, so they are excluded from the score's denominator: a cell is
scored over its scored calls only, and a task whose calls all errored drops out
of its cell's mean. The package reports them as `error_trials` per cell, per
language, per domain and overall, and `prepare` prints the total. A cell is
complete once every call is scored or errored, provided at least one is scored;
a cell whose calls all errored still blocks. Missing and unscored calls still
block. Rerunning with `--auto-resume` retries infrastructure errors if you want
them scored.

Judge verdicts blocked only because recorded Live speech has no transcript
are recording gaps, not judge failures, so they do not block either. A verdict
whose only unit errors are missing-Live-input (`kind: "input"`) errors counts
as judged; its blocked units stay out of the pass fraction and are reported as
`input_error_units`. A call a measure cannot judge at all for that reason (for
call-level measures, any missing transcript) is excluded and reported as
`input_excluded_calls`. Any other judge error (a model or API failure, an
unparseable reply) still blocks. `tau2 judges suite` already asks again, in
the same run, for units whose reply was incomplete or invalid (`--unit-retries`,
default 2, keeping every successful unit); rerun it to retry what is left. A
measure whose applicable calls are all excluded still blocks.

The speech-fidelity judge runs at temperature 0, so a clip whose reply reaches
the judge's output limit (usually a long, looping agent turn) does so on every
retry. Such clips are reported as `output_limit_units` and do not block: the
utterance counts as a Generation-quality issue when naturalness flagged it and
is otherwise left out. At most 0.1% of a package's speech-fidelity clips may
be left out this way; above that, `tau2 submit prepare` fails and lists the
calls, and a maintainer reviews them.

Only the default production judge catalog is accepted. Verdicts made with
`--registry` bundles have a different catalog revision and will not validate.

### Text-v1

```bash
# 1. Run the released text benchmark (repeat the same command to resume).
tau2 run --benchmark text --agent-llm <model> --agent-llm-args '<json>' --save-to text-run

# 2. Build the package (rewards only; no judges needed).
tau2 submit prepare data/simulations/text-run --output ./submissions \
  --metadata-file ./submitter.json

# 3. Recompute rewards from the saved matrix.
tau2 submit validate ./submissions/<name> --results data/simulations/text-run
```

The leaderboard has no 2.0 text tab yet. Text-v1 packages validate the same
way, but `manifest.json` has no entry for them; open an issue before submitting
one.

### Banking and τ-Entity (voice)

`voice-v2-banking` (`--benchmark banking`, 582 calls) and `voice-v2-entity`
(`--benchmark entity`, 1200 calls) cover all six languages. Each is its own
matrix root and its own package, scored on rewards only.

```bash
# 1. Run the released benchmark (repeat the same command to resume).
tau2 run --audio-native --benchmark banking --audio-native-model <model> --save-to banking-run
tau2 run --audio-native --benchmark entity --audio-native-model <model> --save-to entity-run

# 2. Build each package (rewards only; no judges needed).
tau2 submit prepare data/simulations/banking-run --output ./submissions \
  --metadata-file ./submitter.json

# 3. Recompute rewards from the saved matrix.
tau2 submit validate ./submissions/<name>_banking --results data/simulations/banking-run
```

`prepare` names these packages `<name>_banking` and `<name>_entity`, where
`<name>` is the voice-v2 package name. Use the same `submitter.json` for all
three packages, so they share the model name, organization and submission date.
The suffix keeps their directories apart.

Banking always runs with the `alltools` retrieval config, and entity with the
agent-directed strategy. Other retrieval configs and the scaffolded strategy
are custom runs (`--benchmark none`) and have no 2.0 package.

Submit each package as for voice-v2 (see [Submit a 2.0 package](#submit-a-20-package)),
but list it in the `voice_v2_domain_submissions` array of `manifest.json`. It
fills the Banking or Intake row of your voice-v2 row when the model name,
organization, agent provider, agent model and submission type all match; it
never changes Overall. A banking or entity package without a voice-v2 package
is shown only when its domain is selected.

### What the 2.0 package contains

| File | Benchmarks | Contents |
|---|---|---|
| `benchmark-submission.json` | text-v1, voice-v2 | The frozen frame, every task/trial observation, the per-cell, per-language and per-domain reward summary, and a SHA-256 of each cell's `results.json`. |
| `benchmark-diagnostics.json` | voice-v2 only | The judge catalog and transport revisions, each judge contract used, and per cell: the same per-measure summary `tau2 judges summarize` prints, plus a fingerprint for every judged call × measure (`verdict_sha256` is the SHA-256 of the stored verdict). |
| `benchmark-quality.json` | voice-v2 only | Call-level [Interaction](glossary.md#interaction) and [Generation quality](glossary.md#generation-quality) (`experience` in the file) for every scored call: the five Interaction flags, both outcomes, and per-cell pass/fail/unscored counts. `prepare` computes it from the saved calls and verdicts with no model calls; `validate` recomputes it and rejects any difference. Schema: [`schema_benchmark_quality.json`](../web/leaderboard/public/submissions/schema_benchmark_quality.json). |
| `benchmark-metadata.json` | text-v1, voice-v2 | Your `submitter.json` fields, plus the agent provider and model recorded in the run conditions. Maintainers add `trajectories` (the S3 prefix) after upload. Schema: [`schema_benchmark_metadata.json`](../web/leaderboard/public/submissions/schema_benchmark_metadata.json). |

The leaderboard reads these files directly. A package must be complete:
every cell scored, and, for voice-v2, diagnostics and call quality for every
cell. Call quality never blocks a package: a call whose verdicts or ticks
cannot decide a measure is counted as unscored, not failed, and left out of
that measure's rate.

The package does not copy trajectories or audio. Maintainers validate it against
your saved matrix root, which you upload separately (next step). `validate`
rejects changed membership, incompatible conditions, duplicate trials, missing
evidence, and summaries that disagree with the saved results or verdicts.

### Package metadata

```json
{
  "model_name": "my-voice-model",
  "model_organization": "Example Labs",
  "submitting_organization": "Example Labs",
  "submission_date": "2026-10-20",
  "contact_info": {"email": "you@example.org", "name": "Your Name"},
  "submission_type": "standard",
  "references": [{"title": "Model card", "url": "https://example.org/model"}],
  "notes": "How the agent was configured and run."
}
```

`model_name`, `model_organization`, `submitting_organization`,
`submission_date` and `contact_info.email` are required. `submission_type` is
`"standard"` (default) or `"custom"` (see
[Standard and custom submissions](#standard-and-custom-submissions)); explain a
custom setup in `notes` and link it in `references`. Unknown fields are rejected.

### Submit a 2.0 package

1. **Upload the matrix root** (for example `data/simulations/voice-run/`) to
   external storage you can share a link to: Google Drive, Hugging Face,
   institutional storage. Upload the whole root: `benchmark-frame.json`,
   `benchmark-plan.json`, `execution.json` and every cell directory with its
   `results.json`, `simulations/`, `artifacts/` (audio) and `diagnostics/`.
2. **Add the package to the repository** as
   `web/leaderboard/public/submissions/<name>/` (the files `prepare` wrote), and add `<name>` to the `voice_v2_submissions` array in
   `web/leaderboard/public/submissions/manifest.json`. Commit only the package
   files, never the trajectories.
3. **Open a pull request** (see [Pull request](#pull-request)) with the link to
   the uploaded matrix root. Maintainers run `tau2 submit validate` against it,
   then copy the matrix to
   `s3://sierra-tau-bench-public/submissions/<name>/trajectories/<language>/<domain>/`.

voice-v2 packages are the rows of the τ³-Voice **τ-i18n (Multilingual)**
leaderboard (`/leaderboard?benchmark=voice`). Each row shows Task completion
(pass@1, overall or for the selected domain) and, from the package's
`benchmark-quality.json`, Interaction and Generation quality: the share of
scored calls that pass, pooled over the scope shown. A package without that
file shows "—" for both and stays out of the 3D explorer. A package's breakdown
shows each score per language × domain, the five Interaction failures, and each
judge measure per language with its coverage. Judge measures are diagnostics
and never change the rank. 1.x and voice-v1 submissions keep their own tabs and
are still accepted.

The frozen 2026-10-02 voice-v2 release calls predate the matrix layout. A
maintainer-only adapter, `tau2 submit prepare --historical-voice-v2`, reads
those saved exports and writes the same package; see
[Voice V2 release packages](voice-v2-publication.md).

---

## Voice-v1 (English voice)

Voice-v1 is the English frame behind the current English voice leaderboard:
50 airline, 114 retail and 114 telecom tasks, one trial.

```bash
# 1. Run the frame (all three domains, or repeat with --domain for one at a time).
tau2 run --audio-native --benchmark voice-v1 \
  --audio-native-provider <provider> --audio-native-model <model> \
  --save-to voice-v1-run

# 2. Prepare a leaderboard submission from the cell directories.
tau2 submit prepare \
  data/simulations/voice-v1-run/en-airline \
  data/simulations/voice-v1-run/en-retail \
  data/simulations/voice-v1-run/en-telecom \
  --output ./voice-v1-submission

# 3. Validate it.
tau2 submit validate ./voice-v1-submission/<name>
```

Point `prepare` at the cell directories, not the matrix root. Given the root, it
builds a 2.0-style package instead of the leaderboard `submission.json`. Single-domain submissions are allowed; each domain must be
complete.

For voice, `prepare`:

1. keeps only `regular` speech-complexity results;
2. converts results to the directory layout (`results.json` + `simulations/`);
3. copies only the audio of each task's canonical simulation;
4. records `voice_config` (provider, model, tick duration, user TTS) in
   `submission.json`;
5. computes `interaction_metrics` (latency, responsiveness, interruptions,
   selectivity; see [Interaction metrics](interaction-metrics.md)); maintainers
   recompute these from your trajectories;
6. sets `modality: "voice"` and asks for the voice user-simulator version.

Then follow the [leaderboard steps](#leaderboard-steps-voice-v1-and-1x), using
the `voice_submissions` array.

If the provider you want to evaluate has no adapter in
`src/tau2/voice/audio_native/`, implement one (see the existing providers), open
a PR with it, and contact us.

---

## 1.x submissions

1.x results are still accepted and appear on the 1.x tab. To produce scores
comparable to the existing 1.x leaderboard, run from the
[`v1.0.1`](https://github.com/sierra-research/tau2-bench/releases/tag/v1.0.1)
release, not from 2.0:

```bash
git checkout v1.0.1
uv sync
```

Run every domain with the same settings:

```bash
tau2 run --domain retail  --agent-llm <model> --user-llm <user-model> --num-trials 4 --save-to my_model_retail
tau2 run --domain airline --agent-llm <model> --user-llm <user-model> --num-trials 4 --save-to my_model_airline
tau2 run --domain telecom --agent-llm <model> --user-llm <user-model> --num-trials 4 --save-to my_model_telecom
tau2 run --domain banking_knowledge --retrieval-config alltools \
  --agent-llm <model> --user-llm <user-model> --num-trials 4 --save-to my_model_banking
```

The user-simulator model is reported on the leaderboard.

**`banking_knowledge`** needs a retrieval configuration, recorded as
`retrieval_config` in its results and shown as a badge:

| Config | Description |
|---|---|
| `alltools` | BM25 + OpenAI dense retrieval + shell access |
| `alltools-qwen` | BM25 + Qwen dense retrieval + shell access |
| `terminal_use` | Shell navigation of the knowledge base (grep, cat, find) |
| `openai_embeddings` | Dense retrieval with OpenAI `text-embedding-3-large` |
| `qwen_embeddings` | Dense retrieval with Qwen3-Embedding |
| `bm25` | Sparse BM25 retrieval |

For another method, use a short descriptive string (for example
`"custom_reranker"`) and describe it in `methodology.notes`.

**Cost (optional).** Report the average cost per trajectory in USD in each
domain's `cost` field, and describe how you computed it in `methodology.notes`.

Prepare and validate:

```bash
tau2 submit prepare \
  data/simulations/my_model_retail \
  data/simulations/my_model_airline \
  data/simulations/my_model_telecom \
  data/simulations/my_model_banking \
  --output ./my_submission

tau2 submit validate ./my_submission/<name>
```

`prepare` verifies the trajectory files, checks the requirements above, computes
pass^k, asks for the model name, organization and contact email, and writes
`submission.json` plus a `trajectories/` directory. `--no-verify` skips
trajectory verification while you iterate. To check trajectory files on their
own, use `tau2 submit verify-trajs <paths...>`.

1.x voice submissions follow the [voice-v1](#voice-v1-english-voice) steps
from the 1.x release.

---

## Leaderboard steps (voice-v1 and 1.x)

### 1. Create the submission directory

Copy `submission.json` (only) to
`web/leaderboard/public/submissions/<name>/`, where `<name>` is
`{model_name}_{model_organization}_{submission_date}` in lowercase letters,
numbers, hyphens and underscores, for example `gpt-4.1_openai_2025-01-15`.

```
web/leaderboard/public/submissions/my-model_myorg_2025-01-15/
└── submission.json
```

### 2. Update the manifest

Add `<name>` to the matching array in
`web/leaderboard/public/submissions/manifest.json`:

| Array | Use for |
|---|---|
| `submissions` | 1.x text submissions |
| `voice_submissions` | voice submissions (voice-v1, 1.x voice) |
| `legacy_submissions` | original τ-bench v1 task set; maintainers only |

```json
{
  "submissions": ["existing-submission_org_2024-12-01", "my-model_myorg_2025-01-15"],
  "voice_submissions": ["my-voice-model_myorg_2026-03-01"],
  "legacy_submissions": ["older-model_org_2024-06-20"]
}
```

### 3. Upload the trajectories

Trajectories are not committed to the repository; they are hosted on S3. Upload
the `trajectories/` directory that `prepare` wrote to external storage (Google
Drive, Hugging Face, institutional storage) and keep its structure:

```
trajectories/                         # text: one file per domain
├── my-model_airline_default_gpt-4o_4trials.json
└── ...

trajectories/                         # voice: one directory per domain
└── <experiment_name>/
    ├── results.json
    ├── simulations/
    └── artifacts/                    # canonical audio only
```

A maintainer copies them to S3 after review.

---

## Pull request

1. Fork [sierra-research/tau2-bench](https://github.com/sierra-research/tau2-bench).
2. Add your submission directory and, for voice-v1 and 1.x, the
   `manifest.json` change.
3. Open a pull request that includes:
   - a short description of the model and results;
   - the link to your uploaded trajectories (or, for 2.0, the matrix root);
   - any framework changes or omitted tasks;
   - a link to the model or paper, if available.

After merge, submission metadata is synced to S3 by a GitHub Actions workflow,
and a maintainer uploads the trajectories from your link. The site at
[taubench.com](https://taubench.com) reads everything from S3.

---

## `submission.json` reference (voice-v1 and 1.x)

This section applies to the leaderboard `submission.json` written for voice-v1
and 1.x submissions. Your `submission.json` must follow the schema defined in [`web/leaderboard/public/submissions/schema.json`](../web/leaderboard/public/submissions/schema.json).

### Required Fields

| Field | Type | Description |
|-------|------|-------------|
| `model_name` | string | Name of the model being evaluated |
| `model_organization` | string | Organization that developed the model |
| `submitting_organization` | string | Organization that ran the evaluation |
| `submission_date` | string | Date of submission (YYYY-MM-DD) |
| `contact_info` | object | Contact information (`email`, `name`, `github`) |
| `results` | object | Performance results per domain |

### Optional Fields

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `submission_type` | string | `"standard"` | `"standard"` or `"custom"` |
| `modality` | string | `"text"` | `"text"` or `"voice"` |
| `is_new` | boolean | `false` | Highlight as new on the leaderboard |
| `trajectories_available` | boolean | `false` | Whether trajectory files are available on S3 |
| `trajectory_files` | object | — | Mapping of domain name to trajectory filename (on S3) |
| `references` | array | — | Links to papers, documentation, repos |
| `methodology` | object | — | Evaluation methodology details |
| `voice_config` | object | — | Voice-specific configuration (required for voice) |
| `interaction_metrics` | object | — | Voice interaction metrics computed from trajectories; see [Interaction Metrics](#interaction-metrics) |
| `model_release` | object | — | Model release metadata (release date + announcement link); see [Model Release](#model-release) |

### Domain Results

Each domain in `results` accepts:
- `pass_1` through `pass_4`: Success rate percentage (0-100) or `null`
- `cost`: Average cost in USD per trajectory or `null`
- `retrieval_config`: Required for `banking_knowledge` only

### References

The optional `references` array links to papers, blog posts, documentation, or other resources. Supported `type` values: `paper`, `blog_post`, `documentation`, `model_card`, `github`, `huggingface`, `other`.

### Model Release

The optional `model_release` object captures metadata about the **model itself** (independent of the evaluation), so the leaderboard can track model progress over time:

| Field | Type | Description |
|-------|------|-------------|
| `release_date` | string (YYYY-MM-DD) | Date the model was first made publicly available |
| `announcement_url` | string | URL to the release announcement (blog post, paper, model card, release notes, etc.) |
| `announcement_title` | string | Title of the announcement (used as link text in the UI) |

`release_date` is distinct from the top-level `submission_date` (which is when the evaluation was submitted) and from `methodology.evaluation_date` (which is when the evaluation was run).

If `announcement_url` is provided, `release_date` is required.

Example:

```json
"model_release": {
  "release_date": "2025-08-05",
  "announcement_url": "https://www.anthropic.com/news/claude-opus-4-1",
  "announcement_title": "Claude Opus 4.1"
}
```

### Voice Config Fields

Required when `modality` is `"voice"`:

| Field | Required | Description |
|-------|----------|-------------|
| `provider` | Yes | Audio-native provider (e.g. `"openai"`, `"gemini"`, `"xai"`) |
| `model` | Yes | Model identifier (e.g. `"gpt-realtime-1.5"`) |
| `tick_duration_seconds` | No | Duration of each simulation tick in seconds |
| `max_steps_seconds` | No | Call limit recorded in the run, in simulated seconds (2400 for a 2.0 voice-v1 run; the example below is from an older run) |
| `user_tts_provider` | No | User simulator TTS provider/model (e.g. `"elevenlabs/eleven_v3"`) |

### Interaction Metrics

Voice submissions carry an `interaction_metrics` block with the τ-voice
interaction-quality panel (response/yield latency, response/yield rate, agent
interruption rate, and selectivity for backchannels, vocal tics, and
non-directed speech), computed offline from the tick-level trajectories. It is
generated automatically by `tau2 submit prepare` for voice submissions and
**recomputed by maintainers from the submitted trajectories during review** —
submitter-provided values are always replaced.

The block contains a `version` stamp, the detection-window `config`,
per-domain panels under `domains`, and the cross-domain average under
`overall`; every rate is accompanied by its event counts. See
[Interaction Metrics documentation](interaction-metrics.md) for full metric
definitions, and compute it yourself with:

```bash
tau2 submit interaction-metrics <experiment-dirs> --output interaction_metrics.json
```

## Verification System

Submissions are classified as **Verified** or **Unverified** on the leaderboard:

**Verified submissions** require:
- Trajectory data available for review (`trajectories_available: true`)
- No modifications to standard prompts (`modified_prompts: false`)
- Complete evaluation with no omitted tasks (`omitted_questions: false`)

**Unverified submissions** are marked with a caution icon and may have:
- Missing trajectory data
- Modified prompts or evaluation setup
- Omitted questions or domains

### Verification Fields

Include a `verification` section in the `methodology` object:

```json
"methodology": {
  "verification": {
    "modified_prompts": false,
    "omitted_questions": false,
    "details": "Full evaluation with standard configuration"
  }
}
```

- `modified_prompts` (boolean or null): `true` if prompts were modified, `false` if standard, `null` if unknown
- `omitted_questions` (boolean or null): `true` if tasks were omitted, `false` if all tasks evaluated, `null` if unknown
- `details` (string, optional): Additional context about the evaluation methodology

---

## Examples

### Standard Text Submission

```json
{
  "model_name": "My-Model-v1.0",
  "model_organization": "My Company",
  "submitting_organization": "My Company",
  "submission_date": "2025-01-15",
  "model_release": {
    "release_date": "2025-01-10",
    "announcement_url": "https://mycompany.example.com/blog/my-model-v1",
    "announcement_title": "Introducing My-Model-v1.0"
  },
  "contact_info": {
    "email": "contact@mycompany.com",
    "name": "Research Team"
  },
  "is_new": true,
  "trajectories_available": true,
  "trajectory_files": {
    "retail": "my-model_retail_default_gpt-4o_4trials.json",
    "airline": "my-model_airline_default_gpt-4o_4trials.json",
    "telecom": "my-model_telecom_default_gpt-4o_4trials.json",
    "banking_knowledge": "my-model_banking_knowledge_gpt-4o_4trials.json"
  },
  "results": {
    "retail": { "pass_1": 75.2, "pass_2": 68.1, "pass_3": 62.3, "pass_4": 57.8, "cost": 0.15 },
    "airline": { "pass_1": 65.4, "pass_2": 60.1, "pass_3": 56.2, "pass_4": 53.0, "cost": 0.12 },
    "telecom": { "pass_1": 58.9, "pass_2": 52.1, "pass_3": 47.6, "pass_4": 43.2, "cost": 0.18 },
    "banking_knowledge": { "pass_1": 22.5, "pass_2": 17.3, "pass_3": 13.1, "pass_4": 10.2, "cost": 1.05, "retrieval_config": "alltools" }
  },
  "methodology": {
    "evaluation_date": "2025-01-10",
    "tau2_bench_version": "v1.0",
    "user_simulator": "gpt-4.1-2025-04-14",
    "notes": "Evaluated using default settings with 4 trials per task.",
    "verification": {
      "modified_prompts": false,
      "omitted_questions": false,
      "details": "Full evaluation with standard τ-bench configuration."
    }
  }
}
```

### Custom Submission (Modified Scaffold)

```json
{
  "model_name": "Custom-Multi-Agent-v1",
  "model_organization": "Research Lab",
  "submitting_organization": "Research Lab",
  "submission_date": "2025-01-15",
  "submission_type": "custom",
  "contact_info": { "email": "research@example.com" },
  "is_new": true,
  "trajectories_available": true,
  "references": [
    { "title": "Custom Agent Implementation", "url": "https://github.com/example/custom-tau-agent", "type": "github" }
  ],
  "results": {
    "retail": { "pass_1": 82.5, "pass_2": 78.1, "pass_3": 74.2, "pass_4": 71.0 },
    "airline": { "pass_1": 68.3, "pass_2": 63.5, "pass_3": 59.8, "pass_4": 56.2 },
    "telecom": { "pass_1": 75.1, "pass_2": 70.4, "pass_3": 66.8, "pass_4": 63.5 }
  },
  "methodology": {
    "evaluation_date": "2025-01-10",
    "tau2_bench_version": "0.2.0",
    "user_simulator": "gpt-4o",
    "notes": "Multi-model router with GPT-4 as planner and Claude-3.5-Sonnet as executor. Custom reflection step after each tool call.",
    "verification": {
      "modified_prompts": true,
      "omitted_questions": false,
      "details": "Custom system prompts for planning, execution, and reflection phases."
    }
  }
}
```

See `web/leaderboard/public/submissions/A_EXAMPLE_new-model_example-org_2025-01-15/` for a complete example.

### Voice Submission

Voice submissions set `modality` to `"voice"` and include a `voice_config` object. Set `methodology.user_simulator` to the voice user simulator version (e.g., `"v1.0"` — see git tag `voice-user-sim-v1.0`).

```json
{
  "model_name": "gpt-realtime-1.5",
  "model_organization": "OpenAI",
  "submitting_organization": "Sierra",
  "submission_date": "2026-03-11",
  "modality": "voice",
  "contact_info": { "email": "research@sierra.ai", "name": "Research Team" },
  "is_new": true,
  "trajectories_available": false,
  "results": {
    "retail": { "pass_1": 43.9 },
    "airline": { "pass_1": 40.0 },
    "telecom": { "pass_1": 21.1 }
  },
  "voice_config": {
    "provider": "openai",
    "model": "gpt-realtime-1.5",
    "tick_duration_seconds": 0.2,
    "max_steps_seconds": 600,
    "user_tts_provider": "elevenlabs/eleven_v3"
  },
  "interaction_metrics": {
    "version": "1.0",
    "config": { "tick_duration_sec": 0.2, "no_yield_window_sec": 2.0, "...": 0.0 },
    "domains": {
      "retail": {
        "response_latency_mean": 1.44,
        "yield_latency_mean": 0.62,
        "response_rate": 0.998,
        "yield_rate": 1.0,
        "agent_interruption_rate": 0.2,
        "selectivity_backchannel": 0.04,
        "selectivity_vocal_tic": 0.06,
        "selectivity_non_directed": 0.15,
        "counts": { "n_simulations": 114, "response_total": 891, "yield_total": 566, "backchannel_total": 77, "vocal_tic_total": 83, "non_directed_total": 134, "agent_interrupts_count": 179 }
      }
    },
    "overall": { "...": "per-metric mean across domains, counts summed" }
  },
  "methodology": {
    "evaluation_date": "2026-03-01",
    "tau2_bench_version": "v2.0",
    "user_simulator": "v1.0",
    "notes": "Full-duplex audio-native evaluation using regular speech complexity.",
    "verification": {
      "modified_prompts": false,
      "omitted_questions": false
    }
  }
}
```

See `web/leaderboard/public/submissions/A_EXAMPLE_voice-model_example-org_2026-03-11/` for a complete example.

---

## For Maintainers: Review Checklist

### 2.0 packages (text-v1, voice-v2)

- [ ] PR links the complete uploaded matrix root (`benchmark-frame.json` and every cell)
- [ ] Package directory name equals `{model_name}_{model_organization}_{submission_date}`, plus `_banking` / `_entity` for those frames; `manifest.json` lists it in `voice_v2_submissions` (banking and entity: `voice_v2_domain_submissions`)
- [ ] `benchmark-metadata.json` has a contact email; `submission_type` is right (if custom: `notes` and `references` explain the change)
- [ ] `review_submission.py <package> <downloaded-root>` passes (it runs `tau2 submit validate`); with `--upload` it copies the matrix to `trajectories/<language>/<domain>/` and sets `trajectories`
- [ ] voice-v2: `benchmark-diagnostics.json` present and made with the production judge catalog
- [ ] voice-v2: `benchmark-quality.json` present (validation recomputes it from the uploaded calls and verdicts)
- [ ] Spot-check: re-judge a sample of uploaded calls and compare unit outcomes with the matching fingerprints
- [ ] No duplicate submissions

### Text Submissions (1.x)

- [ ] `submission.json` follows the [schema](../web/leaderboard/public/submissions/schema.json)
- [ ] Directory name follows convention (`{model_name}_{model_organization}_{date}`)
- [ ] `manifest.json` updated (`submissions` array)
- [ ] Contact info is provided
- [ ] `submission_type` is set correctly (`"standard"` or `"custom"`)
- [ ] **If custom:** detailed `methodology.notes` and `references` with implementation links
- [ ] **If custom:** `methodology.verification.modified_prompts` is set appropriately
- [ ] `trajectory_files` mapping matches actual filenames
- [ ] 4 trials per domain (check trajectory files)
- [ ] **If banking domain:** `retrieval_config` field present in `banking_knowledge` results
- [ ] Results verified against trajectory data
- [ ] Cost information is positive numbers or `null` (if provided)
- [ ] No duplicate submissions
- [ ] PR includes link to externally hosted trajectory files
- [ ] **After merge:** download trajectories and upload to S3: `aws s3 cp <local-trajectories>/ s3://sierra-tau-bench-public/submissions/<submission-dir>/trajectories/ --recursive --profile tau-bench-ci`

### Voice Submissions (voice-v1, 1.x)

- [ ] `submission.json` follows the [schema](../web/leaderboard/public/submissions/schema.json)
- [ ] `modality` is `"voice"`, `trajectories_available` is `false`
- [ ] `voice_config` includes `provider` and `model`
- [ ] `manifest.json` updated (`voice_submissions` array)
- [ ] `methodology.user_simulator` set to voice user sim version (e.g., `"v1.0"`)
- [ ] PR description includes link to externally hosted trajectory data
- [ ] **New provider:** PR includes audio-native adapter implementation and documentation
- [ ] Results use "regular" speech complexity only
- [ ] `interaction_metrics` recomputed from the submitted trajectories (done automatically by `review_submission.py`; submitter-provided values must not be trusted)
- [ ] No duplicate submissions

### Reproduce a sample

The **Reproduce Submission** workflow
(`.github/workflows/reproduce-submission.yml`) reruns up to 30 tasks of a
voice-v1 or 1.x text submission with Sierra's API keys. It compares the rewards
with the submitted ones task by task. An agent or a maintainer dispatches it,
and a human approves each run.

```bash
gh workflow run reproduce-submission.yml -f submission=123 -f benchmark=voice-v1 \
  -f domain=airline -f task_ids="0 3 7 12" -f secrets=GEMINI_API_KEY
```

| Input | Meaning |
|---|---|
| `submission` | PR number (`123`, or `123:<directory>` when the PR adds several submissions), or a directory under `web/leaderboard/public/submissions/` |
| `benchmark` | `voice-v1` or `text` (1.x) |
| `domain` | `airline`, `retail` or `telecom` |
| `task_ids` | Task IDs separated by spaces or commas, at most 30 |
| `agent` | voice-v1: `--audio-native-provider` (default: the submission's `voice_config.provider`). text: `--agent` (default: `llm_agent`) |
| `model` | voice-v1: `--audio-native-model` (default: `voice_config.model`). text: `--agent-llm` (required) |
| `agent_llm_args` | text only: JSON object for `--agent-llm-args` |
| `secrets` | Names of extra provider secrets the agent needs (see below). Never values |
| `secret_map` | Generic secret slots to pass under the names the agent reads, as `TARGET_NAME=SUBMISSION_SECRET_N` separated by spaces or commas (`N` is 1 to 4). Names only, never values. See [Secrets for a new provider](#secrets-for-a-new-provider) |
| `provider_host` | Hostname the agent may connect to, such as `api.resia.ai`. No scheme, port, wildcard or IP address. Default: the known host of the provider or model (for example `api.resia.ai` for `resia_fullplex`); required when there is none |

#### Secrets for a new provider

Most new voice submissions bring an adapter that reads its own environment
variables. Instead of adding each name to the workflow, use the four generic
slots `SUBMISSION_SECRET_1` to `SUBMISSION_SECRET_4` in the
`reproduce-submission` environment. Overwrite them for each new submission,
then map each one to the name the adapter reads. For example, the Atoms
adapter reads `ATOMS_TAU_WS_URL` and `ATOMS_TAU_API_KEY`:

```bash
gh secret set SUBMISSION_SECRET_1 --env reproduce-submission -R sierra-research/tau2-bench
gh secret set SUBMISSION_SECRET_2 --env reproduce-submission -R sierra-research/tau2-bench
gh workflow run reproduce-submission.yml -R sierra-research/tau2-bench \
  -f submission=809 -f benchmark=voice-v1 -f domain=airline -f task_ids="0 3 7 12" \
  -f agent=atoms -f provider_host=<host> \
  -f secret_map="ATOMS_TAU_WS_URL=SUBMISSION_SECRET_1 ATOMS_TAU_API_KEY=SUBMISSION_SECRET_2"
```

`gh secret set` prompts for the value, so it does not go into your shell
history. The agent gets a mapped slot only under its target name, only in the
`Run tasks` step, and only when the run maps it; unmapped slots are empty. The
`resolve` job rejects a map whose target is not a valid name
(`^[A-Z][A-Z0-9_]*$`), appears twice, is also requested in `secrets`, or is a
reserved name: `OPENAI_API_KEY`, `ELEVENLABS_API_KEY`, and names that change how
the runner, Python, uv, LiteLLM, TLS or proxies behave (for example `PATH`,
`HOME`, `PYTHON*`, `LD_*`, `UV_*`, `VIRTUAL_ENV`, `LITELLM_*`, `GITHUB_*`,
`RUNNER_*`, `ACTIONS_*`, `SSL_*`, `REQUESTS_CA_BUNDLE`, `*_PROXY`; the full list
is `RESERVED_TARGETS` in `.github/scripts/reproduce_submission.py`). Each slot
can be used once per run. The `resolve` summary shows the map next to the
provider host: check both before approving, and check that each slot holds the
value for this submission. The output scan covers mapped values and skips
targets ending in `_URL` or `_MODEL`, as for named secrets.

The code that runs is the PR head, or the dispatch ref for a merged voice
submission. 1.x text runs use the `v1.0.1` tag unless the PR changes files
outside the submissions directory. Text runs use the user simulator from
`methodology.user_simulator`. Voice-v1 runs use the released voice-v1 settings.
voice-v1 does not accept task samples, so the workflow runs `--benchmark none
--language en`. That run replaces 50 retail and 50 telecom tasks with the
English pack's reviewed versions, so the workflow refuses those IDs (listed in
`data/tau2/multilingual/en/<domain>_tasks_en.json`).

The `resolve` job checks the inputs and pins the commit. Its job summary shows
the PR head SHA, the provider host, the secret slot map, the commit that will
run, the command and the secrets it will get. `install` then builds the environment with access to
GitHub, PyPI and the Ubuntu mirrors and no secrets. It does not wait for
approval, because it holds no secrets and only users with write access can
dispatch the workflow. `reproduce` waits for one approval per run, then runs the tasks with the secrets
and network access only to `api.openai.com`, `api.elevenlabs.io` (voice) and the
provider host.
harden-runner enforces both allowlists and sets one policy per job, which is
why installing and running are separate jobs. The `report` job writes the
reward for each task and, when the submission's trajectories are on the public
S3 bucket, a table of submitted and reproduced rewards with the pass rate on the
sample. A 20-task sample gives roughly ±15 points of noise. Results and
trajectories are kept as the `reproduce-results` artifact for 7 days.

**Approving a run.** The run executes submitter code with our API keys. Before
you approve, read the PR diff at the SHA shown in the `resolve` summary.
Approval is the only thing that stops a malicious adapter from using the keys.
The workflow scans the output for secret values and deletes it if it finds one.
This scan catches accidental leaks, not deliberate exfiltration.

**What the egress block does not stop.** The block stops submitter code from
sending a key to an arbitrary host. It does not stop code from sending any key
to the allowed provider host, or OpenAI or ElevenLabs keys to the provider, so
a provider that wants our keys can still get them. Approvers must still read
the diff and check that the provider host belongs to the submitter's service,
and every key the workflow uses should have a low spending cap.

The environment and its secrets are listed under
[Workflow environments](#workflow-environments).

### Upload trajectories with the workflow

The [Upload submission trajectories to S3](../.github/workflows/upload-trajectories.yml)
workflow copies an approved submission's trajectories from the submitter's
storage to `s3://sierra-tau-bench-public/submissions/<name>/trajectories/`. It
is the only place that uses the AWS keys. Start it from the Actions tab (or
`gh workflow run upload-trajectories.yml -f ...`).

The run has three jobs. Each one blocks network access with
[harden-runner](https://github.com/step-security/harden-runner) except for the
hosts it needs:

| Job | What it does | Allowed hosts (besides GitHub's own Actions hosts) |
|---|---|---|
| `resolve` | Validates the inputs and works out the source host | `github.com` |
| `download-and-check` | Downloads into a quarantine folder and runs every check below. Has no AWS keys and no environment. Hands the checked files to the next job as one tar file plus a `sha256sum` manifest (artifact kept 1 day) | `github.com`, `release-assets.githubusercontent.com` (gitleaks release), plus the source: `storage.googleapis.com` for `gs://`; `huggingface.co` and `us.aws.cdn.hf.co` for `hf://`; the URL's own host for `https://` |
| `upload` | Waits for a required reviewer on the `trajectory-upload` environment. Checks the tar and manifest hashes from the previous job's outputs, unpacks, and checks every file against the manifest; only then gets the AWS keys, checks that the destination is empty, uploads (skipped on a dry run) and checks the uploaded keys and sizes | `github.com`, `sierra-tau-bench-public.s3.us-west-2.amazonaws.com`, `s3.us-west-2.amazonaws.com`, `sts.us-west-2.amazonaws.com`, `sts.amazonaws.com` |

Approve the `upload` job only after reading the `download-and-check` summary.
A dry run also needs the approval, because the empty-destination check uses the
AWS keys. An `https://` source must not redirect to another host, and a
Hugging Face dataset whose files are served from a CDN host other than
`us.aws.cdn.hf.co` fails at download with a blocked connection; add the host
to `SOURCE_ENDPOINTS` in
[`upload_trajectories.py`](../.github/scripts/upload_trajectories.py) if that
happens.

[Sync Submissions to S3](../.github/workflows/sync-submissions-s3.yml) uses the
same environment, so the metadata sync after each push to `main` also waits
for a reviewer to approve it. It blocks network access with the same S3 and
STS allowlist as the `upload` job. The environment allows only `main`, so start
the upload workflow from `main`. See
[Workflow environments](#workflow-environments).

| Input | Value |
|---|---|
| `submission_name` | Submission folder name, e.g. `fullplex-1_resia_2026-11-18` |
| `source` | `gs://<bucket>/<prefix>` (public), `hf://datasets/<org>/<name>[/path]` (public), or an `https://` URL to a `.tar.gz`, `.tgz` or `.zip`. Inputs show in the public run log, so do not pass a URL that has a token in it |
| `source_subdir` | Folder in the source that becomes `trajectories/` (default `trajectories`; `.` for the source root, e.g. a 2.0 matrix root) |
| `checksums_file` | Optional `sha256sum` file in the source, e.g. `SHA256SUMS`; paths in it are relative to its own folder |
| `layout` | `auto` (default): `matrix` when `benchmark-frame.json` is present, else `as-is`. `matrix` maps `<language>-<domain>/` cells to `<language>/<domain>/` |
| `dry_run` | Default `true`: run every check and print the plan without writing to S3 |

The run fails, naming the file and the reason, when any of these is true:

- a file does not match `checksums_file`, or a file is missing from it or not listed in it;
- the source has a symlink, hard link, device file or a path outside the folder;
- a file type is not `.json`, `.jsonl`, `.wav`, `.mp3`, `.flac`, `.ogg`, `.opus`,
  `*_labels.txt` (tau2's audio label tracks), a top-level `README.md` or the checksums file
  (remove `task.log` files from `--verbose-logs` runs before uploading);
- a top-level entry is empty or is not a domain folder or per-domain JSON file;
- gitleaks or the key-shape scan (`sk-`, `AKIA`, `ASIA`, `xi-api-key`, `Bearer`,
  private keys) finds a possible secret (values are redacted);
- the destination prefix already has objects (the workflow never overwrites).

Run it with `dry_run: true` first, then again with `dry_run: false`. Examples:

```bash
gh workflow run upload-trajectories.yml \
  -f submission_name=fullplex-1_resia_2026-11-18 \
  -f source=gs://resia-tau2-voice-trajectories/fullplex-1_resia_2026-11-18 \
  -f checksums_file=SHA256SUMS -f dry_run=true

gh workflow run upload-trajectories.yml \
  -f submission_name=<name> \
  -f source=hf://datasets/smallestai/tau-voice-hydra-1.1-2026-11-23 -f dry_run=true
```

The job summaries list the source host, the allowlist, the destination, the
file count, the total size and the checks that passed. The workflow uploads trajectories only: for a 2.0 package,
still set `trajectories` in `benchmark-metadata.json` and upload the package
files as `review_submission.py --upload` does.

### Workflow environments

Both maintainer workflows get their secrets from a GitHub environment
(Settings → Environments). Both environments exist, each with the required
reviewers `soham-sierra` and `zyteka` and deployment branches limited to
`main`. Every job that uses one waits for a reviewer to approve it.

**`reproduce-submission`** ([Reproduce a sample](#reproduce-a-sample)):

- `OPENAI_API_KEY` (user simulator and judges) and `ELEVENLABS_API_KEY` (voice
  user simulator), as repository or environment secrets.
- Provider secrets: add only the ones you need, as secrets of this
  environment so that no other workflow can read them, under these names:
  `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `XAI_API_KEY`, `DASHSCOPE_API_KEY`,
  `PHONIC_API_KEY`, `AVARTHA_API_KEY`, `APRIEL_REALTIME_API_KEY`,
  `APRIEL_REALTIME_BASE_URL`, `APRIEL_CLOUD_AUTH_TOKEN`, `PINE_API_KEY`,
  `PINE_REALTIME_BASE_URL`, `SMALLEST_API_KEY`, `SMALLEST_WS_URL`,
  `LAUNA_API_KEY`, `LAUNA_WS_URL`, `OPENROUTER_API_KEY`, `RESIA_API_KEY`,
  `RESIA_FULLPLEX_BACKEND_MODEL`, `RESIA_FULLPLEX_URL`. Each one reaches the
  agent as the environment variable of the same name, only when a run names
  it. The output scan skips names ending in `_URL` or `_MODEL`, because runs
  may record those settings. A new provider usually needs no new name: use
  the generic slots below. To allow a permanent new name, add it to `ALLOWED_EXTRA_SECRETS` in
  `.github/scripts/reproduce_submission.py` and to the `Run tasks` step env in
  the workflow. A URL secret must point at the `provider_host` of the run, or
  the egress block refuses the connection.
- `SUBMISSION_SECRET_1` to `SUBMISSION_SECRET_4`: generic slots for a provider
  whose names are not in the list above, as secrets of this environment.
  Overwrite them for each new submission with
  `gh secret set SUBMISSION_SECRET_1 --env reproduce-submission -R sierra-research/tau2-bench`
  and map them with the `secret_map` input (see
  [Secrets for a new provider](#secrets-for-a-new-provider)). A slot reaches
  the agent only under the target name a run maps it to.

**`trajectory-upload`** ([Upload trajectories](#upload-trajectories-with-the-workflow)
and [Sync Submissions to S3](../.github/workflows/sync-submissions-s3.yml)):

- `AWS_TRAJECTORY_UPLOAD_ROLE_ARN`, a repository variable naming the AWS role
  both workflows assume through GitHub OIDC. The role trusts only jobs in this
  environment, so no other workflow or branch can use it. No AWS keys are stored.

## Questions?

If you have questions about submitting results, please:
1. Check the [τ-bench documentation](https://github.com/sierra-research/tau2-bench)
2. Open an issue in the repository
3. Contact us at the email provided in the main README
