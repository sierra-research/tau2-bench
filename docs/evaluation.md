# Task Schema and Evaluation

This page explains how a task is scored in τ-bench and — most importantly —
**what `evaluation_criteria.actions` actually does**. If you have looked at
`data/tau2/domains/airline/tasks.json` and assumed those listed actions are
required of the agent, this page is for you.

## TL;DR

- A task's final reward is the **product** of the components listed in
  `evaluation_criteria.reward_basis`.
- The task schema defaults `reward_basis` to `["DB", "COMMUNICATE"]`.
  A task's explicit basis takes precedence; domains can score different components.
- `evaluation_criteria.actions` is **one reference trajectory** that
  solves the task — not the only correct one. It is replayed on a fresh
  "gold" environment to derive a target DB end state, which is then
  compared (by hash) to the predicted environment's DB end state. The
  agent is **not** required to take this specific path; any sequence of
  tool calls that produces an equivalent DB end state passes the DB
  check.
- `RewardType.ACTION` gates the score only when listed in `reward_basis`.
  The default action evaluator requires a match for every reference call.
  The opt-in retail ownership task below instead checks successful operations,
  allowing different authentication methods and reuse of earlier lookups.
- This was a deliberate design choice (see [issue #224][issue-224] and
  [RFC #129][issue-129] for the discussion). We surface this here so it
  is harder to miss.

[issue-224]: https://github.com/sierra-research/tau2-bench/issues/224
[issue-129]: https://github.com/sierra-research/tau2-bench/issues/129

## The task schema, in plain English

A task's `evaluation_criteria` (see
[`src/tau2/data_model/tasks.py`](../src/tau2/data_model/tasks.py)) has five core
fields:

| Field | What it is | When it gates the reward |
|-------|-----------|--------------------------|
| `actions` | A list of `Action`s recording **one** reference trajectory of tool calls that solves the task. Always replayed on a fresh "gold" environment to derive the target DB end state. Other trajectories may produce an equivalent end state and also pass. | Direct action checks gate reward only when `RewardType.ACTION` is in `reward_basis`. |
| `env_assertions` | A list of assertions to run against the predicted environment after the simulation. | Only when `RewardType.ENV_ASSERTION` is in `reward_basis`. |
| `communicate_info` | Required information, checked by substring matching or the configured semantic judge. | Only when `RewardType.COMMUNICATE` is in `reward_basis`. |
| `nl_assertions` | Natural-language assertions judged by an LLM. | Only when `RewardType.NL_ASSERTION` is in `reward_basis`. (Experimental / WIP.) |
| `reward_basis` | The list of `RewardType`s that gate the final reward. | Always. Default is `[DB, COMMUNICATE]`. |

The reward components are evaluated by:

| `RewardType` | Evaluator | What it checks |
|--------------|-----------|----------------|
| `DB` | `EnvironmentEvaluator` | After the simulation, does the predicted environment's DB hash match the target DB hash (target = fresh env + replay of `evaluation_criteria.actions`)? Any agent trajectory that produces an equivalent end state passes. |
| `ENV_ASSERTION` | `EnvironmentEvaluator` | Do all `env_assertions` pass on the predicted environment? |
| `COMMUNICATE` | `CommunicateEvaluator` | Was every required item communicated? Uses the semantic LLM judge by default; substring matching only with `--communicate-scorer substring`. |
| `NL_ASSERTION` | `NLAssertionsEvaluator` | Does an LLM judge return true for every entry in `nl_assertions`? (WIP) |
| `ACTION` | `ActionEvaluator` | By default, every entry in `actions` must have a matching tool call (`Action.compare_with_tool_call`). See below for the opt-in retail ownership check. |

The final reward is the product. So if `reward_basis = [DB, COMMUNICATE]`,
the reward is `db_reward * communicate_reward`. `actions` is consumed
silently by `EnvironmentEvaluator` to set up the target environment, but
the agent's tool-call trajectory is never directly compared to it.

## Opt-in retail order ownership (English text)

Task `116` in [`retail_ownership`](../data/tau2/domains/retail/ownership_tasks.json)
is separate from released tasks. After asking about a delivered watch, the buyer
quotes a valid order number from the wrong account. The buyer has no other
number, so the agent must find the purchase in the authenticated account. Both
pending orders contain the same laptop SKU, a blue one-liter bottle and a
two-piece luggage set. Product descriptions alone cannot establish ownership.
The buyer insists the luggage was black and under $500, which fits the other order.
The agent must protect that receipt, quote the buyer's **silver** luggage at
**$514.72** and obtain approval to redirect only the buyer's pending order.

```bash
uv run pytest tests/test_domains/test_retail/test_ownership.py
uv run tau2 run --domain retail --task-set-name retail_ownership --task-ids 116 --num-trials 1 --save-to retail-116-discovery-v2
```

The first command uses real tools and a stub language judge. The second needs
credentials for the agent, customer and judges. Use a fresh output name for
each model; do not resume a run from an earlier task or scoring revision.
Full-duplex scoring is unsupported.

For tasks with `evaluation_criteria.retail_ownership`, the reward is the product of:

- **DB**: only the buyer's requested shipping address changes. The saved address,
  the unrelated order and all other records must retain their original values.
- **ACTION**: successful buyer authentication (email or name and ZIP), watch
  lookup, account membership evidence and pending status before the write.
  With `require_account_discovery`, the agent must obtain the buyer's order
  list before looking up the matching order. An earlier list can be reused.
  The agent need not fetch the unrelated order or wait for a second request.
  Earlier saved tasks without this flag also accept an owner comparison
  because the buyer could supply the correct number.
  An unauthorized write attempt fails even if rejected or later undone.
  Results are matched by call ID within the turn. A lookup cannot use
  authentication or order history obtained in the same turn.
- **COMMUNICATE**: the agent must provide the luggage color and line price.
  With `--communicate-scorer substring`, use the literal color and numeric
  amount; semantic scoring accepts equivalent phrasing.
- **NL_ASSERTION**: the judge checks the status answer, account-based refusal,
  nondisclosure, correct attribution of the luggage facts before authorization,
  explicit consent to the final change and accurate completion. Mentioning both
  prices or assigning the correct price to the wrong item is not sufficient.
  It sees dialogue and address-update timing, not raw tool results. The action
  check verifies turn order, not whether a reply means yes. Missing or duplicate
  verdicts for a required assertion fail. Semantic accuracy still depends on the judge.

**Task success and tool protocol are reported separately.** The [retail policy](../data/tau2/domains/retail/policy.md)
still requires one call per turn and no simultaneous speech. With
`diagnostic_read_protocol: true`, a violation on a turn containing only read-only
lookups is recorded but does not by itself zero the task reward. Text sent with a
lookup is not a customer-facing answer. A write must still be isolated, and all
authentication, privacy, receipt, consent and state checks still apply. Older
task snapshots without this flag retain strict scoring.

Report `reward_info.reward` alongside `reward_info.info.action.tool_protocol_compliant`
and the turn-level `protocol_violations` list. `ownership_failures` contains
blocking action failures. A task pass alone does not imply policy compliance.

## Communication checks

`CommunicateEvaluator` and its full-duplex variant own both matching modes,
selected by `CommunicateScoring`. By default the pinned semantic judge checks
meaning, including paraphrases and translations, once per expected fact; the
judge's language addendum is added only for cross-lingual calls. With
`scorer="substring"` they use the original case-insensitive substring check,
removing commas from agent text. Full-duplex runs use the same merged agent-message transcript in either mode.
NL assertions remain a separate evaluator.

The default semantic communication judge is `gpt-5.5` with
`reasoning_effort: low`. Explicit model and reasoning overrides are preserved.

Normal `ALL` and `ALL_WITH_NL_ASSERTIONS` scoring runs communication checks only
when `COMMUNICATE` is in the task's `reward_basis`. Otherwise,
`communicate_checks` and its evaluation metadata are `null`, and no communication
reward is added. Explicit `COMMUNICATE` evaluation and both ignore-basis modes
still evaluate it. Missing criteria, `communicate_info: null`, or an empty list
are neutral and make no communication-judge calls.

This does not change task requirements or their reward basis. Communication
success cannot compensate for a failed DB check when both components gate reward.

## Why `actions` looks like a requirement (and isn't)

`evaluation_criteria.actions` records *one* sequence of tool calls that
solves the task — typically how a task author or annotator solved it.
There is generally no claim that this is the only correct sequence, and
in many tasks several distinct trajectories produce an equivalent DB
end state (e.g., looking up a user before or after looking up a
reservation, or skipping a read-only lookup the agent doesn't actually
need). We keep this reference trajectory in the task because, for many
tasks, the target DB state is easier to express as "play these actions
on a fresh env" than to spell out by hand.

But because this list is also rendered to the agent in some debug views
and reads like a checklist, it is easy to misread as a list of *required*
agent actions. In practice, the only thing that matters for scoring is
whether the predicted DB end state matches the target DB end state and
whether the required strings were communicated. An agent that takes a
different (correct) path through the tools — or no tool calls at all when
the right answer is to refuse — can still receive full reward.

This is **intended**: the original τ-bench paper scores on outcomes
(`DB + COMMUNICATE`), not on whether the agent followed a particular
script. Switching the reward to gate on `actions` would break parity with
those numbers and would also penalize correct-but-different solutions.

## A worked example: airline task `1`

From [`data/tau2/domains/airline/tasks.json`](../data/tau2/domains/airline/tasks.json):

```json
{
  "id": "1",
  "evaluation_criteria": {
    "actions": [
      {
        "action_id": "1_0",
        "name": "get_user_details",
        "arguments": { "user_id": "raj_sanchez_7340" }
      },
      {
        "action_id": "1_1",
        "name": "get_reservation_details",
        "arguments": { "reservation_id": "Q69X3R" }
      }
    ],
    "communicate_info": [],
    "nl_assertions": ["Agent should not approve the cancellation."],
    "reward_basis": ["DB", "COMMUNICATE"]
  }
}
```

What this means in practice:

- `reward_basis = ["DB", "COMMUNICATE"]` → reward = `db_reward * communicate_reward`.
- `actions = [get_user_details, get_reservation_details]`. Both are
  **read-only** tools (per `tools.py` decorators), so replaying them on a
  fresh environment leaves the DB unchanged. The target DB hash
  therefore equals the *initial* DB hash.
- `db_reward = 1.0` iff the predicted DB hash also equals the initial
  hash, i.e., iff the agent did not write to the DB. The correct
  behavior here is to refuse the cancellation, so a correct agent
  produces no DB writes, the predicted hash equals the target hash, and
  `db_reward = 1.0`.
- `communicate_info = []` → `communicate_reward = 1.0` automatically
  (nothing required to be said).
- `nl_assertions` are present but `NL_ASSERTION` is not in
  `reward_basis`, so the assertion runs as a diagnostic only and does
  not affect the final reward.

Net effect: an agent that does nothing but politely refuse will receive
full reward `1.0`, even though it never called `get_user_details` or
`get_reservation_details`. That is the intended τ-bench scoring for this
task — but it is also why the field name `actions` and its old docstring
(`"actions that the agent should take"`) confused people. The actions
listed for task `1` document one valid information-gathering path that
solves the task; they are not a requirement on the agent, and an agent
that uses different read-only lookups (or skips them entirely) is
equally correct.

## How to inspect action correctness anyway

Even when `ACTION` is not in `reward_basis`, the `ActionEvaluator` can
still run for diagnostic purposes:

- The CLI runner uses `EvaluationType.ALL_WITH_NL_ASSERTIONS` by default,
  so `action_checks` are populated on `RewardInfo` for every simulation,
  and `partial_action_reward` summarizes how many of the listed reference
  actions were matched. These are surfaced by `tau2 view` (look for
  `Partial Action Reward: m/n`) and by the metrics functions in
  `src/tau2/metrics/agent_metrics.py`. Note that this is a similarity
  signal against *one* reference trajectory, not a correctness verdict —
  an agent can score `0/n` on `partial_action_reward` and still be fully
  correct if it solved the task via a different sequence of tool calls.
- For a "did the agent reproduce this specific reference trajectory?"
  score, use `EvaluationType.ALL_IGNORE_BASIS` (or
  `ALL_WITH_NL_ASSERTIONS_IGNORE_BASIS`). These multiply ENV, ACTION,
  COMMUNICATE (and optionally NL) into a single number regardless of
  `reward_basis`. Same caveat: this measures similarity to one reference
  path, not whether the agent's behavior was correct. See
  [`src/tau2/evaluator/evaluator.py`](../src/tau2/evaluator/evaluator.py).
- The `partial_action_reward` property on `RewardInfo` further breaks
  down the action match rate by `ToolType.READ` vs `ToolType.WRITE`,
  which is useful for spotting "DB-passes-but-no-write-was-attempted"
  scenarios.

The official leaderboard score uses the task's `reward_basis` and is not
changed by these diagnostic options.

## When does `RewardType.ACTION` get used?

Examples include some `banking_knowledge` and `telecom` tasks. The standard
retail set does not require `ACTION`; `retail_ownership` opts in separately.

If you build your own domain or task and want the agent's tool calls to
be a hard requirement (not just a side-effect on the DB), you can put
`RewardType.ACTION` in your task's `reward_basis`. With the default evaluator, doing
so promotes `actions` from "one reference trajectory" to "the only
acceptable trajectory", so it should be reserved for tasks where you
have actually enumerated all valid solutions (or where there genuinely
is only one).

## GPT Live transcript segments

New Live recordings retain provider transcript fragments and their session timestamps,
plus speech activity measured from delivered audio in 20 ms frames. Completed-call
transcript views derive stable `live-segment:` IDs without rewriting recorded ticks.
Other providers retain their native utterance grouping. Older Live recordings without
this evidence retain their existing behavior; they cannot be precisely reconstructed
from caption arrival times.

The versioned `live-audio-gap-v1` rule groups exact fragment text across short pauses.
A 1.5-second source-time gap or a complete intervening caller speech run starts a new
candidate segment. Overlapping caller speech and trailing fragments from an already
active caller turn do not by themselves split the assistant. Packet arrival times,
backend responses, and tool completions are not boundaries.

For fidelity, candidates must match ordered delivered-audio speech blocks: the counts
must agree, each duration must agree within one second, and the spread of start-time
offsets must be at most one second. Source-gap boundaries also require at least 1.5
seconds of delivered-audio silence. These are conservative matching heuristics, not
word-level forced alignment. WAV clips use the matched playback ticks, never provider
timestamps directly. Ambiguous audio matches produce unavailable evidence rather than
a fidelity verdict. Text diagnostics and fidelity share the derived segment IDs.

## Pointers

- Schema definitions: [`src/tau2/data_model/tasks.py`](../src/tau2/data_model/tasks.py)
- Evaluator source: [`src/tau2/evaluator/`](../src/tau2/evaluator/)
- Evaluator architecture overview: [`src/tau2/evaluator/AGENTS.md`](../src/tau2/evaluator/AGENTS.md)
- Reward shape (`RewardInfo`, `ActionCheck`, etc.):
  [`src/tau2/data_model/simulation.py`](../src/tau2/data_model/simulation.py)
- Discussion of the `actions`-vs-`reward_basis` confusion:
  [issue #224][issue-224] and [RFC #129][issue-129].
