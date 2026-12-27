# Which card should receive the refund in Retail task 98?

In [issue #818](https://github.com/sierra-research/tau2-bench/issues/818) the
customer asks for “the other card” at confirmation. Both orders were charged
to the Mastercard ending in 8484. The reference sends both exchange refunds
there too. The customer has one other card, a Visa ending in 6791.

This experiment names that Visa in the simulated customer's instructions and
uses it for both exchanges on a copy of the task. The cancellation stays the
same. The experiment leaves the released tasks, benchmark pins and saved
results untouched.

## Replay the saved conversations

From the repository root, run the following with the core installation.
The replay needs no model or API key.

```sh
uv run python src/experiments/retail_exchange/replay.py \
  data/tau2/results/final/*retail*4trials.json
```

Each CSV row gives the file, trial and two database checks (1 for a match,
0 otherwise). The script starts from the task embedded in each recording.
For example, the older recordings have different wording about the bicycle.
It runs the original tools through `EnvironmentEvaluator` and stops if the
original check disagrees with the saved one. It then replays the same calls
against the proposed reference.

| Recording | Matches with recorded reference | Matches with Visa |
|---|---:|---:|
| Claude 3.7 Sonnet | 0/4 | 0/4 |
| GPT-4.1 | 3/4 | 1/4 |
| GPT-4.1 mini | 1/4 | 2/4 |
| o4-mini | 0/4 | 4/4 |

Seven trials gain a match, four lose one and five still fail. These are paired
checks of the final database state for one task. Some recorded customers
actually named the Mastercard. The replay cannot tell us what the agent would
have done if the customer had explicitly named the Visa.

## Try the revised request

For a fresh custom run, pass the corrected task to the ordinary text runner.
This uses your configured models and can incur API charges.

```python
from experiments.retail_exchange.replay import corrected_task
from tau2 import TextRunConfig
from tau2.runner import get_tasks, run_tasks

original, = get_tasks("retail", task_ids=["98"])
results = run_tasks(TextRunConfig(domain="retail"), [corrected_task(original)])
```

Run the offline checks with `uv run --extra dev pytest src/experiments/retail_exchange`.
They exercise both cards and both mixed-card outcomes with real Retail tools.
