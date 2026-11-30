#!/usr/bin/env python3
"""Paired task-level comparison of two run directories.

Computes the per-task pass^1 difference, an exact sign-flip test over the ten
task differences, and a task-cluster bootstrap interval for the mean difference.

Usage:
    python paired_test.py --runs runs --a qwen9b_q4 --b gptoss20b_q4
    python paired_test.py --runs runs --all
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
from collections import defaultdict
from pathlib import Path

SEED = 20261119
BOOTSTRAP = 20000

LABELS = {
    "qwen9b_q4": "Qwen 3.5 9B",
    "qwen4b_q4": "Qwen 3.5 4B",
    "gptoss20b_q4": "GPT-OSS 20B",
    "deepseek_chat": "DeepSeek chat",
    "phi4mini_instruct_q4km": "Phi-4-mini 3.8B",
}


def load_counts(runs: Path) -> dict[str, dict[str, tuple[int, int]]]:
    counts: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for path in sorted(runs.glob("*/*/task_*/trial_*/simulation.json")):
        candidates = [path.parts[-5], path.parts[-4]]
        model = next((name for name in candidates if name in LABELS), candidates[0])
        task = path.parts[-3].replace("task_", "")
        data = json.loads(path.read_text())
        reward = 1 if (data.get("reward_info") or {}).get("reward", 0) >= 1.0 else 0
        counts[model][task].append(reward)
    return {
        model: {task: (sum(values), len(values)) for task, values in tasks.items()}
        for model, tasks in counts.items()
    }


def compare(
    a: dict[str, tuple[int, int]],
    b: dict[str, tuple[int, int]],
    rng: random.Random,
) -> dict:
    tasks = sorted(set(a) & set(b), key=lambda value: int(value) if value.isdigit() else value)
    diffs = [a[task][0] / a[task][1] - b[task][0] / b[task][1] for task in tasks]
    observed = sum(diffs)
    flips = 0
    total = 0
    for signs in itertools.product((1, -1), repeat=len(diffs)):
        total += 1
        if abs(sum(sign * diff for sign, diff in zip(signs, diffs))) >= abs(observed) - 1e-12:
            flips += 1
    boot = []
    for _ in range(BOOTSTRAP):
        sample = [diffs[rng.randrange(len(diffs))] for _ in diffs]
        boot.append(sum(sample) / len(sample))
    boot.sort()
    low = boot[int(0.025 * len(boot))]
    high = boot[int(0.975 * len(boot)) - 1]
    return {
        "tasks": tasks,
        "diffs": diffs,
        "mean": sum(diffs) / len(diffs),
        "p": flips / total,
        "low": low,
        "high": high,
    }


def report(a_name: str, b_name: str, result: dict) -> None:
    a_label = LABELS.get(a_name, a_name)
    b_label = LABELS.get(b_name, b_name)
    print(f"### {a_label} vs {b_label}")
    print()
    print("| Task | Difference (pp) |")
    print("|---|---:|")
    for task, diff in zip(result["tasks"], result["diffs"]):
        print(f"| T{int(task) + 1} | {100 * diff:+.1f} |")
    print(
        f"| **Mean** | **{100 * result['mean']:+.2f}** |"
    )
    print()
    print(
        f"Exact sign-flip p = {result['p']:.4f}; "
        f"task-cluster bootstrap 95% CI = "
        f"[{100 * result['low']:.2f}, {100 * result['high']:.2f}] pp"
    )
    print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path(__file__).resolve().parent / "runs")
    parser.add_argument("--a", default=None)
    parser.add_argument("--b", default=None)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    counts = load_counts(args.runs)
    rng = random.Random(SEED)

    if args.all:
        models = [model for model in counts if model != "phi4mini_instruct_q4km"]
        for a_name, b_name in itertools.combinations(models, 2):
            report(a_name, b_name, compare(counts[a_name], counts[b_name], rng))
        return

    if not args.a or not args.b:
        raise SystemExit("Provide --a and --b, or --all")

    report(args.a, args.b, compare(counts[args.a], counts[args.b], rng))


if __name__ == "__main__":
    main()
