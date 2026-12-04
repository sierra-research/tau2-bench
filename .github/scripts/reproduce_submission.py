#!/usr/bin/env python3
"""Rerun a sample of a leaderboard submission's tasks and compare rewards.

Used by .github/workflows/reproduce-submission.yml in three steps:

- ``resolve``: validate the dispatch inputs, pin the commit to run and build the
  ``tau2 run`` command. No secrets.
- ``run``: run that command in the pinned checkout, then check the output for
  secret values. The only step with secrets.
- ``report``: write the per-task job summary and, when the submission's own
  trajectories are published, the paired comparison. No secrets.

Standard library only, so it runs without installing the checked-out code.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

SUBMISSIONS_PREFIX = "web/leaderboard/public/submissions/"
PUBLIC_SUBMISSIONS_URL = (
    "https://sierra-tau-bench-public.s3.us-west-2.amazonaws.com/submissions"
)
# 1.x text results are only comparable when run from this release.
TEXT_1X_TAG = "v1.0.1"
BENCHMARKS = ("voice-v1", "text")
DOMAINS = ("airline", "retail", "telecom")
MAX_TASKS = 30
# Always exposed to the run step (user simulator and judges).
BASE_SECRETS = ("OPENAI_API_KEY",)
VOICE_SECRETS = ("ELEVENLABS_API_KEY",)
# Extra provider secrets a run may request by name. Each must also have a
# matching line in the run step's env in reproduce-submission.yml.
ALLOWED_EXTRA_SECRETS = (
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "XAI_API_KEY",
    "DASHSCOPE_API_KEY",
    "PHONIC_API_KEY",
    "AVARTHA_API_KEY",
    "APRIEL_REALTIME_API_KEY",
    "APRIEL_REALTIME_BASE_URL",
    "APRIEL_CLOUD_AUTH_TOKEN",
    "PINE_API_KEY",
    "PINE_REALTIME_BASE_URL",
    "SMALLEST_API_KEY",
    "SMALLEST_WS_URL",
    "LAUNA_API_KEY",
    "LAUNA_WS_URL",
    "OPENROUTER_API_KEY",
    "RESIA_API_KEY",
    "RESIA_FULLPLEX_BACKEND_MODEL",
    "RESIA_FULLPLEX_URL",
)
# Generic environment secrets the owner overwrites for each new submission, so
# a new adapter's env var names need no workflow change. A run maps a slot to
# the name the adapter reads with secret_map (TARGET=SUBMISSION_SECRET_N); the
# agent sees the value only under that name. Each slot must also have a
# matching line in the run step's env in reproduce-submission.yml.
SECRET_SLOTS = tuple(f"SUBMISSION_SECRET_{n}" for n in range(1, 5))
ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
# secret_map targets that would replace our own keys or change how the
# runtime, Python, uv, LiteLLM, TLS or networking behaves.
RESERVED_TARGETS = frozenset(
    {
        *BASE_SECRETS,
        *VOICE_SECRETS,
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "PWD",
        "TMPDIR",
        "TMP",
        "TEMP",
        "TERM",
        "TZ",
        "LANG",
        "LANGUAGE",
        "IFS",
        "ENV",
        "BASH_ENV",
        "CDPATH",
        "PS4",
        "CI",
        "VIRTUAL_ENV",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "WEBSOCKET_CLIENT_CA_BUNDLE",
        "NODE_OPTIONS",
        "NODE_EXTRA_CA_CERTS",
        "GLIBC_TUNABLES",
        "GCONV_PATH",
        "LOCPATH",
        "NLSPATH",
        "HOSTALIASES",
        "LOCALDOMAIN",
        "RES_OPTIONS",
        "PLAN",
        "CODE_DIR",
        "OUT_DIR",
    }
)
RESERVED_TARGET_PREFIXES = (
    "PYTHON",
    "LD_",
    "DYLD_",
    "UV_",
    "PIP_",
    "LITELLM_",
    "GITHUB_",
    "RUNNER_",
    "ACTIONS_",
    "GIT_",
    "SSL_",
    "OPENSSL_",
    "GRPC_",
    "LC_",
    "XDG_",
    "MALLOC_",
    "BASH_FUNC_",
    "SUBMISSION_SECRET_",
)
# Catches HTTP_PROXY, HTTPS_PROXY, ALL_PROXY, NO_PROXY and the like.
RESERVED_TARGET_SUFFIXES = ("_PROXY",)
# Endpoint and model settings, not credentials: runs may record them, so the
# output scan skips them.
NOT_SCANNED_SUFFIXES = ("_URL", "_MODEL")
# Released voice-v1 settings (src/tau2/config.py); a --benchmark none sample
# would otherwise use the custom-run defaults.
VOICE_V1_FLAGS = [
    "--user-llm",
    "openai/gpt-5.5",
    "--user-llm-args",
    '{"reasoning_effort":"low"}',
    "--max-steps-seconds",
    "2400",
]
NOISE_NOTE = (
    "A 20-task sample gives roughly ±15 points of noise on the pass rate, so "
    "a gap smaller than that is consistent with the submitted result."
)

# Default API host per voice provider, taken from each adapter's default URL.
# The run job's egress allowlist holds only this host, OpenAI and ElevenLabs.
VOICE_PROVIDER_HOSTS = {
    "openai": "api.openai.com",
    "openai_live": "api.openai.com",
    "xai": "api.x.ai",
    "phonic": "api.phonic.co",
    "qwen": "dashscope-intl.aliyuncs.com",
    "gemini": "generativelanguage.googleapis.com",
    "resia_fullplex": "api.resia.ai",
}
# Default API host for a text agent, by LiteLLM model prefix.
TEXT_MODEL_HOSTS = (
    (re.compile(r"^(openai/|gpt-|o[0-9])"), "api.openai.com"),
    (re.compile(r"^(anthropic/|claude)"), "api.anthropic.com"),
    (re.compile(r"^(gemini/)"), "generativelanguage.googleapis.com"),
    (re.compile(r"^(xai/)"), "api.x.ai"),
    (re.compile(r"^(openrouter/)"), "openrouter.ai"),
)
HOST_RE = re.compile(
    r"^(?=.{1,253}$)[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
    r"(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*\.[a-z][a-z0-9-]*[a-z0-9]$"
)
TASK_ID_RE = re.compile(r"^[A-Za-z0-9_.:|\[\]-]{1,200}$")
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")
AGENT_RE = re.compile(r"^[a-z0-9_]{1,64}$")
MODEL_RE = re.compile(r"^[A-Za-z0-9._:/@-]{1,128}$")
SUBMISSION_PR_RE = re.compile(r"^#?([0-9]{1,7})(?::(.+))?$")


class InputError(Exception):
    pass


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def git_show(sha: str, path: str) -> str | None:
    result = subprocess.run(
        ["git", "show", f"{sha}:{path}"], capture_output=True, text=True
    )
    return result.stdout if result.returncode == 0 else None


def split_list(value: str) -> list[str]:
    return [item for item in re.split(r"[\s,]+", value.strip()) if item]


def parse_secret_map(value: str, requested: list[str]) -> dict[str, str]:
    """Parse ``TARGET=SUBMISSION_SECRET_N`` pairs into {target: slot}.

    ``requested`` holds the allowlisted names from the ``secrets`` input, which
    a target may not shadow. Only names are handled here, never values.
    """
    mapping: dict[str, str] = {}
    used_slots: set[str] = set()
    for item in split_list(value):
        target, sep, slot = item.partition("=")
        if not sep or not target or not slot:
            raise InputError(
                f"secret_map entry {item!r} must be TARGET_NAME=SUBMISSION_SECRET_N"
            )
        if slot not in SECRET_SLOTS:
            raise InputError(
                f"secret_map slot {slot!r} is not one of {', '.join(SECRET_SLOTS)}"
            )
        if not ENV_NAME_RE.fullmatch(target):
            raise InputError(
                f"secret_map target {target!r} must match {ENV_NAME_RE.pattern}"
            )
        upper = target.upper()
        if (
            upper in RESERVED_TARGETS
            or upper.startswith(RESERVED_TARGET_PREFIXES)
            or upper.endswith(RESERVED_TARGET_SUFFIXES)
        ):
            raise InputError(f"secret_map target {target} is a reserved name")
        if target in requested:
            raise InputError(
                f"secret_map target {target} is also requested in secrets; use one"
            )
        if target in mapping:
            raise InputError(f"secret_map target {target} appears more than once")
        if slot in used_slots:
            raise InputError(f"secret_map uses {slot} more than once")
        mapping[target] = slot
        used_slots.add(slot)
    return dict(sorted(mapping.items()))


def submission_name(value: str) -> str:
    name = value.strip().removeprefix(SUBMISSIONS_PREFIX).strip("/")
    if not NAME_RE.fullmatch(name) or ".." in name:
        raise InputError(
            f"submission directory must be a single name under {SUBMISSIONS_PREFIX}"
        )
    return name


def md(value: object) -> str:
    """Inline code for a table cell; pipes are escaped for GitHub tables."""
    text = str(value).replace("`", "'").replace("\n", " ").replace("|", "\\|")
    return f"`{text}`"


def write_summary(lines: list[str]) -> None:
    text = "\n".join(lines) + "\n"
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(text)
    print(text)


# --------------------------------------------------------------------- resolve


def resolve() -> dict:
    env = os.environ
    benchmark = env.get("INPUT_BENCHMARK", "")
    if benchmark not in BENCHMARKS:
        raise InputError(f"benchmark must be one of {', '.join(BENCHMARKS)}")
    domain = env.get("INPUT_DOMAIN", "")
    if domain not in DOMAINS:
        raise InputError(f"domain must be one of {', '.join(DOMAINS)}")

    task_ids = split_list(env.get("INPUT_TASK_IDS", ""))
    if not task_ids:
        raise InputError("task_ids is empty")
    if len(task_ids) > MAX_TASKS:
        raise InputError(f"at most {MAX_TASKS} task IDs per run")
    if len(set(task_ids)) != len(task_ids):
        raise InputError("task IDs must be unique")
    bad = [task for task in task_ids if not TASK_ID_RE.fullmatch(task)]
    if bad:
        raise InputError(f"invalid task IDs: {', '.join(bad)}")

    secrets = split_list(env.get("INPUT_SECRETS", ""))
    unknown = sorted(set(secrets) - set(ALLOWED_EXTRA_SECRETS))
    if unknown:
        raise InputError(
            f"secrets not in the allowlist: {', '.join(unknown)}. "
            f"Allowed: {', '.join(ALLOWED_EXTRA_SECRETS)}"
        )
    secrets = sorted(set(secrets))
    secret_map = parse_secret_map(env.get("INPUT_SECRET_MAP", ""), secrets)

    llm_args_input = env.get("INPUT_AGENT_LLM_ARGS", "").strip()
    llm_args = None
    if llm_args_input:
        if benchmark != "text":
            raise InputError("agent_llm_args applies to text runs only")
        if len(llm_args_input) > 2000:
            raise InputError("agent_llm_args is too long")
        try:
            parsed = json.loads(llm_args_input)
        except json.JSONDecodeError as error:
            raise InputError(f"agent_llm_args is not valid JSON: {error}") from None
        if not isinstance(parsed, dict):
            raise InputError("agent_llm_args must be a JSON object")
        llm_args = json.dumps(parsed, separators=(",", ":"), sort_keys=True)

    # Which submission, and which commit holds its data.
    raw = env.get("INPUT_SUBMISSION", "").strip()
    dispatch_sha = env["GITHUB_SHA"]
    default_branch = env.get("DEFAULT_BRANCH", "main")
    pr_match = SUBMISSION_PR_RE.fullmatch(raw)
    pr_number = None
    pr_head = None
    code_changes: list[str] = []
    if pr_match:
        pr_number = int(pr_match.group(1))
        git(
            "fetch",
            "--no-tags",
            "--filter=blob:none",
            "origin",
            f"+refs/pull/{pr_number}/head:refs/reproduce/pr",
            f"+refs/heads/{default_branch}:refs/reproduce/base",
        )
        pr_head = git("rev-parse", "refs/reproduce/pr")
        merge_base = git("merge-base", "refs/reproduce/base", pr_head)
        changed = git("diff", "--name-only", merge_base, pr_head).splitlines()
        code_changes = [p for p in changed if not p.startswith(SUBMISSIONS_PREFIX)]
        if pr_match.group(2):
            name = submission_name(pr_match.group(2))
        else:
            dirs = sorted(
                {
                    p[len(SUBMISSIONS_PREFIX) :].split("/", 1)[0]
                    for p in changed
                    if p.startswith(SUBMISSIONS_PREFIX)
                    and "/" in p[len(SUBMISSIONS_PREFIX) :]
                }
            )
            if len(dirs) != 1:
                listed = ", ".join(dirs) or "none"
                raise InputError(
                    f"PR #{pr_number} changes {len(dirs)} submission directories "
                    f"({listed}); pass '{pr_number}:<directory>'"
                )
            name = submission_name(dirs[0])
        data_sha = pr_head
    else:
        name = submission_name(raw)
        data_sha = dispatch_sha

    sub_path = f"{SUBMISSIONS_PREFIX}{name}"
    text = git_show(data_sha, f"{sub_path}/submission.json")
    if text is None:
        if git_show(data_sha, f"{sub_path}/benchmark-metadata.json") is not None:
            raise InputError(f"{name} is a 2.0 package; only voice-v1 and 1.x text")
        raise InputError(f"{sub_path}/submission.json not found at {data_sha}")
    submission = json.loads(text)
    modality = submission.get("modality") or "text"
    if (benchmark == "voice-v1") != (modality == "voice"):
        raise InputError(f"{name} is a {modality} submission, not {benchmark}")

    # Which code to run.
    if pr_head and (benchmark == "voice-v1" or code_changes):
        code_sha, code_source = pr_head, f"PR #{pr_number} head"
    elif benchmark == "voice-v1":
        code_sha, code_source = dispatch_sha, "dispatch ref"
    else:
        git(
            "fetch",
            "--no-tags",
            "--filter=blob:none",
            "origin",
            f"+refs/tags/{TEXT_1X_TAG}:refs/reproduce/tag",
        )
        code_sha = git("rev-parse", "refs/reproduce/tag^{commit}")
        code_source = f"{TEXT_1X_TAG} tag: 1.x text, and the submission adds no code"

    # Task IDs must be in the domain's base split at that commit.
    splits = git_show(code_sha, f"data/tau2/domains/{domain}/split_tasks.json")
    if splits is None:
        raise InputError(f"no split_tasks.json for {domain} at {code_sha}")
    base = set(json.loads(splits)["base"])
    outside = [task for task in task_ids if task not in base]
    if outside:
        raise InputError(f"not in the {domain} base split: {', '.join(outside)}")
    if benchmark == "voice-v1":
        # A --benchmark none English sample swaps in the pack's reviewed tasks
        # for these IDs; voice-v1 ran the registry originals.
        replaced_file = git_show(
            code_sha, f"data/tau2/multilingual/en/{domain}_tasks_en.json"
        )
        replaced = {t["id"] for t in json.loads(replaced_file or "[]")}
        clash = [task for task in task_ids if task in replaced]
        if clash:
            raise InputError(
                "voice-v1 samples run as --benchmark none, which replaces these "
                f"{domain} tasks with the English pack's reviewed versions, so they "
                f"would not match the submission: {', '.join(clash)}. Pick IDs "
                f"outside data/tau2/multilingual/en/{domain}_tasks_en.json."
            )

    # Agent and command.
    agent = env.get("INPUT_AGENT", "").strip()
    model = env.get("INPUT_MODEL", "").strip()
    voice_config = submission.get("voice_config") or {}
    if benchmark == "voice-v1":
        agent = agent or str(voice_config.get("provider") or "")
        model = model or str(voice_config.get("model") or "")
    else:
        agent = agent or "llm_agent"
    if not AGENT_RE.fullmatch(agent):
        raise InputError("agent must be a provider or agent name ([a-z0-9_])")
    if not MODEL_RE.fullmatch(model):
        raise InputError("model is required ([A-Za-z0-9._:/@-], up to 128 chars)")

    # Newer voice adapters (for example OpenAI Live) need the `live` extra.
    extra = ""
    if benchmark == "voice-v1":
        pyproject = git_show(code_sha, "pyproject.toml") or ""
        extra = "live" if re.search(r"^live\s*=", pyproject, re.M) else "voice"

    host = env.get("INPUT_PROVIDER_HOST", "").strip().lower()
    if not host:
        if benchmark == "voice-v1":
            host = VOICE_PROVIDER_HOSTS.get(agent, "")
        else:
            host = next((h for rx, h in TEXT_MODEL_HOSTS if rx.match(model)), "")
    if not host:
        raise InputError(
            f"provider_host is required: no known API host for {agent} / {model}"
        )
    if not HOST_RE.fullmatch(host):
        raise InputError(
            "provider_host must be a hostname such as api.example.com "
            "(no scheme, port, path, wildcard or IP address)"
        )

    methodology = submission.get("methodology") or {}
    argv = ["tau2", "run"]
    if benchmark == "voice-v1":
        argv += ["--audio-native", "--benchmark", "none", "--language", "en"]
    argv += ["--domain", domain, "--task-ids", *task_ids, "--num-trials", "1"]
    if benchmark == "voice-v1":
        argv += ["--audio-native-provider", agent, "--audio-native-model", model]
        argv += VOICE_V1_FLAGS
        if agent == "openai":
            argv += ["--voice", "marin"]
    else:
        argv += ["--agent", agent, "--agent-llm", model]
        if llm_args:
            argv += ["--agent-llm-args", llm_args]
        # 1.x text submissions record the user simulator model they ran with.
        user_llm = str(methodology.get("user_simulator") or "")
        if MODEL_RE.fullmatch(user_llm):
            argv += ["--user-llm", user_llm]

    return {
        "submission": name,
        "pr": pr_number,
        "pr_head": pr_head,
        "code_sha": code_sha,
        "code_source": code_source,
        "code_changes": len(code_changes),
        "benchmark": benchmark,
        "domain": domain,
        "voice": benchmark == "voice-v1",
        "extra": extra,
        "task_ids": task_ids,
        "argv": argv,
        "secrets": secrets,
        # {target env var: slot}; secret_slots lets the workflow pass only the
        # mapped slots to the run step.
        "secret_map": secret_map,
        "secret_slots": sorted(secret_map.values()),
        "provider_host": host,
        "trajectory_file": (submission.get("trajectory_files") or {}).get(domain),
        "submitted_user_simulator": methodology.get("user_simulator"),
        "submitted_max_steps_seconds": voice_config.get("max_steps_seconds"),
    }


def cmd_resolve() -> int:
    try:
        plan = resolve()
    except InputError as error:
        print(f"::error::{error}")
        write_summary(["## Reproduce submission: input rejected", "", str(error)])
        return 1
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as handle:
        handle.write(f"plan={json.dumps(plan, separators=(',', ':'))}\n")
        handle.write(f"code_sha={plan['code_sha']}\n")
    write_summary(plan_lines(plan, "Reproduce submission: plan (awaiting approval)"))
    return 0


def secret_map_text(plan: dict) -> str:
    pairs = (plan.get("secret_map") or {}).items()
    return ", ".join(md(f"{target}={slot}") for target, slot in pairs) or "none"


def plan_lines(plan: dict, title: str) -> list[str]:
    pr = f"#{plan['pr']}" if plan["pr"] else "none (merged submission)"
    secrets = ", ".join(
        [
            *BASE_SECRETS,
            *(VOICE_SECRETS if plan["voice"] else ()),
            *plan["secrets"],
            *(plan.get("secret_map") or {}),
        ]
    )
    lines = [
        f"## {title}",
        "",
        "| | |",
        "|---|---|",
        f"| Submission | {md(plan['submission'])} |",
        f"| PR | {pr} |",
        f"| PR head SHA | {md(plan['pr_head'] or '-')} |",
        f"| Provider host (egress allowed) | {md(plan['provider_host'])} |",
        f"| Secret slot map | {secret_map_text(plan)} |",
        f"| Code that runs | {md(plan['code_sha'])} ({plan['code_source']}) |",
        f"| Files changed outside submissions/ | {plan['code_changes']} |",
        f"| Benchmark / domain | {plan['benchmark']} / {plan['domain']} |",
        f"| Tasks | {len(plan['task_ids'])} |",
        f"| Secrets exposed | {secrets} |",
        f"| Submitted user simulator | {md(plan['submitted_user_simulator'] or '-')} |",
    ]
    if plan["voice"]:
        lines.append(
            "| Submitted call limit (s) | "
            f"{md(plan['submitted_max_steps_seconds'] or '-')} |"
        )
    lines += ["", "Command:", "", "```", shlex.join(plan["argv"]), "```"]
    return lines


# ------------------------------------------------------------------------- run


def cmd_run() -> int:
    plan = json.loads(os.environ["PLAN"])
    code_dir = Path(os.environ["CODE_DIR"])
    out_dir = Path(os.environ["OUT_DIR"])
    names = [*BASE_SECRETS, *(VOICE_SECRETS if plan["voice"] else ()), *plan["secrets"]]
    secret_map: dict[str, str] = plan.get("secret_map") or {}
    missing = [name for name in names if not os.environ.get(name)]
    missing += [slot for slot in secret_map.values() if not os.environ.get(slot)]
    if missing:
        print(f"::error::secrets not set in the environment: {', '.join(missing)}")
        return 1
    head = git("-C", str(code_dir), "rev-parse", "HEAD")
    if head != plan["code_sha"]:
        print(f"::error::checkout is at {head}, expected {plan['code_sha']}")
        return 1

    # Mapped slots reach the agent only under their target names, with the
    # value copied unchanged so GitHub's log masking still matches it.
    child_env = {k: v for k, v in os.environ.items() if k not in SECRET_SLOTS}
    for target, slot in secret_map.items():
        child_env[target] = os.environ[slot]

    # The install job built the venv; this job has no network for uv.
    tau2 = str(code_dir / ".venv" / "bin" / "tau2")
    argv = [tau2, *plan["argv"][1:], "--save-to", str(out_dir)]
    print("Running:", shlex.join(argv), flush=True)
    status = subprocess.run(argv, cwd=code_dir, env=child_env).returncode

    # Remove the output if any secret value ended up in it.
    scanned = [
        *((name, os.environ[name]) for name in names),
        *((target, os.environ[slot]) for target, slot in secret_map.items()),
    ]
    values = [
        value.encode()
        for name, value in scanned
        if len(value) >= 8 and not name.endswith(NOT_SCANNED_SUFFIXES)
    ]
    leaked = []
    for path in sorted(p for p in out_dir.rglob("*") if p.is_file()):
        data = path.read_bytes()
        if any(value in data for value in values):
            leaked.append(str(path.relative_to(out_dir)))
    if leaked:
        shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        (out_dir / "SECRET_FOUND.txt").write_text(
            "Output removed: a secret value was found in:\n" + "\n".join(leaked) + "\n"
        )
        print(f"::error::secret value found in {len(leaked)} output files; removed")
        return 1
    return status


# ---------------------------------------------------------------------- report


def rewards_from_results(data: dict) -> list[tuple[str, float | None]]:
    entries = data.get("simulation_index") or data.get("simulations") or []
    rows = []
    for entry in entries:
        reward = entry.get("reward")
        if reward is None:
            reward = (entry.get("reward_info") or {}).get("reward")
        rows.append((str(entry.get("task_id")), reward))
    return rows


def load_local(out_dir: Path) -> list[tuple[str, float | None]]:
    rows: list[tuple[str, float | None]] = []
    for results in sorted(out_dir.rglob("results.json")):
        data = json.loads(results.read_text())
        found = rewards_from_results(data)
        if not found:
            for sim in sorted((results.parent / "simulations").glob("*.json")):
                found += rewards_from_results(
                    {"simulations": [json.loads(sim.read_text())]}
                )
        rows += found
    return rows


def fetch_json(url: str) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            return json.loads(response.read())
    except Exception as error:  # noqa: BLE001 - missing data is reported, not fatal
        print(f"Could not load {url}: {error}")
        return None


def load_submitted(
    plan: dict,
) -> tuple[list[tuple[str, float | None]] | None, list[str]]:
    base = f"{PUBLIC_SUBMISSIONS_URL}/{urllib.parse.quote(plan['submission'])}/trajectories"
    file = plan.get("trajectory_file")
    if plan["voice"]:
        urls = [f"{base}/{urllib.parse.quote(file)}/results.json"] if file else []
    else:
        urls = [f"{base}/{plan['domain']}/results.json"]
        if file:
            urls.append(f"{base}/{urllib.parse.quote(file)}")
    for url in urls:
        data = fetch_json(url)
        if data is not None:
            return rewards_from_results(data), urls
    return None, urls


def by_task(rows: list[tuple[str, float | None]]) -> dict[str, list[float | None]]:
    grouped: dict[str, list[float | None]] = {}
    for task, reward in rows:
        grouped.setdefault(task, []).append(reward)
    return grouped


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def fmt(rewards: list[float | None] | None) -> str:
    if not rewards:
        return "missing"
    scored = [r for r in rewards if r is not None]
    if not scored:
        return "error"
    value = f"{mean(scored):.2f}"
    return value if len(rewards) == 1 else f"{value} ({len(scored)} trials)"


def pct(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f}%"


def cmd_report() -> int:
    plan = json.loads(os.environ["PLAN"])
    out_dir = Path(os.environ["OUT_DIR"])
    lines = plan_lines(plan, "Reproduce submission: results")
    lines += ["", f"Run outcome: **{os.environ.get('RUN_RESULT', 'unknown')}**", ""]
    if (out_dir / "SECRET_FOUND.txt").exists():
        lines += ["A secret value was found in the output, so it was removed."]
        write_summary(lines)
        return 1

    reproduced = by_task(load_local(out_dir)) if out_dir.exists() else {}
    submitted_rows, urls = load_submitted(plan)
    submitted = by_task(submitted_rows) if submitted_rows is not None else None

    header = (
        "| Task | Reproduced |"
        if submitted is None
        else ("| Task | Submitted | Reproduced |")
    )
    lines += [header, "|---|---|" + ("" if submitted is None else "---|")]
    paired_sub: list[float] = []
    paired_rep: list[float] = []
    for task in plan["task_ids"]:
        rep = reproduced.get(task)
        if submitted is None:
            lines.append(f"| {md(task)} | {fmt(rep)} |")
            continue
        sub = submitted.get(task)
        lines.append(f"| {md(task)} | {fmt(sub)} | {fmt(rep)} |")
        sub_scored = [r for r in sub or [] if r is not None]
        rep_scored = [r for r in rep or [] if r is not None]
        if sub_scored and rep_scored:
            paired_sub.append(mean(sub_scored))
            paired_rep.append(mean(rep_scored))

    rep_all = [
        r
        for task in plan["task_ids"]
        for r in reproduced.get(task) or []
        if r is not None
    ]
    lines += [""]
    if submitted is None:
        lines += [
            f"Reproduced pass rate: **{pct(mean(rep_all))}** on {len(rep_all)} tasks.",
            "",
            "Submitted trajectories were not found at "
            + (", ".join(urls) if urls else "any known location (no trajectory_files)")
            + ", so there is no paired comparison.",
        ]
    else:
        lines += [
            f"Pass rate on the {len(paired_rep)} tasks scored in both runs: "
            f"submitted **{pct(mean(paired_sub))}**, "
            f"reproduced **{pct(mean(paired_rep))}**.",
            "",
            "Submitted rewards are the mean over the submission's trials.",
        ]
    lines += ["", NOISE_NOTE]
    write_summary(lines)
    return 0


def main() -> int:
    commands = {"resolve": cmd_resolve, "run": cmd_run, "report": cmd_report}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        print(f"usage: {sys.argv[0]} {{{'|'.join(commands)}}}")
        return 2
    return commands[sys.argv[1]]()


if __name__ == "__main__":
    sys.exit(main())
