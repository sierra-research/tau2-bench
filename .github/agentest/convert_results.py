"""Convert saved tau2-bench results to OTLP/JSON for agentest.

Each simulation becomes one trace: an invoke_agent span with the first user
message and the last assistant reply, plus one execute_tool span per tool call
(with its result taken from the matching tool message). One output file is
written per results file, with one trace per line.
Standard library only. Results files whose name contains "no-user"
(runs with no user simulator) are skipped, because they record no user message.

Usage: python convert_results.py <results dir> <output dir> [simulations per file]
"""

import glob
import json
import os
import sys


def attr(key, value):
    return {"key": key, "value": {"stringValue": value}}


def msg(role, text):
    return {"role": role, "parts": [{"type": "text", "content": text or ""}]}


def convert_file(src, dst, limit, base):
    with open(src, encoding="utf-8") as fh:
        data = json.load(fh)
    lines = []
    for i, sim in enumerate(data.get("simulations", [])[:limit], start=1):
        msgs = sim.get("messages") or []
        index = base + i
        tid = format(index, "032x")
        root = format(index, "016x")
        user = next(
            (
                m["content"]
                for m in msgs
                if m.get("role") == "user" and m.get("content")
            ),
            "",
        )
        final = ""
        for m in msgs:
            if m.get("role") == "assistant" and m.get("content"):
                final = m["content"]
        spans = [
            {
                "traceId": tid,
                "spanId": root,
                "name": "invoke_agent tau2",
                "startTimeUnixNano": "1700000000000000000",
                "endTimeUnixNano": "1700000000100000000",
                "attributes": [
                    attr("gen_ai.operation.name", "invoke_agent"),
                    attr("gen_ai.agent.name", "tau2"),
                    attr("gen_ai.input.messages", json.dumps([msg("user", user)])),
                    attr(
                        "gen_ai.output.messages", json.dumps([msg("assistant", final)])
                    ),
                ],
            }
        ]
        results = {
            m.get("id"): m.get("content") for m in msgs if m.get("role") == "tool"
        }
        n = 0
        for m in msgs:
            for tc in m.get("tool_calls") or []:
                if tc.get("requestor", "assistant") != "assistant":
                    continue
                n += 1
                res = results.get(tc.get("id"))
                spans.append(
                    {
                        "traceId": tid,
                        "spanId": format(index * 1000 + n, "016x"),
                        "parentSpanId": root,
                        "name": "execute_tool " + str(tc.get("name")),
                        "startTimeUnixNano": str(1700000000000000000 + n * 1000000),
                        "endTimeUnixNano": str(1700000000000000000 + n * 1000000 + 1),
                        "attributes": [
                            attr("gen_ai.operation.name", "execute_tool"),
                            attr("gen_ai.tool.name", str(tc.get("name"))),
                            attr(
                                "gen_ai.tool.call.arguments",
                                json.dumps(tc.get("arguments") or {}),
                            ),
                            attr(
                                "gen_ai.tool.call.result",
                                res if isinstance(res, str) else json.dumps(res),
                            ),
                        ],
                    }
                )
        lines.append(
            json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]})
        )
    with open(dst, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def main():
    src_dir, out_dir = sys.argv[1], sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    os.makedirs(out_dir, exist_ok=True)
    files = [
        f
        for f in sorted(glob.glob(os.path.join(src_dir, "*.json")))
        if "no-user" not in os.path.basename(f)
    ]
    total = 0
    for src in files:
        name = os.path.basename(src)[: -len(".json")] + ".otlp.jsonl"
        total += convert_file(src, os.path.join(out_dir, name), limit, total)
    sys.stdout.write(
        f"converted {total} simulations from {len(files)} results files to {out_dir}"
        + "\n"
    )


if __name__ == "__main__":
    main()
