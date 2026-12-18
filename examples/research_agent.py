"""An executable, deterministic MCP client. No model or API key needed.

Run python examples/research_agent.py --output evidence from a checkout.
A planner can replace the policy in investigate() with the same tool calls.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def investigate(call):
    panel = call("overview", {})
    targets = [x["target"] for x in panel["switches"]["items"]]
    if not targets:
        raise ValueError("no targets")

    def query(name, **kw):
        return call(name, dict(kw, study_id=panel["study_id"]))

    case = query("witness", claim="identical_distribution_absorbs", limit=1)
    if not case["examples"]:
        case = query("witness", claim="match_absorbs", limit=1)
    if not case["examples"]:
        print("No observed counterexample in this window.")
        return
    e = case["examples"][0]
    a = query("trial", trial=e["trial"], lag=e["witness_lag"])
    b = query("trial", trial=e["trial"], lag=e["lag"])
    assert not a["mismatch"] and b["mismatch"]
    if case["claim"] == "identical_distribution_absorbs":
        assert a["tv"] == 0
    print(f"Trial {e['trial']} matched at +{a['lag']} and split at +{b['lag']}.")
    print(query("export", trial=e["trial"], lag=e["lag"])["replay"])
    settings = dict(target=targets[0], lag=e["lag"])
    if len(targets) > 1:
        settings.update(reference=targets[1])
    point = query("point", **settings)
    print(f"Point estimate {point['estimate']} in {point['n']} pairs.")
    for cluster in ("prompt", "seed"):
        stability = query("influence", **settings, cluster=cluster)
        print(cluster, stability["status"], "sign reversal", stability["sign_reversal"])
    cell = query("atlas", trial=e["trial"], lag=e["lag"], limit=1)
    print("Switch law", cell["summary"])
    if not cell["missing_paths"]:
        bounds = query("transport", trial=e["trial"])
        print("Expected changes across possible pairings", bounds["low"], bounds["high"])
        print(query("atlas_report", trial=e["trial"])["html"])
    print(query("brief", **settings)["html"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("evidence"))
    parser.add_argument("--study", type=Path)
    args = parser.parse_args()
    cmd = [sys.executable, "-m", "wmtrace", "agent", "--mcp", "--output-dir", str(args.output)]
    if args.study:
        cmd += ["--study", str(args.study)]
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8"
    ) as proc:
        n = 0

        def rpc(method, params):
            nonlocal n
            n += 1
            msg = dict(jsonrpc="2.0", id=n, method=method, params=params)
            proc.stdin.write(json.dumps(msg) + "\n")
            proc.stdin.flush()
            reply = json.loads(proc.stdout.readline())
            if reply.get("id") != n or "error" in reply:
                raise RuntimeError(reply)
            return reply["result"]

        rpc(
            "initialize",
            dict(
                protocolVersion="2025-11-25",
                capabilities={},
                clientInfo=dict(name="example", version="1"),
            ),
        )
        proc.stdin.write(json.dumps(dict(jsonrpc="2.0", method="notifications/initialized")) + "\n")
        tools = {t["name"] for t in rpc("tools/list", {})["tools"]}

        def call(name, arguments):
            if name not in tools:
                raise ValueError(name)
            msg = rpc("tools/call", dict(name=name, arguments=arguments))
            if msg["isError"]:
                raise RuntimeError(msg["content"][0]["text"])
            return msg["structuredContent"]

        investigate(call)
        proc.stdin.close()


if __name__ == "__main__":
    main()
