"""Recompute every cached suffix directly with the model, without atlas reuse."""

from wmtrace.studio import load_example
from wmtrace.time import TimeMachine, load_tape, preset, summarize
import argparse
import json
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot")
    p.add_argument("--tape")
    args = p.parse_args()
    machine = TimeMachine(args.snapshot)
    t = load_tape(args.tape) if args.tape else load_example()
    result = machine.verify(t)
    n = len(t["steps"])
    a = t["atlas"]
    paths = tokens = 0
    for i in range(n):
        for mode, branches in a["branches"].items():
            policy, once, force = preset(t, i, mode)
            child = machine.fork(
                t, i, steps=min(n - i, a["horizon"]), policy=policy, once=once, force=force
            )
            rows = summarize(child, i)
            if rows != branches[i]:
                raise AssertionError((i, mode, "evidence mismatch"))
            paths += 1
            tokens += len(rows)
        if i % 8 == 7:
            print(i + 1, "/", n, flush=True, file=sys.stderr)
    print(json.dumps(dict(result, checked_branches=paths, checked_suffix_tokens=tokens), indent=2))


if __name__ == "__main__":
    main()
