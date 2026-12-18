"""Build a full portable public branching fixture with pinned SmolLM2 weights."""

import argparse
from pathlib import Path
import time
from wmtrace.time import TimeMachine, build_atlas, save_tape, DEFAULT_PROMPT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--out", type=Path, default=Path("astronomer.time.json"))
    args = parser.parse_args()
    start = time.monotonic()
    machine = TimeMachine(args.snapshot)
    tape = machine.record(DEFAULT_PROMPT, steps=96, seed=2026, capacity=64)
    print(tape["text"], flush=True)
    print(machine.verify(tape), flush=True)

    def progress(i, n):
        if i % 8 == 0:
            print(f"{i}/{n} checkpoints, {time.monotonic() - start:.1f}s", flush=True)

    result = build_atlas(machine, tape, horizon=32, progress=progress)
    save_tape(result, args.out)
    print(args.out, args.out.stat().st_size)


if __name__ == "__main__":
    main()
