"""Regenerate the two-model public demo from local snapshots."""

import argparse
import gzip
from pathlib import Path
import sys
from wmtrace.algorithms import load_plugin
from wmtrace.arena import Arena, verify_arena, save_arena
from wmtrace.engine import Engine
from wmtrace.models import HFEngine
from wmtrace.time import DEFAULT_PROMPT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", required=True)
    p.add_argument("--snapshot2", required=True)
    p.add_argument("-o", "--output", type=Path, default=Path("arena.json"))
    args = p.parse_args()
    arena = Arena(
        {"smol-135m": lambda: Engine(args.snapshot), "smol-360m": lambda: HFEngine(args.snapshot2)}
    )
    arena.register(
        "adaptive", load_plugin(str(Path(__file__).with_name("my_watermark.py")) + ":mark")
    )
    data = arena.compare(
        DEFAULT_PROMPT,
        steps=48,
        seed=2026,
        progress=lambda *a: print(*a, flush=True, file=sys.stderr),
    )
    print(verify_arena(data, check_noise=True))
    save_arena(data, args.output)
    args.output.with_suffix(".json.gz").write_bytes(
        gzip.compress(args.output.read_bytes(), mtime=0)
    )


if __name__ == "__main__":
    main()
