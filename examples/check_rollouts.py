"""Recompute extra atlas paths from both pinned snapshots with a full-vocabulary reference."""

from collections import Counter
from pathlib import Path
import argparse
import json

from wmtrace import HFEngine, Policy, load_atlas, load_study
from wmtrace.engine import Engine
from wmtrace.atlas import source
from wmtrace.race import make_noise

if __package__:
    from .check_arena import check_decision
else:
    from check_arena import check_decision


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cells", type=Path, help="directory extracted from atlas-evidence.zip")
    p.add_argument("--snapshot", required=True)
    p.add_argument("--snapshot2", required=True)
    p.add_argument("--all", action="store_true", help="check every added suffix")
    args = p.parse_args()
    study = load_study()
    engines = {"smol-135m": Engine(args.snapshot), "smol-360m": HFEngine(args.snapshot2)}
    seen = set()
    errors = {}
    counts = Counter()
    sample = []
    for i in range(0, len(study["trials"]), 4):
        a = load_atlas(args.cells / f"{i}.json.gz")
        r = source(a)
        if r["source"] != "plain" or any(
            v["record"] != study["trials"][v["index"]] for v in a["recordings"].values()
        ):
            raise ValueError("expected original public plain-source evidence")
        key = r["model"], r["prompt"]
        if not args.all and i not in (32, 104) and key in seen:
            continue
        choices = [
            (int(k), v["tail"]) for k, v in a["paths"].items() if v["origin"] is None and v["tail"]
        ]
        if not choices:
            continue
        seen.add(key)
        engine = engines[r["model"]]
        prompt = engine.encode(r["prompt"])
        if list(prompt) != r["prompt_ids"]:
            raise AssertionError("tokenization differs")
        policy = Policy(bias=0, **r["steps"][0]["sampling"])
        for x, steps in sorted(choices)[: None if args.all else 2]:
            engine.start(list(prompt))
            ids = [*r["prefix_ids"], x]
            for d in steps:
                raw = engine.logits([*prompt, *ids]).double()
                g = make_noise(engine.vocab_size, r["seed"], len(ids))
                win = check_decision(d, raw, raw, g, policy, errors, (i, x, len(ids)))
                ids.append(win)
                counts[r["model"]] += 1
            sample.append([i, x, len(steps)])
    print(
        json.dumps(
            dict(
                coverage="all nonempty additional suffixes"
                if args.all
                else "first two extra nonempty suffixes by token ID from the first available cell per model and prompt, plus cells 32 and 104",
                model_prompt_pairs=len(seen),
                paths=len(sample),
                decisions=sum(counts.values()),
                decisions_by_model=counts,
                max_absolute_error=errors,
                trial_first_id_and_suffix_length=sample,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
