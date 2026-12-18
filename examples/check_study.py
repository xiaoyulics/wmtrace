"""Reproduce a stratified subset of the public propagation study on local CPU models.

Run from a source checkout with the HF extra installed:
    python examples/check_study.py --snapshot ./smol-135m --snapshot2 ./smol-360m

By default, check both a switched first ID and a preserved first ID for each
model and target where available. This is a regression sample, not an estimate
of how often either outcome occurs. Pass --all to check every recorded trial.

Each comparison regenerates A and B from the prompt, scheduling the substitute
as a plain Arena processor that checks the absolute index. It then runs the
single-fork API on A. Both must match the study at every decision. At each
visited prefix, also check retained candidate rows, probabilities and winner
against the independent full-vocabulary sampler in check_arena.py.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from wmtrace import Arena, HFEngine, load_plugin
from wmtrace.algorithms import transform
from wmtrace.engine import Engine
from wmtrace.race import Policy, make_noise
from wmtrace.study import load_study

if __package__:
    from .check_arena import check_decision
else:
    from check_arena import check_decision


def _changed(trial):
    start = trial["steps"][0]
    return start["a"]["id"] != start["b"]["id"]


def sample(trials):
    """Cover each model/target/outcome, favoring less-tested prompts and seeds."""
    groups = {}
    for i, trial in enumerate(trials):
        group = (trial["model"], trial["target"], _changed(trial))
        groups.setdefault(group, []).append(i)
    used = Counter()

    def features(i):
        t = trials[i]
        return [("prompt", t["prompt"]), ("seed", t["seed"]), ("at", t["at"])]

    for group in sorted(groups):
        i = min(groups[group], key=lambda k: sum(used[x] for x in features(k)))
        used.update(features(i))
        yield i


def check_trial(lab, trial, errors):
    model = trial["model"]
    at, n = trial["at"], trial["horizon"]
    source, target = trial["source"], trial["target"]
    if trial["key_mode"] != "public-hf-demo":
        raise ValueError("the study must use the public demo key")

    pending = {}
    for lane in ("a", "b"):
        prefix = trial["prefix_ids"][:]
        for frame in trial["steps"]:
            decision = frame[lane]
            if decision is None:
                break
            pending.setdefault(tuple(prefix), []).append((lane, decision))
            prefix.append(decision["id"])
    policy = Policy(bias=0, **trial["steps"][0]["sampling"])

    def scheduled(step, logits):
        # Arena calls every processor on each distinct prefix. Check both
        # decisions when the histories match. Evidence never decides the draw.
        checks = pending.pop(step.generated_ids, ())
        if checks:
            noise = make_noise(logits.numel(), trial["seed"], step.index)
            for lane, d in checks:
                name = target if lane == "b" and step.index == at else source
                marked = transform(lab.algorithms[name], step, logits)
                location = f"{model} {name} {lane} step {step.index}"
                check_decision(d, logits, marked, noise, policy, errors, location)
        return lab.algorithms[target if step.index == at else source](step, logits)

    # Use a separate registry but share a single local checkpoint per model.
    oracle = Arena({model: lab.model(model)}, {source: lab.algorithms[source], "once": scheduled})
    parent = oracle.compare(
        trial["prompt"],
        seed=trial["seed"],
        steps=at + n,
        **trial["steps"][0]["sampling"],
    )
    if pending:
        raise AssertionError("some stored histories were never visited")
    paths = parent["models"][0]
    for lane, path in enumerate(paths["paths"]):
        side = "ab"[lane]
        steps = [s[side] for s in trial["steps"] if s[side] is not None]
        if trial["prefix_ids"] + [d["id"] for d in steps] != path["ids"]:
            raise AssertionError(f"{side} differs from generation with the scheduled processor")
        for j, (frame_id, decision) in enumerate(zip(path["frames"][at:], steps)):
            draw = paths["frames"][frame_id]["decisions"][lane]
            if draw["rows"] != decision["rows"]:
                raise AssertionError(f"{side} candidate evidence differs at offset {j}")
    fork = lab.intervene(parent, model=model, source=source, target=target, at=at, horizon=n)
    for key in (
        "algorithms",
        "prompt_ids",
        "prefix_ids",
        "noise_sha256",
        "steps",
        "prefix_text",
        "a_text",
        "b_text",
    ):
        if fork[key] != trial[key]:
            raise AssertionError(f"single-fork replay differs in {key}")
    for token, label in fork["labels"].items():
        if trial["labels"][token] != label:
            raise AssertionError(f"decoded label differs for ID {token}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, help="default bundled study")
    parser.add_argument("--snapshot", type=Path, required=True, help="local 135M checkpoint")
    parser.add_argument("--snapshot2", type=Path, required=True, help="local 360M checkpoint")
    parser.add_argument("--all", action="store_true", help="check all trials")
    args = parser.parse_args()
    study = load_study(args.input)
    models = {
        "smol-135m": lambda: Engine(args.snapshot),
        "smol-360m": lambda: HFEngine(args.snapshot2),
    }
    adaptive = load_plugin(f"{Path(__file__).with_name('my_watermark.py')}:mark")
    lab = None
    trials = study["trials"]
    indices = list(range(len(trials)) if args.all else sample(trials))
    if not indices:
        raise ValueError("no recorded forks available")
    errors = {}
    for i in indices:
        t = trials[i]
        model = t["model"]
        if model not in models:
            raise ValueError(f"unknown public model {model}")
        # The two checkpoints need not live in memory at the same time.
        if lab is None or model not in lab.models:
            lab = Arena({model: models[model]}).register("adaptive", adaptive)
        print(
            f"trial {i} · {t['model']} · {t['target']} · seed {t['seed']}",
            file=sys.stderr,
            flush=True,
        )
        check_trial(lab, t, errors)
    selected = [trials[i] for i in indices]
    summary = {
        "indices": indices,
        "max_abs_error": errors,
        "checked_trials": len(indices),
        "models": sorted({t["model"] for t in selected}),
        "targets": sorted({t["target"] for t in selected}),
        "distinct_prompts": len({t["prompt"] for t in selected}),
        "distinct_seeds": len({t["seed"] for t in selected}),
        "changed_at_fork": sum(map(_changed, selected)),
        "checked_decisions": sum(
            d[lane] is not None for t in selected for d in t["steps"] for lane in ("a", "b")
        ),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
