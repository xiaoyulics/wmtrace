"""Build independent, deduplicated demo rollouts for the one-step debugger.

Reuse the reference suffix only when the two absolute histories are identical.
For a fixed fork and source, two interventions picking the same ID share the
entire restored suffix. This is a property of the stateless processor contract.
"""

import argparse
import gzip
import hashlib
from pathlib import Path
from time import monotonic

from wmtrace import Arena, HFEngine, Step, load_arena
from wmtrace.algorithms import transform
from wmtrace.arena import _draw, _params, _top_rows
from wmtrace.engine import Engine
from wmtrace.race import make_noise
from wmtrace.time import DEMO_KEY, _json


def build(report, lab, model, source, targets, horizon):
    started = monotonic()
    alias = model["id"]
    engine = lab.model(alias)
    prompt = tuple(engine.encode(report["prompt"]))
    assert list(prompt) == model["prompt_ids"]
    seed, sampling = report["seed"], report["sampling"]
    names = [a["id"] for a in report["algorithms"]]
    path = model["paths"][names.index(source)]
    count = len(path["ids"])
    policy = _params(report["prompt"], count, seed, sampling)
    digests, labels = {}, {}

    def draw(prefix):
        i = len(prefix)
        raw = engine.logits([*prompt, *prefix]).double()
        step = Step(i, prompt, tuple(prefix), DEMO_KEY, alias)
        marked = transform(lab.algorithms[source], step, raw)
        g = make_noise(engine.vocab_size, seed, i)
        digests[i] = hashlib.sha256(g.numpy().astype("<f8", copy=False).tobytes()).hexdigest()
        rows = _top_rows(raw, marked, g, policy.top_k)
        return dict(id=_draw(rows, policy)["winner"], rows=rows, algorithm=source)

    engine.start(list(prompt))
    base, ids = [], []
    for i in range(count + horizon - 1):
        a = draw(ids)
        if i < count:
            saved = model["frames"][path["frames"][i]]["decisions"][names.index(source)]
            assert a == dict(saved, algorithm=source)
            assert digests[i] == model["noise_sha256"][i]
        base.append(a)
        ids.append(a["id"])
        if ids[-1] in engine.eos_ids:
            break

    starts, tails = {}, {}
    for target in targets:
        starts[target] = [
            dict(model["frames"][f]["decisions"][names.index(target)], algorithm=target)
            for f in path["frames"]
        ]
    for i in range(count):
        for token in sorted({s[i]["id"] for s in starts.values()} - {ids[i]}):
            history = ids[:i] + [token]
            tail = []
            while len(history) < i + horizon and history[-1] not in engine.eos_ids:
                b = draw(history)
                history.append(b["id"])
                tail.append(b)
            tails[f"{i}.{token}"] = tail
        print(alias, source, i + 1, len(tails), round(monotonic() - started, 1), flush=True)

    for chain in [base, *starts.values(), *tails.values()]:
        for decision in chain:
            for tid, *_ in decision["rows"]:
                if str(tid) not in labels:
                    labels[str(tid)] = engine.piece(tid)
    return dict(
        model=alias,
        source=source,
        horizon=horizon,
        sampling=sampling,
        info=model["info"],
        prompt_ids=list(prompt),
        prompt=report["prompt"],
        seed=seed,
        coupling=report["coupling"],
        key_mode=report["key_mode"],
        labels=labels,
        algorithms=report["algorithms"],
        base=base,
        starts=starts,
        tails=tails,
        noise=[digests[i] for i in range(len(digests))],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--snapshot2", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    lab = Arena(
        {"smol-135m": lambda: Engine(args.snapshot), "smol-360m": lambda: HFEngine(args.snapshot2)}
    )
    report = load_arena()
    args.out.mkdir(parents=True, exist_ok=True)
    for source, targets in [("kgw", ["plain", "gamma", "unigram", "adaptive"]), ("plain", ["kgw"])]:
        for m in report["models"]:
            file = args.out / (m["id"] + "-" + source + ".json.gz")
            if file.exists():
                continue
            data = build(report, lab, m, source, targets, 32)
            file.write_bytes(gzip.compress(_json(data).encode(), mtime=0))


if __name__ == "__main__":
    main()
