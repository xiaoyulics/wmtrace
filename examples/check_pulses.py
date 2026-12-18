"""Replay all compressed demo forks and check their links to Arena."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from wmtrace import load_arena, verify_pulse
from wmtrace.pulse_web import ROOT
from wmtrace.race import make_noise


def expand(bank, target, at):
    base, source = bank["base"], bank["source"]
    fields = "model info prompt prompt_ids seed coupling key_mode labels".split()
    report = {k: bank[k] for k in fields}
    first = bank["starts"][target][at]
    if first["id"] == base[at]["id"]:
        tail = base[at + 1 :]
    else:
        tail = bank["tails"][f"{at}.{first['id']}"]
    branch = [first, *tail]
    algs = {d["id"]: d for d in bank["algorithms"]}
    n = min(bank["horizon"], max(len(base) - at, len(branch)))
    steps = [
        dict(
            index=at + i,
            sampling=bank["sampling"],
            a=base[at + i] if at + i < len(base) else None,
            b=branch[i] if i < len(branch) else None,
        )
        for i in range(n)
    ]
    return dict(
        **report,
        schema="wmtrace.pulse/1",
        parent_schema="wmtrace.arena/1",
        at=at,
        horizon=bank["horizon"],
        source=source,
        target=target,
        prefix_ids=[d["id"] for d in base[:at]],
        steps=steps,
        noise_sha256=bank["noise"][at : at + n],
        algorithms=[algs[source], algs[target]],
    )


def check(folder=ROOT, noise=False):
    parent = load_arena()
    names = [d["id"] for d in parent["algorithms"]]
    counts = dict(forks=0, steps=0, decisions=0, changed_at_fork=0, regenerated_fields=0)
    for model in parent["models"]:
        for source in ("kgw", "plain"):
            with gzip.open(folder / f"{model['id']}-{source}.json.gz", "rt") as fh:
                bank = json.load(fh)
            for key in ("sampling", "seed", "prompt", "algorithms", "coupling", "key_mode"):
                assert parent[key] == bank[key]
            for key in ("info", "prompt_ids"):
                assert model[key] == bank[key]
            sid = names.index(source)
            path = model["paths"][sid]
            targets = names[0:1] + names[2:] if source == "kgw" else ["kgw"]
            assert set(targets) == set(bank["starts"])
            for target in targets:
                for at, ref in enumerate(path["frames"]):
                    pulse = expand(bank, target, at)
                    assert pulse["prefix_ids"] == path["ids"][:at]
                    decisions = model["frames"][ref]["decisions"]
                    for lane, alg in (("a", source), ("b", target)):
                        assert pulse["steps"][0][lane] == dict(
                            decisions[names.index(alg)], algorithm=alg
                        )
                    assert bank["noise"][at] == model["noise_sha256"][at]
                    verified = verify_pulse(pulse)
                    counts["forks"] += 1
                    counts["steps"] += verified["steps"]
                    counts["decisions"] += verified["decisions"]
                    first = pulse["steps"][0]
                    counts["changed_at_fork"] += int(first["a"]["id"] != first["b"]["id"])
            if noise:
                for i, digest in enumerate(bank["noise"]):
                    g = make_noise(model["info"]["vocab_size"], bank["seed"], i)
                    assert (
                        hashlib.sha256(g.numpy().astype("<f8", copy=False).tobytes()).hexdigest()
                        == digest
                    )
                    fields = bank["base"][i : i + 1]
                    for chain in bank["starts"].values():
                        fields.extend(chain[i : i + 1])
                    for k, tail in bank["tails"].items():
                        pos = i - int(k.split(".")[0]) - 1
                        if 0 <= pos < len(tail):
                            fields.append(tail[pos])
                    for d in fields:
                        assert all(float(g[t]) == v for t, _, _, v in d["rows"])
                    counts["regenerated_fields"] += 1
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT)
    parser.add_argument("--noise", action="store_true")
    args = parser.parse_args()
    print(json.dumps(check(args.folder, args.noise), indent=2))
