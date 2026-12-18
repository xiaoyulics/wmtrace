"""Audit matched first-token probes and compute pointwise seed-block intervals."""

from __future__ import annotations

from dataclasses import replace
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import re

from wmtrace.race import race
from wmtrace.time import DEMO_KEY

from .catalog import SCHEMA as CASE_SCHEMA, validate_case
from .sampling import BASE

ARMS = {
    "kgw": "KGW",
    "unigram": "Unigram",
    "gamma": "Gamma",
    "warm": "Temperature 1.5",
    "cool": "Temperature 0.4",
    "greedy": "Top-k 1",
    "nucleus": "Top-p 0.6",
}
POLICIES = {
    "warm": replace(BASE, temperature=1.5),
    "cool": replace(BASE, temperature=0.4),
    "greedy": replace(BASE, top_k=1),
    "nucleus": replace(BASE, top_p=0.6),
}
REPLICATES = 1000
BOOT_SEED = 20261218


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _integer(value, low, high):
    return type(value) is int and low <= value <= high


def _gumbel(seed, token):
    """Independent scalar implementation of the SplitMix64 field at offset zero."""
    mask = (1 << 64) - 1
    x = (((seed << 32) | token) + 0x9E3779B97F4A7C15) & mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    u = ((x ^ (x >> 31)) >> 11) * 2**-53
    return -math.log(-math.log(max(u, 2**-54)))


def _check_first(row):
    first = row["first"]
    data = json.dumps(first, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    _check(hashlib.sha256(data).hexdigest() == row["first_sha256"], "first draw checksum")
    _check(set(first) == {"plain", "kgw", "unigram", "gamma"}, "missing first support")
    raw, draws, supports = {}, {}, {}
    for key, rows in first.items():
        _check(1 <= len(rows) <= 20 and (len(rows) == 20 or key == "gamma"), "bad support size")
        for token, score, marked, g in rows:
            _check(_integer(token, 0, row["vocab_size"] - 1), "invalid candidate ID")
            _check(
                all(type(x) in (float, int) and math.isfinite(x) for x in (score, marked, g)),
                "invalid candidate value",
            )
            _check(raw.setdefault(token, score) == score, "raw score mismatch")
            _check(
                draws.setdefault(token, g) == g and abs(g - _gumbel(row["seed"], token)) < 1e-12,
                "first draw field mismatch",
            )
            if key == "plain":
                _check(score == marked, "nonidentity plain transform")
            elif key != "gamma":
                _check(marked in (score, score + 2.0), "unexpected watermark bias")
            else:
                _check(marked <= score + math.log(2.0) + 1e-12, "invalid gamma score")
        _check(rows == sorted(rows, key=lambda r: (-r[2], r[0])), "support out of order")
        supports[key] = [r[:3] for r in rows]
    _check(
        [r[0] for r in first["plain"]] == sorted(raw, key=lambda i: (-raw[i], i))[:20],
        "inconsistent top-20 raw scores",
    )
    for name, ids in row["arms"].items():
        rows = first.get(name, first["plain"])
        decision = race(([i, score, 0, g] for i, _, score, g in rows), POLICIES.get(name, BASE))
        _check(decision["winner"] == ids[0], f"{name} first winner mismatch")
    return supports


def _check_row(row):
    _check(
        row["schema"] == "elsewhen.scale/1"
        and row["field"] == "splitmix64-32-12-20-v1"
        and row["key"] == DEMO_KEY,
        "unexpected design",
    )
    _check(
        all(
            type(row[k]) is str and row[k].strip()
            for k in (
                "model",
                "revision",
                "prompt",
                "device",
                "dtype",
                "torch",
                "transformers",
                "numpy",
            )
        ),
        "missing model, revision, prompt or environment",
    )
    n, size = row["horizon"], row["vocab_size"]
    _check(_integer(n, 1, 4096) and _integer(size, 20, 2**20), "invalid horizon or vocabulary")
    _check(
        re.fullmatch("[a-f0-9]{64}", row["config_sha256"])
        and _integer(row["batch"], 1, 2**53 - 1)
        and _integer(row["masked_ids"], 0, size - 20),
        "invalid configuration, batch size or masking",
    )
    _check(
        _integer(row["seed"], 1, 2**32 - 1) and _integer(row["prompt_index"], 0, 2**53 - 1),
        "invalid seed or prompt index",
    )

    def valid(ids):
        return type(ids) is list and ids and all(_integer(t, 0, size - 1) for t in ids)

    _check(valid(row["eos_ids"]) and valid(row["prompt_ids"]), "invalid EOS or prompt IDs")
    eos = set(row["eos_ids"])
    _check(set(row["arms"]) == {"plain", *ARMS}, "missing or unexpected arms")
    by_first = {}
    used = set()
    for ids in row["arms"].values():
        _check(valid(ids) and len(ids) <= n, "invalid trajectory")
        _check(
            not eos.intersection(ids[:-1]) and (len(ids) == n or ids[-1] in eos),
            "invalid EOS termination",
        )
        _check(by_first.setdefault(ids[0], ids) == ids, "different continuation for shared winner")
        used.update(map(str, ids))
    _check(
        set(row["labels"]) == used and all(type(x) is str for x in row["labels"].values()),
        "incomplete labels",
    )
    return _check_first(row)


def _load(paths):
    models, prompts = {}, {}
    horizon = None
    for source in paths:
        path = Path(source)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            count = 0
            for count, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                    supports = _check_row(row)
                    if horizon is None:
                        horizon = row["horizon"]
                    _check(row["horizon"] == horizon, "mixed horizons")
                    index, seed = row["prompt_index"], row["seed"]
                    _check(
                        prompts.setdefault(index, row["prompt"]) == row["prompt"],
                        "different prompts",
                    )
                    meta = {
                        k: row[k]
                        for k in (
                            "model",
                            "revision",
                            "config_sha256",
                            "device",
                            "dtype",
                            "batch",
                            "torch",
                            "transformers",
                            "numpy",
                            "vocab_size",
                            "masked_ids",
                            "eos_ids",
                        )
                    }
                    entry = models.setdefault(
                        row["model"], dict(meta=meta, cells={}, labels={}, inputs={})
                    )
                    _check(meta == entry["meta"], "mixed model metadata")
                    inputs = (row["prompt_ids"], supports)
                    _check(
                        entry["inputs"].setdefault(index, inputs) == inputs,
                        "different prefix or logits",
                    )
                    for token, label in row["labels"].items():
                        _check(
                            entry["labels"].setdefault(token, label) == label, "conflicting labels"
                        )
                    cells = entry["cells"]
                    _check((index, seed) not in cells, "duplicate cell")
                    cells[index, seed] = row["arms"]
                except (
                    ValueError,
                    KeyError,
                    TypeError,
                    AttributeError,
                    IndexError,
                    OverflowError,
                ) as exc:
                    raise ValueError(f"{path.name} line {count}: {exc}") from exc
            _check(count, f"empty input {path.name}")
    _check(models and sorted(prompts) == list(range(len(prompts))), "missing prompt index")
    seeds = sorted({s for entry in models.values() for _, s in entry["cells"]})
    _check(seeds == list(range(1, len(seeds) + 1)), "nonconsecutive seed axis")
    for entry in models.values():
        _check(
            len(entry["cells"]) == len(prompts) * len(seeds),
            "incomplete model × prompt × seed grid",
        )
    return models, [prompts[i] for i in range(len(prompts))], seeds, horizon


def _percentile(sorted_values, p):
    location = p * (len(sorted_values) - 1)
    i = int(location)
    return sorted_values[i] + (location - i) * (
        sorted_values[math.ceil(location)] - sorted_values[i]
    )


def _interval(counts, draws):
    if sum(n > 0 for _, n in counts) < 2:
        return None, None
    estimates = []
    for sample in draws:
        changed = paired = 0
        for j in sample:
            x, n = counts[j]
            changed += x
            paired += n
        if paired:
            estimates.append(changed / paired)
    estimates.sort()
    if not estimates:
        return None, None
    return _percentile(estimates, 0.025), _percentile(estimates, 0.975)


def _arm(name, model, views, prompts, seeds, horizon, draws):
    ids = [[] for _ in range(horizon)]
    counts = [[[0, 0] for _ in seeds] for _ in range(horizon)]
    first_changed = resplit = 0
    lab = "Sampling Lab" if name in POLICIES else "Watermark Lab"

    def pieces(tokens):
        return [model["labels"][str(t)] for t in tokens]

    for (i, seed), arms in sorted(model["cells"].items()):
        a, b = arms["plain"], arms[name]
        key = f"scale-{model['index']}-{i}-{seed}-{name}"
        view = dict(
            schema=CASE_SCHEMA,
            id=key,
            lab=lab,
            title=f"Prompt {i + 1} · Seed {seed}",
            description="Change only the first completion token’s policy. Resume the original decoder at +1.",
            model=model["meta"]["model"],
            seed=seed,
            prefix=prompts[i],
            intervention=ARMS[name],
            at=0,
            unit="token",
            a=pieces(a),
            b=pieces(b),
            a_ids=a.copy(),
            b_ids=b.copy(),
        )
        views.append(validate_case(view))
        first_changed += a[0] != b[0]
        matched = split = False
        for lag, (x, y) in enumerate(zip(a, b)):
            ids[lag].append(key)
            count = counts[lag][seed - 1]
            count[0] += x != y
            count[1] += 1
            split |= matched and x != y
            matched |= x == y
        resplit += a[0] != b[0] and split
    curve = []
    for lag, blocks in enumerate(counts):
        changed = sum(x for x, _ in blocks)
        n = len(ids[lag])
        lo, hi = _interval(blocks, draws)
        curve.append(
            dict(
                lag=lag,
                n=n,
                changed=changed,
                rate=changed / n if n else None,
                lo=lo,
                hi=hi,
                ids=ids[lag],
            )
        )
    return dict(first_changed=first_changed, resplit=resplit, curve=curve)


def analyze(paths):
    """Read one or more JSONL files. Model indices follow first appearance in paths."""
    models, prompts, seeds, horizon = _load(paths)
    rng = random.Random(BOOT_SEED)
    draws = [[rng.randrange(len(seeds)) for _ in seeds] for _ in range(REPLICATES)]
    report = dict(
        schema="elsewhen.scale-report/1",
        horizon=horizon,
        prompts=prompts,
        seeds=seeds,
        bootstrap=dict(replicates=REPLICATES, seed=BOOT_SEED, cluster="seed"),
        models=[],
    )
    views = []
    for index, model in enumerate(models.values()):
        model["index"] = index
        arms = {name: _arm(name, model, views, prompts, seeds, horizon, draws) for name in ARMS}
        report["models"].append(
            dict(model["meta"], index=index, cells=len(model["cells"]), arms=arms)
        )
    return dict(report=report, views=views)
