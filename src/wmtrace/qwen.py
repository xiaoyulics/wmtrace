"""Model-free replay and paired seed-block analysis of first-token watermark forks."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import re

from .race import Policy, race
from .time import DEMO_KEY, disagreement

SCHEMA = "wmtrace.qwen/1"
CASE_SCHEMA = "wmtrace.qwen-case/1"
BASE = Policy(bias=0.0, temperature=0.9, top_k=20, top_p=0.95)
ARMS = {
    "kgw": "KGW",
    "unigram": "Unigram",
    "gamma": "Gamma",
    "sweet": "SWEET",
    "delta": "Delta-Reweight",
    "dipmark": "DiPmark",
    "synthid": "SynthID-Text",
}
DISPLAY_NAMES = ARMS
REPLICATES = 1000
BOOT_SEED = 20261218
# Digests apply to the full uncompressed JSONL, including every suffix token and label.
PANELS = {
    "Qwen2.5-0.5B": (
        "qwen-05b.jsonl.gz",
        "8c1acc40b5fd373883fe4ef92e2a6157781ec67e540a9932302803cbc61c3c5c",
        "060db6499f32faf8b98477b0a26969ef7d8b9987",
        284,
    ),
    "Qwen3-1.7B-Base": (
        "qwen-17b.jsonl.gz",
        "46583d65777df3a922b8bffec29ee8fbe083fa3f071757d59646f517d3dac328",
        "ea980cb0a6c2ae4b936e82123acc929f1cec04c1",
        280,
    ),
}
_META = (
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
    "key",
    "field",
)


def panel_digest(hashes):
    """Digest the ordered model recordings, independent of directory and compression."""
    return hashlib.sha256((SCHEMA + ":" + ":".join(hashes)).encode()).hexdigest()


def bundled_paths():
    return [Path(__file__).with_name(info[0]) for info in PANELS.values()]


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _integer(value, low, high):
    return type(value) is int and low <= value <= high


def _gumbel(seed, token):
    """Scalar SplitMix64 at absolute step zero, with a 32/12/20 bit address."""
    mask = (1 << 64) - 1
    x = (((seed << 32) | token) + 0x9E3779B97F4A7C15) & mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    u = ((x ^ (x >> 31)) >> 11) * 2**-53
    return -math.log(-math.log(max(u, 2**-54)))


def _check_first(row, blocked):
    first = row["first"]
    data = json.dumps(first, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    _check(hashlib.sha256(data).hexdigest() == row["first_sha256"], "first draw checksum")
    _check(set(first) == set(row["arms"]), "first supports must match trajectory arms")
    raw, draws, supports, decisions = {}, {}, {}, {}
    for key, rows in first.items():
        _check(1 <= len(rows) <= BASE.top_k, "bad support size")
        if key in ("plain", "kgw", "unigram", "sweet"):
            _check(len(rows) == BASE.top_k, "incomplete top-k")
        if key == "delta":
            _check(len(rows) == 1, "Delta requires a single winner")
        if key == "sweet" and "kgw" in first:
            _check(rows in (first["kgw"], first["plain"]), "inconsistent SWEET gate")
        partial = 0
        for token, score, marked, g in rows:
            _check(
                _integer(token, 0, row["vocab_size"] - 1) and token not in blocked,
                "invalid or blocked candidate",
            )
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
            elif key in ("kgw", "unigram", "sweet"):
                _check(marked in (score, score + 2.0), "unexpected watermark bias")
            elif key == "gamma":
                gain = marked - score
                _check(gain <= math.log(2.0) + 1e-12, "invalid gamma score")
                partial += gain < math.log(2.0) - 1e-12
        _check(partial <= 1, "multiple partial gamma atoms")
        _check(rows == sorted(rows, key=lambda r: (-r[2], r[0])), "support out of order")
        supports[key] = [r[:3] for r in rows]
        decision = race(([i, s, 0, g] for i, _, s, g in rows), BASE)
        _check(decision["winner"] == row["arms"][key][0], f"{key} first winner mismatch")
        decisions[key] = decision
    _check(
        [r[0] for r in first["plain"]] == sorted(raw, key=lambda i: (-raw[i], i))[: BASE.top_k],
        "inconsistent top-k raw scores",
    )
    return supports, decisions


def _check_row(row):
    _check(
        row["schema"] == SCHEMA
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
    blocked = set(row.get("blocked_ids", []))
    if "blocked_ids" in row:
        _check(
            len(blocked) == len(row["blocked_ids"]) == row["masked_ids"]
            and not eos & blocked
            and all(_integer(t, 0, size - 1) for t in blocked),
            "invalid output mask",
        )
    panel = PANELS.get(row["model"])
    if panel and row["revision"] == panel[2]:
        _check(
            row["masked_ids"] == panel[3] and size == 151936 and eos == {151643},
            "unexpected checkpoint mask or EOS",
        )
        # Output mask observed on the pinned Transformers 5.27.1 Katana adapters.
        # The two tokenizers keep different ranges of non-special added tokens.
        last = 151665 if row["model"] == "Qwen2.5-0.5B" else 151669
        pinned = set(range(151644, 151657)) | set(range(last, size))
        _check("blocked_ids" not in row or blocked == pinned, "wrong blocked token IDs")
        blocked = pinned
    names = set(row["arms"])
    _check(
        "plain" in names
        and len(names) > 1
        and all(re.fullmatch("[a-z][a-z0-9_-]{0,63}", key) for key in names),
        "invalid arms",
    )
    by_first = {}
    used = set()
    for ids in row["arms"].values():
        _check(valid(ids) and len(ids) <= n and not blocked.intersection(ids), "invalid trajectory")
        _check(
            not eos.intersection(ids[:-1]) and (len(ids) == n or ids[-1] in eos),
            "invalid EOS termination",
        )
        _check(by_first.setdefault(ids[0], ids) == ids, "different continuation for shared winner")
        used.update(map(str, ids))
    _check(
        set(row["labels"]) == used and all(type(x) is str for x in row["labels"].values()),
        "incomplete or unrelated labels",
    )
    return _check_first(row, blocked)


def _races(row, decisions):
    result = {}
    for name, decision in decisions.items():
        side = []
        for token, raw, marked, g in row["first"][name]:
            p = decision["probs"].get(token, 0.0)
            side.append(
                dict(
                    id=token,
                    label=row["labels"].get(str(token)),
                    raw=raw,
                    score=marked,
                    gumbel=g,
                    prob=p,
                    race=math.log(p) + g if p > 0 else None,
                )
            )
        result[name] = side
    return result


def _key(index, prompt, seed, arm):
    return f"qwen-{index}-{prompt}-{seed}-{arm}"


def _raw(path):
    with gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb") as stream:
        data = stream.read()
    _check(data, f"empty input {path.name}")
    if path.resolve() in [p.resolve() for p in bundled_paths()]:
        expected = next(meta[1] for meta in PANELS.values() if meta[0] == path.resolve().name)
        _check(hashlib.sha256(data).hexdigest() == expected, "bundled Qwen panel checksum mismatch")
    return data


def _load(paths, *, races=None, target=None):
    models, prompts = {}, {}
    horizon = methods = selected = None
    for source in bundled_paths() if paths is None else paths:
        path = Path(source)
        for count, line in enumerate(_raw(path).splitlines(keepends=True), 1):
            try:
                row = json.loads(line)
                supports, decisions = _check_row(row)
                if horizon is None:
                    horizon = row["horizon"]
                    methods = set(row["arms"]) - {"plain"}
                _check(
                    horizon == row["horizon"] and methods == set(row["arms"]) - {"plain"},
                    "mixed horizons or method sets",
                )
                i, seed = row["prompt_index"], row["seed"]
                _check(prompts.setdefault(i, row["prompt"]) == row["prompt"], "different prompts")
                meta = {k: row[k] for k in _META}
                if "plugins" in row:
                    plugins = row["plugins"]
                    _check(
                        type(plugins) is dict
                        and set(plugins) == methods - set(ARMS)
                        and all(
                            type(v) is dict
                            and type(v.get("name")) is str
                            and type(v.get("params")) is dict
                            and (
                                v.get("source_sha256") is None
                                or re.fullmatch("[0-9a-f]{64}", v["source_sha256"])
                            )
                            for v in plugins.values()
                        ),
                        "invalid plugin registry",
                    )
                    json.dumps(plugins, allow_nan=False)
                    meta["plugins"] = plugins
                entry = models.get(row["model"])
                if entry is None:
                    entry = dict(
                        index=len(models),
                        meta=meta,
                        cells={},
                        labels={},
                        inputs={},
                        mask=row.get("blocked_ids"),
                        digest=hashlib.sha256(),
                    )
                    models[row["model"]] = entry
                _check(
                    meta == entry["meta"] and row.get("blocked_ids") == entry["mask"],
                    "mixed model metadata",
                )
                inputs = (row["prompt_ids"], supports)
                _check(
                    entry["inputs"].setdefault(i, inputs) == inputs, "different prefix or logits"
                )
                for token, label in row["labels"].items():
                    _check(entry["labels"].setdefault(token, label) == label, "conflicting labels")
                cells = entry["cells"]
                _check((i, seed) not in cells, "duplicate cell")
                cells[i, seed] = row["arms"]
                entry["digest"].update(line)
                if target == (entry["index"], i, seed):
                    selected = (row, decisions)
                if races is not None:
                    sides = _races(row, decisions)
                    for arm in methods:
                        races[_key(entry["index"], i, seed, arm)] = dict(
                            a=sides["plain"], b=sides[arm]
                        )
            except (
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                IndexError,
                OverflowError,
            ) as exc:
                raise ValueError(f"{path.name} line {count}: {exc}") from exc
    _check(models and sorted(prompts) == list(range(len(prompts))), "missing prompt index")
    seeds = sorted({s for entry in models.values() for _, s in entry["cells"]})
    _check(seeds == list(range(1, len(seeds) + 1)), "nonconsecutive seed axis")
    plugins = next(iter(models.values()))["meta"].get("plugins")
    for entry in models.values():
        _check(entry["meta"].get("plugins") == plugins, "mixed plugins across models")
        _check(
            len(entry["cells"]) == len(prompts) * len(seeds),
            "incomplete model × prompt × seed grid",
        )
    if paths is None:
        _check(
            list(models) == list(PANELS)
            and len(prompts) == 24
            and len(seeds) == 64
            and horizon == 48
            and methods == set(ARMS),
            "incomplete bundled panel",
        )
    names = [k for k in DISPLAY_NAMES if k in methods] + sorted(methods - set(DISPLAY_NAMES))
    return (
        list(models.values()),
        [prompts[i] for i in range(len(prompts))],
        seeds,
        horizon,
        names,
        selected,
    )


def evidence(case_id, paths=None, *, expected_panel=None):
    """Return original retained candidate rows, normalized laws and exact shared-noise risk."""
    match = re.fullmatch(
        r"qwen-(0|[1-9]\d*)-(0|[1-9]\d*)-([1-9]\d*)-([a-z][a-z0-9_-]{0,63})",
        case_id if type(case_id) is str else "",
    )
    _check(match, "invalid Qwen case ID")
    m, i, seed = map(int, match.groups()[:3])
    arm = match.group(4)
    if paths is None:
        _check(m < len(PANELS) and i < 24 and 1 <= seed <= 64, "unknown Qwen cell")
        data = _raw(bundled_paths()[m])
        row = json.loads(data.splitlines()[64 * i + seed - 1])
        _check((row["prompt_index"], row["seed"]) == (i, seed), "incorrect bundled index")
        _, decisions = _check_row(row)
    else:
        models, *_, selected = _load(paths, target=(m, i, seed))
        if expected_panel is not None:
            digest = panel_digest(entry["digest"].hexdigest() for entry in models)
            _check(expected_panel == digest, "panel_id mismatch. Reopen the recording")
        _check(selected is not None, "unknown Qwen cell")
        row, decisions = selected
    _check(arm != "plain" and arm in decisions, "unknown watermark arm")
    sides = _races(row, decisions)
    risk = disagreement(decisions["plain"]["probs"], decisions[arm]["probs"])
    for d in decisions.values():
        d["probs"] = {str(k): v for k, v in d["probs"].items()}
        del d["green_mass"]  # retained processed logits do not encode greenlist membership
    return dict(
        schema="wmtrace.qwen-evidence/1",
        id=case_id,
        arm=arm,
        record=row,
        decisions=decisions,
        switch_probability=risk,
        race=dict(a=sides["plain"], b=sides[arm]),
    )


def _summary(cells, arm):
    first = resplit = 0
    for paths in cells.values():
        a, b = paths["plain"], paths[arm]
        if a[0] == b[0]:
            continue
        first += 1
        matched = False
        for x, y in zip(a, b):
            if x == y:
                matched = True
            elif matched:
                resplit += 1
                break
    return dict(first_changed=first, resplit=resplit)


def verify(paths=None):
    """Replay the first choice for every arm. Suffix checks do not re-run the models."""
    models, prompts, seeds, horizon, names, _ = _load(paths)
    result = []
    digests = {}
    for model in models:
        meta, cells = model["meta"], model["cells"]
        digests[meta["model"]] = model["digest"].hexdigest()
        result.append(
            dict(
                model=meta["model"],
                revision=meta["revision"],
                **({"plugins": meta["plugins"]} if "plugins" in meta else {}),
                index=model["index"],
                cells=len(cells),
                arms={arm: _summary(cells, arm) for arm in names},
            )
        )
    rows = len(models) * len(prompts) * len(seeds)
    return dict(
        verified=True,
        bundled=paths is None,
        models=result,
        sha256=digests,
        prompts=len(prompts),
        seeds=len(seeds),
        horizon=horizon,
        rows=rows,
        pairs=rows * len(names),
        first_decisions=rows * (len(names) + 1),
        scope="First-token decisions replayed. Suffix IDs checked for shared winners and EOS. No model logits recomputed.",
    )


def _percentile(samples, p):
    x = p * (len(samples) - 1)
    i = int(x)
    return samples[i] + (x - i) * (samples[math.ceil(x)] - samples[i])


def _interval(blocks, draws):
    if sum(n > 0 for _, n in blocks) < 2:
        return None, None
    estimates = []
    for sample in draws:
        changes = paired = 0
        for index in sample:
            x, n = blocks[index]
            changes += x
            paired += n
        if paired:
            estimates.append(changes / paired)
    if not estimates:
        return None, None
    estimates.sort()
    return _percentile(estimates, 0.025), _percentile(estimates, 0.975)


def _bootstrap_draws(seeds):
    rng = random.Random(BOOT_SEED)
    return [[rng.randrange(len(seeds)) for _ in seeds] for _ in range(REPLICATES)]


def _arm(name, model, prompts, seeds, horizon, draws, views):
    ids = [[] for _ in range(horizon)]
    counts = [[[0, 0] for _ in seeds] for _ in range(horizon)]
    contrasts = [[[0, 0] for _ in seeds] for _ in range(horizon)]

    def pieces(tokens):
        return [model["labels"][str(t)] for t in tokens]

    for (i, seed), paths in sorted(model["cells"].items()):
        a, b = paths["plain"], paths[name]
        key = _key(model["index"], i, seed, name)
        views.append(
            dict(
                schema=CASE_SCHEMA,
                id=key,
                lab="Watermark Lab",
                unit="token",
                title=f"Prompt {i + 1} · Seed {seed}",
                description="Watermark only the first completion token. Resume plain decoding at +1.",
                model=model["meta"]["model"],
                seed=seed,
                prefix=prompts[i],
                at=0,
                intervention=DISPLAY_NAMES.get(name, name),
                a=pieces(a),
                b=pieces(b),
                a_ids=a.copy(),
                b_ids=b.copy(),
            )
        )
        reference = paths.get("kgw", ())
        for lag, (x, y) in enumerate(zip(a, b)):
            ids[lag].append(key)
            block = counts[lag][seed - 1]
            block[0] += x != y
            block[1] += 1
            if lag < len(reference):
                contrast = contrasts[lag][seed - 1]
                contrast[0] += (x != y) - (x != reference[lag])
                contrast[1] += 1
    curve = []
    for lag, blocks in enumerate(counts):
        changed = sum(x for x, _ in blocks)
        n = len(ids[lag])
        lo, hi = _interval(blocks, draws)
        vs_kgw = None
        if "kgw" in next(iter(model["cells"].values())):
            pairs = contrasts[lag]
            common = sum(k for _, k in pairs)
            delta = sum(x for x, _ in pairs) / common if common else None
            low, high = _interval(pairs, draws)
            vs_kgw = dict(n=common, delta=delta, lo=low, hi=high)
        curve.append(
            dict(
                lag=lag,
                n=n,
                changed=changed,
                rate=changed / n if n else None,
                lo=lo,
                hi=hi,
                ids=ids[lag],
                vs_kgw=vs_kgw,
            )
        )
    return dict(_summary(model["cells"], name), curve=curve)


def analyze(paths=None):
    """Pointwise percentile intervals. A bootstrap block keeps a seed's prompts together.

    Each treatment is compared with plain on paired survivors. A signed contrast
    with KGW includes just the cells where all three paths reached the lag.
    """
    races = {}
    models, prompts, seeds, horizon, names, _ = _load(paths, races=races)
    draws = _bootstrap_draws(seeds)
    report = dict(
        schema="wmtrace.qwen-report/1",
        panel_id=panel_digest(m["digest"].hexdigest() for m in models),
        bundled=paths is None,
        horizon=horizon,
        prompts=prompts,
        seeds=seeds,
        bootstrap=dict(replicates=REPLICATES, seed=BOOT_SEED, cluster="seed"),
        models=[],
    )
    views = []
    for model in models:
        arms = {name: _arm(name, model, prompts, seeds, horizon, draws, views) for name in names}
        report["models"].append(
            dict(
                model["meta"],
                index=model["index"],
                cells=len(model["cells"]),
                sha256=model["digest"].hexdigest(),
                arms=arms,
            )
        )
    return dict(report=report, views=views, races=races)


def compare(data, model, target, reference, lag):
    """Direct watermark vs watermark mismatch among the two arms' survivors.

    A signed difference of two distances to plain loses cases where both disagree
    with plain and with each other. Retain the five possible equality patterns
    plus cases where the plain output has ended.
    """
    report = data["report"]
    _check(_integer(model, 0, len(report["models"]) - 1), "unknown model index")
    spec = report["models"][model]
    _check(_integer(lag, 0, report["horizon"] - 1), "lag outside study horizon")
    _check(
        target in spec["arms"] and reference in spec["arms"] and target != reference,
        "choose two distinct watermark methods",
    )
    seeds = report["seeds"]
    matched = {
        view["id"]: view["b_ids"] for view in data["views"] if view["model"] == spec["model"]
    }
    blocks = [[0, 0] for _ in seeds]
    categories = dict(
        all_same=0,
        target_only=0,
        reference_only=0,
        both_same=0,
        all_different=0,
        plain_ended_same=0,
        plain_ended_different=0,
    )
    pairs = []
    split = first_changed = 0
    for v in data["views"]:
        if v["model"] != spec["model"] or v["id"].split("-", 4)[-1] != target:
            continue
        other_id = v["id"][: -len(target)] + reference
        b = matched[other_id]
        a, p = v["b_ids"], v["a_ids"]
        first_changed += a[0] != b[0]
        if lag >= min(len(a), len(b)):
            continue
        split += a[0] != b[0]
        different = a[lag] != b[lag]
        if lag >= len(p):
            kind = "plain_ended_different" if different else "plain_ended_same"
        elif not different:
            kind = "all_same" if p[lag] == a[lag] else "both_same"
        elif a[lag] == p[lag]:
            kind = "reference_only"
        elif b[lag] == p[lag]:
            kind = "target_only"
        else:
            kind = "all_different"
        categories[kind] += 1
        block = blocks[v["seed"] - 1]
        block[0] += different
        block[1] += 1
        pairs.append(
            dict(
                id=v["id"],
                reference_id=other_id,
                different=different,
                pattern=kind,
                fragment=f"#case={v['id']}&lag={lag}&against={reference}",
            )
        )
    n = len(pairs)
    changed = sum(x for x, _ in blocks)
    lo, hi = _interval(blocks, _bootstrap_draws(seeds))
    return dict(
        model=spec["model"],
        target=target,
        reference=reference,
        lag=lag,
        cells=spec["cells"],
        first_changed=first_changed,
        n=n,
        changed=changed,
        rate=changed / n if n else None,
        lo=lo,
        hi=hi,
        bootstrap=report["bootstrap"],
        surviving_first_splits=split,
        mismatch_given_first_split=changed / split if split else None,
        patterns=categories,
        contributors=pairs,
    )
