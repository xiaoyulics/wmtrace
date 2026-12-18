"""Resample the intervention field analytically while holding future fields fixed.

Each distinct initial ID has at most one continuation under the restored source.
This bank is independent of the first-step coupling selected for analysis.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import gzip
import json
import re
import zlib

from .arena import _draw, _check
from .race import Policy, make_noise
from .algorithms import Step, describe
from .pulse import _decision, _digest, verify_pulse
from .time import _json, DEMO_KEY

SCHEMA = "wmtrace.atlas/1"
_HASH = re.compile(r"[a-f0-9]{64}")


def _hash(value):
    return isinstance(value, str) and _HASH.fullmatch(value) is not None


def probabilities(r):
    f = r["steps"][0]
    policy = Policy(bias=0, **f["sampling"])
    return tuple(_draw(f[k]["rows"], policy)["probs"] for k in ("a", "b"))


def cell(r):
    return tuple(r[k] for k in ("model", "prompt", "at", "seed"))


def _recorded(r, side):
    return [f[side] for f in r["steps"] if f[side]]


def make_atlas(study, trial, *, targets=None):
    """Collect all known continuations in this study cell without running a model."""
    trials = study["trials"]
    _check(type(trial) is int and 0 <= trial < len(trials), "unknown trial")
    r = trials[trial]
    names = study["plan"]["targets"] if targets is None else list(targets)
    _check(
        r["target"] in names and set(names) <= set(study["plan"]["targets"]),
        "check requested targets",
    )
    recordings = {}
    tails = {}
    origins = {}
    labels = {}
    hashes = []
    for i, t in enumerate(trials):
        if cell(t) != cell(r):
            continue
        verify_pulse(t)
        if t["target"] in names:
            recordings[t["target"]] = dict(index=i, record=t)
        _check(
            all(k not in labels or labels[k] == v for k, v in t["labels"].items()),
            "inconsistent recording labels",
        )
        labels.update(t["labels"])
        for k in ("a", "b"):
            head, *rows = _recorded(t, k)
            key = str(head["id"])
            _check(tails.setdefault(key, rows) == rows, "nondeterministic restoration")
            # Other targets can supply a valid restored continuation, but only
            # a recording retained in this atlas can prove a trial attribution.
            if t["target"] in names:
                origins.setdefault(key, dict(trial=i, side=k))
        if len(t["noise_sha256"]) > len(hashes):
            hashes = t["noise_sha256"].copy()
    ids = sorted(
        {x for item in recordings.values() for p in probabilities(item["record"]) for x in p}
    )
    return dict(
        schema=SCHEMA,
        recordings=recordings,
        focus=r["target"],
        initial_ids=ids,
        paths={
            str(x): dict(tail=tails[str(x)], origin=origins.get(str(x)))
            for x in ids
            if str(x) in tails
        },
        labels=labels,
        noise_sha256=hashes,
    )


def source(atlas):
    return atlas["recordings"][atlas["focus"]]["record"]


def missing(atlas):
    return [
        x for x in atlas["initial_ids"] if str(x) not in atlas.get("expanded_ids", atlas["paths"])
    ]


def cost(atlas):
    r = source(atlas)
    return (
        (1 + sum(x not in r["info"]["eos_ids"] for x in missing(atlas)) * (r["horizon"] - 1))
        if missing(atlas)
        else 0
    )


def expand_atlas(lab, atlas, *, limit=None):
    """Compute missing suffixes, once per first ID. Never invent an observed switch."""
    r = source(atlas)
    _check("expanded_ids" not in atlas, "use the original atlas for model expansion")
    _check(
        r["key_mode"] == "public-hf-demo" and lab._key == DEMO_KEY,
        "expansion requires the same public recording key",
    )
    name = r["source"]
    _check(
        name in lab.algorithms and r["model"] in lab.models,
        "register the recorded model and source",
    )
    alg = lab.algorithms[name]
    _check(dict(describe(alg), id=name) == r["algorithms"][0], "source fingerprint mismatch")
    info = r["info"]
    engine = lab.model(r["model"])
    for k in (
        "model",
        "revision",
        "config_sha256",
        "weights_sha256",
        "tokenizer_sha256",
        "template_sha256",
        "vocabulary_sha256",
    ):
        if k in info:
            _check(engine.info.get(k) == info[k], "model mismatch: " + k)
    _check(
        engine.vocab_size == info["vocab_size"] and sorted(engine.eos_ids) == info["eos_ids"],
        "vocabulary mismatch",
    )
    prompt = tuple(engine.encode(r["prompt"]))
    _check(list(prompt) == r["prompt_ids"], "prompt mismatch")
    prefix = r["prefix_ids"]
    _check(
        len(prompt) + len(prefix) + r["horizon"] - 1 <= engine.context_limit, "insufficient context"
    )
    policy = Policy(bias=0, **r["steps"][0]["sampling"])
    engine.start(list(prompt))

    def sample(ids):
        j = len(ids)
        g = make_noise(engine.vocab_size, r["seed"], j)
        noise = _digest(g)
        k = j - r["at"]
        if k < len(atlas["noise_sha256"]):
            _check(atlas["noise_sha256"][k] == noise, "noise mismatch")
        else:
            atlas["noise_sha256"].append(noise)
        raw = engine.logits([*prompt, *ids])
        _check(
            getattr(raw, "shape", None) == (engine.vocab_size,),
            "model returned wrong logit dimension",
        )
        step = Step(j, prompt, tuple(ids), lab._key, r["model"])
        return dict(_decision(alg, step, raw, g, policy), algorithm=name)

    _check(sample(prefix) == r["steps"][0]["a"], "source decision mismatch")
    for x in missing(atlas)[:limit]:
        ids = [*prefix, x]
        tail = []
        while len(ids) < len(prefix) + r["horizon"] and ids[-1] not in engine.eos_ids:
            d = sample(ids)
            ids.append(d["id"])
            tail.append(d)
            for tid, *_ in d["rows"]:
                if str(tid) not in atlas["labels"]:
                    atlas["labels"][str(tid)] = engine.piece(tid)
        atlas["paths"][str(x)] = dict(tail=tail, origin=None)
    return atlas


def path_ids(atlas, x):
    if "expanded_ids" in atlas:
        return atlas["expanded_ids"][str(x)]
    return [x] + [d["id"] for d in atlas["paths"][str(x)]["tail"]]


def encode_atlas(atlas):
    return gzip.compress(_json(atlas).encode(), compresslevel=5, mtime=0)


def verify_atlas(atlas, *, check_noise=False):
    """Replay raw evidence, including partial atlases. Compact joins lack suffix rows."""
    try:
        _check(atlas["schema"] == SCHEMA, "unknown atlas format")
        _check(
            "expanded_ids" not in atlas
            and "atlas_sha256" not in atlas
            and "payload_sha256" not in atlas,
            "compact joins cannot serve as raw atlas evidence",
        )
        root = source(atlas)
        p = Policy(bias=0, **root["steps"][0]["sampling"])
        vocab = root["info"]["vocab_size"]
        eos = set(root["info"]["eos_ids"])
        horizon = root["horizon"]
        hashes = atlas["noise_sha256"]
        _check(0 < len(hashes) <= horizon and all(_hash(h) for h in hashes), "noise window differs")
        labels = atlas["labels"]
        observed = [{} for _ in hashes]
        known = set()
        trials = set()
        origins = {}
        for target, item in atlas["recordings"].items():
            index = item["index"]
            _check(
                type(index) is int and index >= 0 and index not in trials, "invalid recording index"
            )
            trials.add(index)
            t = item["record"]
            verify_pulse(t)
            _check(
                all(labels.get(k) == v for k, v in t["labels"].items()), "recording labels changed"
            )
            _check(t["target"] == target and cell(t) == cell(root), "different prefix cell")
            _check(
                all(
                    t[k] == root[k]
                    for k in ("source", "prompt_ids", "prefix_ids", "key_mode", "info", "horizon")
                ),
                "incompatible root",
            )
            _check(t["algorithms"][0] == root["algorithms"][0], "different source")
            _check(t["noise_sha256"] == hashes[: len(t["steps"])], "noise changed")
            _check(t["steps"][0]["sampling"] == root["steps"][0]["sampling"], "sampler changed")
            _check(t["steps"][0]["a"] == root["steps"][0]["a"], "source changed")
            for probs in probabilities(t):
                known.update(probs)
            for k in ("a", "b"):
                d, *tail = _recorded(t, k)
                origins.setdefault(d["id"], set()).add((index, k))
                _check(atlas["paths"][str(d["id"])]["tail"] == tail, "recorded path changed")
                for x, _, _, g in d["rows"]:
                    _check(observed[0].setdefault(x, g) == g, "switch noise mismatch")
        _check(
            sorted(known) == atlas["initial_ids"]
            and all(type(i) is int for i in atlas["initial_ids"]),
            "support changed",
        )
        _check(all(isinstance(labels.get(str(v)), str) for v in known), "missing initial labels")
        count = 0
        for key, s in atlas["paths"].items():
            x = int(key)
            _check(x in known and str(x) == key and len(s["tail"]) < horizon, "invalid path")
            origin = s["origin"]
            if x in origins:
                _check(
                    isinstance(origin, dict)
                    and set(origin) == {"trial", "side"}
                    and type(origin["trial"]) is int
                    and (origin["trial"], origin["side"]) in origins[x],
                    "invalid recorded origin",
                )
            else:
                _check(origin is None, "unproven recorded origin")
            for j, d in enumerate(s["tail"], 1):
                _check(x not in eos and d["algorithm"] == root["source"], "bad restoration")
                rows = d["rows"]
                _check(
                    0 < len(rows) <= p.top_k and len({v[0] for v in rows}) == len(rows), "bad rows"
                )
                _check(rows == sorted(rows, key=lambda v: (-v[2], v[0])), "incorrect top-k order")
                for row in rows:
                    tid, _, _, g = row
                    _check(
                        type(tid) is int
                        and 0 <= tid < vocab
                        and isinstance(labels.get(str(tid)), str)
                        and all(type(y) in (int, float) and math.isfinite(y) for y in row),
                        "bad token",
                    )
                    _check(observed[j].setdefault(tid, g) == g, "noise drift")
                x = d["id"]
                _check(type(x) is int and x == _draw(rows, p)["winner"], "bad continuation")
                count += 1
            _check(x in eos or len(s["tail"]) + 1 == horizon, "truncated continuation")
        if check_noise:
            for j, values in enumerate(observed):
                g = make_noise(vocab, root["seed"], root["at"] + j)
                _check(
                    _digest(g) == hashes[j] and all(float(g[x]) == v for x, v in values.items()),
                    "noise replay failed",
                )
        return dict(
            paths=len(atlas["paths"]),
            decisions=count,
            missing=len(missing(atlas)),
            noise_regenerated=check_noise,
        )
    except (TypeError, IndexError, AttributeError, KeyError, OverflowError) as exc:
        raise ValueError("invalid atlas") from exc


def _read_archive(path):
    raw = Path(path).read_bytes()
    try:
        return json.loads(gzip.decompress(raw))
    except (EOFError, gzip.BadGzipFile, zlib.error) as exc:
        raise ValueError("invalid gzip archive") from exc


def load_atlas(path, *, check_noise=False):
    a = _read_archive(path)
    verify_atlas(a, check_noise=check_noise)
    return a


def _pairs(p, q, mode):
    from .coupling import joint_draw

    if mode == "shared":
        return joint_draw(p, q)
    if mode == "independent":
        return {(i, j): x * y for i, x in p.items() for j, y in q.items() if x * y > 0}
    if mode != "maximal":
        raise ValueError("unknown pairing")
    # Common mass on the diagonal, product coupling of disjoint residuals.
    d = {x: min(p.get(x, 0), q.get(x, 0)) for x in p.keys() | q.keys()}
    pairs = {(x, x): w for x, w in d.items() if w}
    rem = math.fsum(v - d[i] for i, v in p.items())
    if rem > 0:
        for i, x in p.items():
            for j, y in q.items():
                if x > d[i] and y > d[j]:
                    pairs[i, j] = (x - d[i]) * (y - d[j]) / rem
    return pairs


def _range(p, q, paths, k):
    """Sharp bounds over all couplings, only where every path has a draw."""
    buckets = []
    for probs in (p, q):
        b = {}
        for i, v in probs.items():
            if not v:
                continue
            if i not in paths or len(paths[i]) <= k:
                return None
            token = paths[i][k]
            b[token] = b.get(token, 0) + v
        buckets.append(b)
    a, b = buckets
    keys = a.keys() | b.keys()
    lo = math.fsum(abs(a.get(x, 0) - b.get(x, 0)) for x in keys) / 2
    hi = 1 - max(0, max(a.get(x, 0) + b.get(x, 0) for x in keys) - 1)
    return [min(1, lo), min(1, max(hi, lo))]


def window_bounds(atlas, target=None):
    """Optimize one joint law over the entire horizon, stopping at the earlier EOS."""
    from .transport import transport_bounds

    p, q = probabilities(atlas["recordings"][target or atlas["focus"]]["record"])
    _check(not (set(missing(atlas)) & (p.keys() | q.keys())), "complete this support first")
    paths = {i: path_ids(atlas, i) for i in p.keys() | q.keys()}
    costs = {(i, j): sum(x != y for x, y in zip(paths[i], paths[j])) for i in p for j in q}
    return transport_bounds(p, q, costs)


def _law(atlas, target, mode, limits=None):
    if mode in ("minimum", "maximum"):
        result = limits or window_bounds(atlas, target)
        return {
            (i, j): mass
            for i, j, mass in result["minimizer" if mode == "minimum" else "maximizer"]
            if mass
        }
    return _pairs(*probabilities(atlas["recordings"][target]["record"]), mode)


def atlas_curve(atlas, *, target=None, mode="shared", _limits=None):
    """Integrate the switch conditional on the observed prefix and future fields."""
    target = target or atlas["focus"]
    t = atlas["recordings"][target]["record"]
    p, q = probabilities(t)
    law = _law(atlas, target, mode, _limits)
    ids = {int(i): path_ids(atlas, int(i)) for i in atlas.get("expanded_ids", atlas["paths"])}
    points = []
    for k in range(t["horizon"]):
        mismatch = paired = unknown = off = 0.0
        for (i, j), w in law.items():
            x, y = ids.get(i), ids.get(j)
            if not k:
                paired += w
                if i != j:
                    mismatch += w
            elif (x is not None and len(x) <= k) or (y is not None and len(y) <= k):
                continue
            elif x is None or y is None:
                unknown += w
                if i != j:
                    off += w
            else:
                paired += w
                if x[k] != y[k]:
                    mismatch += w
        lower = mismatch / (paired + unknown) if paired + unknown else None
        upper = (mismatch + off) / (paired + off) if paired + off else lower
        paths = ids if k else {x: [x] for x in p.keys() | q.keys()}
        step = t["steps"][k] if k < len(t["steps"]) else None
        observed = (
            int(step["a"]["id"] != step["b"]["id"]) if step and step["a"] and step["b"] else None
        )
        points.append(
            dict(
                lag=k,
                observed=observed,
                paired_mass=min(1, paired),
                mismatch_mass=min(1, mismatch),
                unknown_mass=min(1, unknown),
                estimate=lower if unknown == 0 else None,
                coverage_bounds=[lower, upper],
                coupling_bounds=_range(p, q, paths, k),
            )
        )
    return points


def atlas_bundle(atlas):
    """Small browser payload. Keep full logits and noise in the independent recording."""
    _verify_view(atlas)
    r = source(atlas)
    ids = {x: path_ids(atlas, int(x)) for x in atlas.get("expanded_ids", atlas["paths"])}
    needed = {x for v in ids.values() for x in v} | set(atlas["initial_ids"])
    arms = {}
    for k, entry in atlas["recordings"].items():
        t = entry["record"]
        p, q = probabilities(t)
        modes = {}
        limits = window_bounds(atlas, k)
        for mode in ("shared", "independent", "maximal", "minimum", "maximum"):
            law = _law(atlas, k, mode, limits)
            modes[mode] = dict(
                pairs=[[i, j, v] for (i, j), v in sorted(law.items(), key=lambda x: -x[1])],
                curve=atlas_curve(atlas, target=k, mode=mode, _limits=limits),
            )
        arms[k] = dict(
            index=entry["index"],
            observed=[t["steps"][0][s]["id"] for s in "ab"],
            modes=modes,
            p=p,
            q=q,
        )
    return dict(
        model=r["model"],
        seed=r["seed"],
        at=r["at"],
        prompt=r["prompt"],
        prefix=r["prefix_text"],
        source=r["source"],
        focus=atlas["focus"],
        labels={str(x): atlas["labels"][str(x)] for x in needed},
        arms=arms,
        paths=ids,
        recorded=[int(x) for x, v in atlas["paths"].items() if v["origin"] is not None],
        horizon=r["horizon"],
        paths_id=atlas.get("payload_sha256"),
        sha256=atlas.get("atlas_sha256") or hashlib.sha256(_json(atlas).encode()).hexdigest(),
    )


def summarize(atlas, target, mode="shared"):
    """Expected paired counts and conditionally normalized mismatch rates."""
    c = atlas_curve(atlas, target=target, mode=mode)
    exact = all(not v["unknown_mass"] for v in c)
    return dict(
        target=target,
        mode=mode,
        exact=exact,
        observed_changes=sum(x["observed"] or 0 for x in c),
        observed_paired=sum(x["observed"] is not None for x in c),
        expected_changes=math.fsum(x["mismatch_mass"] for x in c) if exact else None,
        expected_paired=math.fsum(x["paired_mass"] for x in c) if exact else None,
        switch_risk=c[0]["estimate"],
    )


def _bind(atlas):
    return hashlib.sha256(_json(atlas["recordings"]).encode()).hexdigest()


def _payload_hash(group):
    data = {k: v for k, v in group.items() if k != "payload_sha256"}
    return hashlib.sha256(_json(data).encode()).hexdigest()


def _entry(atlas, paths, atlas_hash):
    used = {str(i) for ids in paths.values() for i in ids}
    return dict(
        schema="wmtrace.paths/1",
        cell_sha256=_bind(atlas),
        atlas_sha256=atlas_hash,
        paths=paths,
        labels={k: atlas["labels"][k] for k in used},
    )


def compact(atlas):
    """Store path IDs with a corruption check. Retain the full atlas to audit winners."""
    verify_atlas(atlas)
    _check(not missing(atlas), "incomplete atlas")
    paths = {key: path_ids(atlas, int(key)) for key in atlas["paths"]}
    group = _entry(atlas, paths, hashlib.sha256(_json(atlas).encode()).hexdigest())
    group["payload_sha256"] = _payload_hash(group)
    return group


def _check_group(digest, group):
    """Check the portable table without requiring the study or loading a model."""
    _check(
        isinstance(group, dict)
        and group.get("schema") == "wmtrace.paths/1"
        and _hash(digest)
        and group.get("cell_sha256") == digest,
        "wrong cell recording",
    )
    _check(
        _hash(group.get("atlas_sha256")) and _hash(group.get("payload_sha256")),
        "missing or invalid path digest",
    )
    _check(
        set(group)
        == {"schema", "cell_sha256", "atlas_sha256", "paths", "labels", "payload_sha256"},
        "invalid compact fields",
    )
    seq = group.get("paths")
    labels = group.get("labels")
    _check(isinstance(seq, dict) and seq and isinstance(labels, dict), "invalid compact table")
    used = set()
    for key, ids in seq.items():
        _check(
            isinstance(ids, list)
            and ids
            and all(type(v) is int and v >= 0 for v in ids)
            and str(ids[0]) == key,
            "invalid sequence",
        )
        used.update(str(v) for v in ids)
    _check(
        used == labels.keys() and all(isinstance(v, str) for v in labels.values()),
        "invalid path labels",
    )
    _check(group["payload_sha256"] == _payload_hash(group), "compact payload digest mismatch")


def _check_join(atlas, group):
    r = source(atlas)
    labels = atlas["labels"]
    _check(
        all(k not in labels or labels[k] == v for k, v in group["labels"].items()),
        "recording labels changed",
    )
    seq = group["paths"]
    _check(set(seq) == set(map(str, atlas["initial_ids"])), "wrong support")
    for key, ids in seq.items():
        _check(len(ids) <= r["horizon"], "invalid sequence")
        _check(all(v < r["info"]["vocab_size"] for v in ids), "unknown ID")
        _check(
            not set(ids[:-1]).intersection(r["info"]["eos_ids"])
            and (len(ids) == r["horizon"] or ids[-1] in r["info"]["eos_ids"]),
            "bad stopping condition",
        )
        if key in atlas["paths"]:
            recorded = [int(key)] + [d["id"] for d in atlas["paths"][key]["tail"]]
            _check(ids == recorded, "wrong recorded path")


def _verify_view(atlas):
    """Replay the available decisions, then validate compact IDs separately."""
    if "expanded_ids" not in atlas:
        verify_atlas(atlas)
        return
    raw = {
        k: v
        for k, v in atlas.items()
        if k not in ("expanded_ids", "atlas_sha256", "payload_sha256")
    }
    verify_atlas(raw)
    try:
        entry = _entry(raw, atlas["expanded_ids"], atlas["atlas_sha256"])
        entry["payload_sha256"] = atlas["payload_sha256"]
        _check_group(entry["cell_sha256"], entry)
        _check_join(raw, entry)
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("invalid joined atlas") from exc


def with_paths(atlas, bank):
    """Join compact paths by recording fingerprint, never by trial number alone."""
    _check(isinstance(bank, dict), "expected a compact path bank")
    digest = _bind(atlas)
    if digest not in bank:
        return atlas
    group = bank[digest]
    _check_group(digest, group)
    _check_join(atlas, group)
    return dict(
        atlas,
        expanded_ids={k: v.copy() for k, v in group["paths"].items()},
        labels=dict(atlas["labels"], **group["labels"]),
        atlas_sha256=group["atlas_sha256"],
        payload_sha256=group["payload_sha256"],
    )


def load_bank(path=None):
    """Check compact payloads for corruption. Replay full evidence to verify winner decisions."""
    path = Path(path) if path else Path(__file__).with_name("paths.json.gz")
    bank = _read_archive(path)
    _check(isinstance(bank, dict), "expected a compact path bank")
    for digest, group in bank.items():
        _check_group(digest, group)
    return bank


def render_atlas(items, focus=None, *, design=None):
    """Embed a set of cells in a portable network-disabled English explorer."""
    import base64

    root = Path(__file__).parent
    data = {"cells": items, "focus": focus, "design": design}
    encoded = base64.b64encode(
        gzip.compress(_json(data).encode(), compresslevel=3, mtime=0)
    ).decode()
    return (
        (root / "atlas.html")
        .read_text(encoding="utf-8")
        .replace("__STYLE__", (root / "atlas.css").read_text(encoding="utf-8"))
        .replace("__SCRIPT__", (root / "atlas.js").read_text(encoding="utf-8"))
        .replace("__BANK__", encoded)
    )


def render_bank(study, bank, focus=None):
    seen = set()
    items = []
    for i, t in enumerate(study["trials"]):
        if cell(t) in seen:
            continue
        seen.add(cell(t))
        a = with_paths(make_atlas(study, i), bank)
        if not missing(a):
            items.append(atlas_bundle(a))
    _check(items, "no expanded cells for this study")
    return render_atlas(items, focus, design=study["plan"] if len(items) == len(seen) else None)
