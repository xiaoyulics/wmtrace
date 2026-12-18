"""Panel estimates integrating the switch draw, conditional on each cell's other fields."""

from __future__ import annotations

import math
from hashlib import sha256

from .atlas import atlas_curve, cell, make_atlas, missing, with_paths
from .curves import _draw_counts, _quantile
from .study import SCHEMA, validate_plan


def _cells(study, filters, target, reference, bank):
    """Group records once, retaining the original indices for bank lookup and replay."""
    groups = {}
    trials = study["trials"]
    for i, trial in enumerate(trials):
        if any(trial[k] != v for k, v in filters.items()):
            continue
        slots = groups.setdefault(cell(trial), {})
        if trial["target"] in slots:
            raise ValueError("a target appears twice in a study cell")
        slots[trial["target"]] = i

    for slots in groups.values():
        if target not in slots or (reference is not None and reference not in slots):
            raise ValueError("missing a requested algorithm in a study cell")
        # Building one tiny panel per cell avoids scanning the entire recording
        # at every iteration. Restore global IDs before matching the fingerprint.
        indices = list(slots.values())
        local = dict(plan=study["plan"], trials=[trials[i] for i in indices])
        atlas = make_atlas(local, indices.index(slots[target]))
        for arm, item in atlas["recordings"].items():
            item["index"] = slots[arm]
        for path in atlas["paths"].values():
            origin = path["origin"]
            origin["trial"] = indices[origin["trial"]]
        atlas = with_paths(atlas, bank)
        needed = missing(atlas)
        if needed:
            raise ValueError(
                f"incomplete atlas coverage at trial {slots[target]}: "
                f"missing {len(needed)} first-token continuations. "
                "Expand this cell or restrict the panel with explicit filters."
            )
        yield slots, atlas


def _ratio(numer, denom):
    return numer / denom if denom else None


def _contrast(values):
    if any(v is None for v in values):
        return None
    return values[0] if len(values) == 1 else values[0] - values[1]


def _summarize(rows, blocks):
    # One row per design cell, even if no continuation reaches this lag.
    numer = [0.0] * blocks
    denom = [0.0] * blocks
    counts = hits = 0
    for index, point in rows:
        numer[index] += point["mismatch_mass"]
        denom[index] += point["paired_mass"]
        if point["observed"] is not None:
            counts += 1
            hits += point["observed"]
    mass, available = math.fsum(numer), math.fsum(denom)
    return dict(
        mismatch_mass=mass,
        paired_mass=available,
        rate=_ratio(mass, available),
        clusters=sum(v > 0 for v in denom),
        observed_n=counts,
        observed_mismatches=hits,
        observed_rate=_ratio(hits, counts),
    ), (numer, denom)


def _interval(block_totals, clusters, draws, reps):
    if not clusters:
        return dict(low=None, high=None, valid_reps=0, status="empty")
    samples = []
    for weights in draws:
        rates = []
        for numer, denom in block_totals:
            x = math.fsum(w * a for w, a in zip(weights, numer))
            y = math.fsum(w * b for w, b in zip(weights, denom))
            rates.append(_ratio(x, y))
        value = _contrast(rates)
        if value is not None:
            samples.append(value)
    result = dict(low=None, high=None, valid_reps=len(samples))
    if clusters == 1:
        return dict(result, status="one_cluster")
    if 10 * len(samples) < 9 * reps:
        return dict(result, status="sparse")
    samples.sort()
    lo, hi = _quantile(samples, 0.025), _quantile(samples, 0.975)
    if hi - lo <= 1e-14:
        return dict(result, status="degenerate")
    result.update(low=lo, high=hi, status="few_clusters" if clusters < 10 else "ok")
    return result


def integrated(
    study,
    bank,
    *,
    target,
    reference=None,
    model=None,
    prompt=None,
    at=None,
    seed=None,
    mode="shared",
    cluster="seed",
    reps=1000,
    random_seed=2026,
):
    """Return one pooled mismatch rate or target-minus-reference contrast per lag.

    Pass a generated or verified study and a compact path bank. Each selected
    cell must cover the first-token support. A cell that needs no additional
    continuation can use its recorded paths alone. Filters are exact and at is
    zero-based. Only the switch draw is integrated. Future fields remain fixed.

    Each rate divides summed mismatch mass by summed paired mass, counting EOS
    as a draw. A contrast uses the same design cells but separate denominators,
    without conditioning on the observed joint survival of the two experiments.
    The recorded analogue, observed, always uses the original shared draws.

    n and indices cover all selected starts. paired_mass is the expected number
    of pairs at this lag. Intervals resample whole seed or prompt blocks with
    the same weights for each lag and arm. See docs/integrated.md.
    """
    if not isinstance(study, dict) or study.get("schema") != SCHEMA:
        raise ValueError("expected a wmtrace.study/1 report")
    if not isinstance(bank, dict):
        raise ValueError("expected a compact path bank")
    plan = validate_plan(study["plan"])
    if target not in plan["targets"]:
        raise ValueError("unknown target")
    if reference is not None and (reference == target or reference not in plan["targets"]):
        raise ValueError("choose a distinct reference target in the study")
    if mode not in ("shared", "maximal", "independent"):
        raise ValueError("mode must be shared, maximal or independent")
    if cluster not in ("seed", "prompt"):
        raise ValueError("cluster must be seed or prompt")
    if type(reps) is not int or reps < 1:
        raise ValueError("reps must be a positive integer")
    if type(random_seed) is not int or not 0 < random_seed < 2**32:
        raise ValueError("random_seed must be a positive uint32")

    axes = dict(model="models", prompt="prompts", at="positions", seed="seeds")
    filters = {}
    for key, value in dict(model=model, prompt=prompt, at=at, seed=seed).items():
        if value is not None:
            kind = int if key in ("at", "seed") else str
            if type(value) is not kind or value not in plan[axes[key]]:
                raise ValueError(f"unknown {key} filter")
            filters[key] = value
    levels = [filters[cluster]] if cluster in filters else plan[axes[cluster]]
    block = {v: j for j, v in enumerate(levels)}
    arms = [target] if reference is None else [target, reference]
    indices = {arm: [] for arm in arms}
    rows = {arm: [[] for _ in range(plan["horizon"])] for arm in arms}
    fingerprints = sha256()
    for slots, atlas in _cells(study, filters, target, reference, bank):
        # Pin the actual continuation IDs in design order, including recorded-only cells.
        from .atlas import path_ids
        from .time import _json

        paths = [path_ids(atlas, i) for i in atlas["initial_ids"]]
        fingerprints.update(_json([slots[target], paths]).encode())
        label = study["trials"][slots[target]][cluster]
        for arm in arms:
            indices[arm].append(slots[arm])
            for point in atlas_curve(atlas, target=arm, mode=mode):
                rows[arm][point["lag"]].append((block[label], point))

    result = []
    for lag in range(plan["horizon"]):
        values, totals = zip(*(_summarize(rows[a][lag], len(block)) for a in arms))
        clusters = min(v["clusters"] for v in values)
        # Regenerate the identical stream to avoid storing a reps × blocks matrix.
        ci = _interval(totals, clusters, _draw_counts(len(block), reps, random_seed), reps)
        point = dict(
            target=target,
            reference=reference,
            lag=lag,
            mode=mode,
            cluster=cluster,
            n=len(indices[target]),
            paths_id=fingerprints.hexdigest(),
            indices=indices[target].copy(),
            reference_indices=indices[reference].copy() if reference is not None else [],
            estimate=_contrast([v["rate"] for v in values]),
            observed=_contrast([v["observed_rate"] for v in values]),
            target_clusters=values[0]["clusters"],
            **values[0],
            **ci,
        )
        point["clusters"] = clusters
        if reference is not None:
            point.update({"reference_" + k: v for k, v in values[1].items()})
        result.append(point)
    return result
