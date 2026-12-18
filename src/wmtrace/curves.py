"""Pointwise cluster bootstrap and drill-down indices for one-step studies.

The generation seed selects a shared random field. Keep all uses of that field
in one block when generalizing over seeds. The prompt option instead conditions
on those fields and resamples complete prompts. See docs/intervals.md.
"""

from __future__ import annotations

import math

from .arena import _draw
from .race import Policy


def _draw_counts(k, reps, state):
    """One stream of xorshift32 block draws shared by all curves and lags."""
    for _ in range(reps):
        counts = [0] * k
        for _ in range(k):
            state ^= (state << 13) & 0xFFFFFFFF
            state ^= state >> 17
            state ^= (state << 5) & 0xFFFFFFFF
            counts[(state * k) >> 32] += 1
        yield counts


def _quantile(ordered, p):
    x = p * (len(ordered) - 1)
    i = int(x)
    return ordered[i] + (x - i) * (ordered[math.ceil(x)] - ordered[i])


def _point(rows, k, counts):
    """A ratio of pooled totals. A block can contribute many pairs or none."""
    numer = [0.0] * k
    denom = [0] * k
    for block, value, _, _ in rows:
        numer[block] += value
        denom[block] += 1
    clusters = k - denom.count(0)
    point = dict(
        estimate=sum(numer) / len(rows) if rows else None,
        low=None,
        high=None,
        n=len(rows),
        clusters=clusters,
        indices=[i for _, _, i, _ in rows],
        reference_indices=[j for _, _, _, j in rows if j is not None],
        valid_reps=0,
    )
    if not rows:
        return dict(point, status="empty")
    samples = []
    for weights in counts:
        total = 0.0
        n = 0
        for c, s, m in zip(weights, numer, denom):
            total += c * s
            n += c * m
        if n:
            samples.append(total / n)
    point["valid_reps"] = len(samples)
    if clusters == 1:
        return dict(point, status="one_cluster")
    if 10 * len(samples) < 9 * len(counts):
        return dict(point, status="sparse")
    samples.sort()
    low, high = _quantile(samples, 0.025), _quantile(samples, 0.975)
    if high - low <= 1e-14:
        return dict(point, status="degenerate")
    point.update(low=low, high=high, status="few_clusters" if clusters < 10 else "ok")
    return point


def _tv(frame):
    a, b = frame["a"], frame["b"]
    if a["rows"] == b["rows"]:
        return 0.0
    policy = Policy(bias=0, **frame["sampling"])
    p, q = (_draw(d["rows"], policy)["probs"] for d in (a, b))
    return min(1.0, 0.5 * math.fsum(abs(p.get(i, 0) - q.get(i, 0)) for i in p.keys() | q.keys()))


def _values(trial, metric):
    values = []
    for frame in trial["steps"]:
        a, b = frame["a"], frame["b"]
        if a is None or b is None:
            break
        values.append(_tv(frame) if metric == "tv" else int(a["id"] != b["id"]))
    if metric == "remaining":
        # A match in the middle of two runs of differences still has a
        # difference ahead. A matching tail at the end has no observed one.
        for i in reversed(range(len(values) - 1)):
            values[i] = max(values[i], values[i + 1])
    return values


def curves(
    study,
    *,
    model=None,
    prompt=None,
    at=None,
    seed=None,
    metric="different",
    conditional=False,
    complete=False,
    cluster="seed",
    reps=1000,
    random_seed=2026,
    reference=None,
):
    """Compute propagation estimates and pointwise 95% percentile intervals.

    Pass a generated or verified study. Select an exact model ID, prompt text,
    zero-based fork position or generation seed. None keeps all levels.

    * different: fraction of observed pairs with unequal token IDs at this lag.
    * tv: mean total variation between the two truncated sampling distributions.
    * remaining: fraction with a mismatch at this lag or later in the observed
      paired suffix, including the current lag. Each trial ends at its own cutoff.

    conditional restricts to trials whose first draw changed. complete requires
    paired draws for the entire window, fixing the cohort within each curve.
    This selects on post-switch outcomes. reference names another target and
    returns matched target-minus-reference differences. Both interventions
    must satisfy all filters, including conditional and complete.

    Each record indexes the contributing entries in study["trials"]. For
    contrasts, reference_indices is in the same order as indices. low and
    high are None when an interval is unavailable. Check status and clusters
    before using a point. No PyTorch or model is required.
    """
    if not isinstance(study, dict) or study.get("schema") != "wmtrace.study/1":
        raise ValueError("expected a wmtrace.study/1 report")
    if metric not in ("different", "remaining", "tv"):
        raise ValueError("metric must be different, tv or remaining")
    if cluster not in ("seed", "prompt"):
        raise ValueError("cluster must be seed or prompt")
    if type(conditional) is not bool:
        raise ValueError("conditional must be a boolean")
    if type(complete) is not bool:
        raise ValueError("complete must be a boolean")
    if type(reps) is not int or reps <= 0:
        raise ValueError("reps must be a positive integer")
    if type(random_seed) is not int or not 0 < random_seed < 2**32:
        raise ValueError("random_seed must be a positive uint32")

    plan = study["plan"]
    targets = plan["targets"]
    if reference is not None and (reference not in targets or len(targets) < 2):
        raise ValueError("a contrast needs a reference target and at least one other target")
    filters = dict(model=model, prompt=prompt, seed=seed, at=at)
    axes = dict(model="models", prompt="prompts", seed="seeds", at="positions")
    for key, value in filters.items():
        kind = int if key in ("seed", "at") else str
        if value is not None and (type(value) is not kind or value not in plan[axes[key]]):
            raise ValueError(f"unknown {key} filter")

    levels = plan[axes[cluster]] if filters[cluster] is None else [filters[cluster]]
    blocks = {value: j for j, value in enumerate(levels)}
    if not levels or len(blocks) != len(levels):
        raise ValueError("expected distinct nonempty cluster levels")
    groups = {target: {} for target in targets}
    for i, trial in enumerate(study["trials"]):
        if any(v is not None and trial[key] != v for key, v in filters.items()):
            continue
        first = trial["steps"][0]
        if conditional and first["a"]["id"] == first["b"]["id"]:
            continue
        cell = tuple(trial[key] for key in axes)
        group = groups[trial["target"]]
        if cell in group:
            raise ValueError("a target appears twice in the same study cell")
        values = _values(trial, metric)
        # Exclude the whole trial, even at +0, before building matched contrasts.
        # A frame with a draw on only one path does not count toward the window.
        if complete and len(values) != plan["horizon"]:
            continue
        group[cell] = i, blocks[trial[cluster]], values

    # Plan order fixes the mapping of bootstrap draws to blocks, including
    # levels that contribute zero after conditioning or early stopping.
    weights = list(_draw_counts(len(levels), reps, random_seed))
    result = []
    for target, group in groups.items():
        if target == reference:
            continue
        by_lag = [[] for _ in range(plan["horizon"])]
        for cell, (i, block, values) in group.items():
            j = None
            if reference is not None:
                other = groups[reference].get(cell)
                if other is None:
                    continue
                j, _, benchmark = other
                # zip truncates to the intersection of the two paired windows.
                values = [x - y for x, y in zip(values, benchmark)]
            for lag, value in enumerate(values):
                by_lag[lag].append((block, value, i, j))
        for lag, rows in enumerate(by_lag):
            point = _point(rows, len(levels), weights)
            result.append(dict(target=target, lag=lag, **point))
    return result
