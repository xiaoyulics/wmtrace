"""Leave out each whole seed or prompt block at one propagation point."""

from __future__ import annotations

from fractions import Fraction

from .curves import _values, curves
from .study import SCHEMA


def influence(study, *, target, lag, **options):
    """Return exact block deletions for one absolute rate or matched contrast.

    Use a generated or verified study. The filters and metric have the same
    meaning as in curves(). The cluster argument selects the deletion unit.
    Output has no prompt strings. Both trial IDs and prompt indices are zero-based.
    A positive shift means the estimate increased after dropping the block.
    """
    if not isinstance(study, dict) or study.get("schema") != SCHEMA:
        raise ValueError(f"expected a {SCHEMA} report")
    plan = study["plan"]
    if target not in plan["targets"] or target == options.get("reference"):
        raise ValueError("choose a target from the plan distinct from the reference")
    if type(lag) is not int or not 0 <= lag < plan["horizon"]:
        raise ValueError("lag outside study window")
    allowed = {
        "model",
        "prompt",
        "at",
        "seed",
        "reference",
        "complete",
        "conditional",
        "metric",
        "cluster",
    }
    if options.keys() - allowed:
        raise ValueError("unknown block deletion option")

    # Use the curve engine to select the same paired observations. No interval
    # or bootstrap weights enter the subsequent deletion calculation.
    point = next(
        row
        for row in curves(study, reps=1, **options)
        if row["target"] == target and row["lag"] == lag
    )
    cluster = options.get("cluster", "seed")
    metric = options.get("metric", "different")
    reference = options.get("reference")
    trials = study["trials"]
    prompts = {s: i for i, s in enumerate(plan["prompts"])}
    axis = "seed" if cluster == "seed" else "prompt_index"
    groups = {}
    sums = {}
    for pos, i in enumerate(point["indices"]):
        trial = trials[i]
        key = trial["seed"] if cluster == "seed" else prompts[trial["prompt"]]
        x = _values(trial, metric)[lag]
        if reference is not None:
            j = point["reference_indices"][pos]
            x -= _values(trials[j], metric)[lag]
        if key not in groups:
            groups[key] = {axis: key, "n_removed": 0, "example_trial": i}
            if reference is not None:
                groups[key]["example_reference_trial"] = j
            sums[key] = 0
        groups[key]["n_removed"] += 1
        # Exact summation of the supplied contributions avoids cancellation
        # when a large TV block is subtracted from a nearly equal total.
        sums[key] += Fraction(x)

    n = point["n"]
    total = sum(sums.values(), Fraction(0))
    estimates = []
    for key, row in groups.items():
        remaining = n - row["n_removed"]
        row["n_without"] = remaining
        if remaining:
            without = (total - sums[key]) / remaining
            estimates.append(float(without))
            row.update(estimate_without=float(without), shift=float(without - total / n))
        else:
            row.update(estimate_without=None, shift=None)

    blocks = sorted(groups.values(), key=lambda b: (-abs(b["shift"] or 0), b[axis]))
    return dict(
        target=target,
        reference=reference,
        metric=metric,
        lag=lag,
        cluster=cluster,
        clusters=len(blocks),
        n=n,
        estimate=point["estimate"],
        min_estimate=min(estimates, default=None),
        max_estimate=max(estimates, default=None),
        sign_reversal=any((x < 0 < total or x > 0 > total) for x in estimates),
        status="empty" if not n else "one_cluster" if len(blocks) == 1 else "ok",
        blocks=blocks,
    )
