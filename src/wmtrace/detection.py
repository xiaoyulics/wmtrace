"""Idealized detection limits for a known one-token watermark intervention."""

from __future__ import annotations

import math
from fractions import Fraction


def _shared_switch(p, q):
    """Sum off-diagonal mass row by row, avoiding tiny ratios and cancellation.

    In descending p/q order the agreement probability at i is
    p_i q_i / sum_j max(p_j q_i, q_j p_i). Split that sum at i.
    """
    left = sum((p[i] for i in p.keys() - q.keys()), Fraction(0))
    right = Fraction(1)
    result = left
    for i in sorted(p.keys() & q.keys(), key=lambda j: p[j] / q[j], reverse=True):
        left += p[i]
        right -= q[i]
        denom = left * q[i] + right * p[i]
        result += p[i] * (denom - q[i]) / denom
    return float(result)


def _law(masses):
    if type(masses) is not dict or not masses:
        raise ValueError("expected a nonempty token law")
    for token, probability in masses.items():
        if (
            type(token) is not int
            or token < 0
            or type(probability) not in (int, float)
            or not 0 <= probability <= 1
        ):
            raise ValueError("expected nonnegative token IDs and finite probabilities")
    if abs(math.fsum(masses.values()) - 1) > 1e-12:
        raise ValueError("masses must sum to 1")
    weights = {i: Fraction(x) for i, x in masses.items() if x}
    total = sum(weights.values())
    return {i: x / total for i, x in weights.items()}


def detection_limit(plain, marked, *, alpha=0.01, include_rule=False):
    """Optimal randomized power with known post-sampling token laws at one position.

    The same downstream transition applies in both hypotheses. For fresh independent
    future draws, later tokens give no more likelihood information given the winner.
    """
    if type(alpha) not in (int, float) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    p, q = _law(plain), _law(marked)
    ids = p.keys() | q.keys()
    free = q.keys() - p.keys()
    power = zero_cost = sum((q[i] for i in free), Fraction(0))
    budget = Fraction(alpha)
    rule = {i: 1.0 for i in sorted(free)}
    # Coalesce tied ratios before randomization, including ties at zero.
    levels = {}
    for i, x in p.items():
        levels.setdefault(q.get(i, 0) / x, []).append(i)
    for ratio, group in sorted(levels.items(), reverse=True):
        if not budget or not ratio:
            break
        cost = sum(p[i] for i in group)
        used = min(budget, cost)
        power += used * ratio
        budget -= used
        rule.update({i: float(used / cost) for i in sorted(group)})
    tv = sum(abs(p.get(i, 0) - q.get(i, 0)) for i in ids) / 2
    out = dict(
        alpha=alpha,
        fpr=float(Fraction(alpha) - budget),
        power=float(power),
        marked_only_mass=float(zero_cost),
        tv=float(tv),
        balanced_accuracy=float((1 + tv) / 2),
        shared_switch=_shared_switch(p, q),
    )
    if include_rule:
        out["reject_probability"] = rule
    return out


def attribution_limit(laws):
    """Optimal accuracy for guessing one of M methods with a uniform prior."""
    if not isinstance(laws, (list, tuple)) or not laws:
        raise ValueError("provide at least one distribution")
    rows = [_law(row) for row in laws]
    ids = set().union(*rows)
    return float(sum(max(row.get(i, 0) for row in rows) for i in ids) / len(rows))


def summarize_limits(data, *, alpha=0.01):
    """Count every model/prompt once. The conditional laws do not depend on the seed."""
    report = data["report"]
    models = []
    for model in report["models"]:
        index = model["index"]
        keys = list(model["arms"])
        rows = []
        for prompt in range(len(report["prompts"])):
            laws = {}
            for arm in keys:
                key = f"qwen-{index}-{prompt}-{report['seeds'][0]}-{arm}"
                pair = data["races"][key]
                for side, name in (("a", "plain"), ("b", arm)):
                    laws[name] = {r["id"]: r["prob"] for r in pair[side] if r["prob"] > 0}
            results = {k: detection_limit(laws["plain"], laws[k], alpha=alpha) for k in keys}
            attribution = attribution_limit([laws[k] for k in keys])
            rows.append(dict(prompt_index=prompt, attribution=attribution, arms=results))

        def mean(values):
            return math.fsum(values) / len(rows)

        columns = ("power", "fpr", "marked_only_mass", "tv", "balanced_accuracy", "shared_switch")
        aggregate = {
            k: {metric: mean(r["arms"][k][metric] for r in rows) for metric in columns}
            for k in keys
        }
        models.append(
            dict(
                model=model["model"],
                index=index,
                prompts=rows,
                arms=aggregate,
                attribution=mean(r["attribution"] for r in rows),
                chance=1 / len(keys),
            )
        )
    return dict(
        schema="wmtrace.detection-limit/1",
        alpha=alpha,
        models=models,
        scope="Known key, prompt, position and conditional token laws. Randomized level per prompt. Ideal fresh draws. Not a text detector or an empirical false-positive guarantee.",
    )
