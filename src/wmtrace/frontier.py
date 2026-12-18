"""Contextual entropy maximization on supplied finite supports, in natural units.

Independent implementation of Gao, Li et al. (arXiv:2612.22262v1), §3.1.
See docs/frontier.md for the constraints, endpoints, and interpretation.
"""

from __future__ import annotations

import math


def _number(x, label):
    if type(x) in (int, float):
        try:
            if math.isfinite(x):
                return float(x)
        except OverflowError:
            pass
    raise ValueError(f"{label} must be a finite number")


def _array(x, label):
    if not isinstance(x, (list, tuple)) or not x:
        raise ValueError(f"expected nonempty {label} list")
    return x


def _weights(values):
    w = [_number(v, "weight") for v in values]
    if min(w) <= 0:
        raise ValueError("context weights must be positive")
    scale = max(w)
    relative = [v / scale for v in w]
    total = math.fsum(relative)
    weights = [v / total for v in relative]
    if not min(weights):
        raise ValueError("context weight range exceeds numerical precision")
    return weights


def _softmax(logits):
    peak = max(logits)
    mass = [math.exp(x - peak) for x in logits]
    total = math.fsum(mass)
    return [x / total for x in mass]


def _kl_atom(x, p):
    # x log(x/p) - x + p. Avoid cancellation near equality and overflow
    # when a positive reference mass is subnormal.
    if not x:
        return p
    if 0.5 * p < x < 2.0 * p:
        z = (x - p) / p
        if abs(z) < 1e-4:
            return p * z * z * (0.5 + z * (-1 / 6 + z * (1 / 12 - z / 20)))
        return p * ((1 + z) * math.log1p(z) - z)
    return x * (math.log(x) - math.log(p)) - x + p


def _average(policies, weights, values):
    return math.fsum(
        w * math.fsum(x * y for x, y in zip(q, row)) for w, q, row in zip(weights, policies, values)
    )


def solve_frontier(contexts, budget, floor=None):
    """Maximize mean entropy subject to mean KL(q||p) <= budget and reward >= floor.

    A context supplies positive probabilities 'p', optional per-action 'reward'
    (default zero) and optional 'weight' (default one). Context weights are
    normalized. Supports can have different sizes. Values use natural logs.
    Raise ValueError on infeasibility or invalid input.
    """
    budget = _number(budget, "budget")
    if budget < 0:
        raise ValueError("budget must be nonnegative")
    if floor is not None:
        floor = _number(floor, "floor")
    priors, rewards, weights = [], [], []
    for c in _array(contexts, "contexts"):
        if not isinstance(c, dict):
            raise ValueError("expected a context dictionary")
        p = [_number(x, "probability") for x in _array(c.get("p"), "p")]
        if min(p) <= 0 or max(p) > 1 or abs(math.fsum(p) - 1) > 1e-12:
            raise ValueError("p must be positive and sum to one")
        total = math.fsum(p)
        priors.append([v / total for v in p])
        r = _array(c.get("reward", [0.0] * len(p)), "reward")
        if len(r) != len(p):
            raise ValueError("reward must match p")
        rewards.append([_number(x, "reward") for x in r])
        weights.append(c.get("weight", 1))
    weights = _weights(weights)
    logs = [[math.log(v) for v in p] for p in priors]
    peaks = [max(row) for row in rewards]
    maximum = math.fsum(w * y for w, y in zip(weights, peaks))
    if floor is not None and floor > maximum:
        raise ValueError("infeasible reward floor exceeds maximum")
    # Shifting each context by a constant does not change any policy.
    # A common scale keeps one multiplier for the entire population.
    scale = max(top - min(row) for top, row in zip(peaks, rewards))
    if not math.isfinite(scale):
        raise ValueError("rescale rewards to a finite range")
    forced = floor == maximum and scale > 0
    scale = scale or 1.0
    gaps = [[(top - y) / scale for y in r] for top, r in zip(peaks, rewards)]

    # Test small floors directly. Near the reward maximum compare deficits to
    # avoid large common offsets in the scalar search.
    def feasible(q):
        if floor is None:
            return True
        if maximum - floor <= 0.5 * scale:
            return _average(q, weights, gaps) <= (maximum - floor) / scale
        return _average(q, weights, rewards) >= floor

    def policy(theta):
        base = [[theta * x for x in logp] for logp in logs]
        if forced:
            return [
                _softmax([a if y == top else -math.inf for a, y in zip(b, r)])
                for b, r, top in zip(base, rewards, peaks)
            ], None
        initial = priors if theta == 1 else [_softmax(row) for row in base]
        if feasible(initial):
            return initial, 0.0

        def tilt(t):
            return [_softmax([a - t * g for a, g in zip(b, gap)]) for b, gap in zip(base, gaps)]

        low, high = 0.0, 1.0
        while not feasible(tilt(high)):
            low, high = high, high * 2
            if not math.isfinite(high):
                raise ValueError("cannot bracket multiplier, rescale rewards")
        for _ in range(64):
            mid = low + (high - low) / 2
            if mid == low or mid == high:
                break
            if not feasible(tilt(mid)):
                low = mid
            else:
                high = mid
        return tilt(high), _number(high / scale, "reward multiplier")

    def point(theta):
        policies, mu = policy(theta)
        kl = math.fsum(
            w * math.fsum(_kl_atom(x, y) for x, y in zip(q, p))
            for w, q, p in zip(weights, policies, priors)
        )
        return dict(theta=theta, mu=mu, kl=kl, policies=policies)

    minimum, saturation = point(1.0), point(0.0)
    min_kl = minimum["kl"]
    if budget < min_kl and not math.isclose(budget, min_kl, abs_tol=1e-14, rel_tol=1e-12):
        raise ValueError(f"infeasible KL budget, minimum is {min_kl:.16g} nats")
    if budget >= saturation["kl"] or min_kl >= saturation["kl"]:
        choice, status = saturation, "saturated"
    elif budget <= min_kl or (
        min_kl > 0 and math.isclose(budget, min_kl, abs_tol=1e-14, rel_tol=1e-14)
    ):
        choice, status = minimum, "minimum_kl"
    else:
        # For increasing theta the optimized KL cost is nonincreasing.
        low, high, choice = 0.0, 1.0, minimum
        for _ in range(60):
            mid = low + (high - low) / 2
            if mid == low or mid == high:
                break
            trial = point(mid)
            if trial["kl"] > budget:
                low = mid
            else:
                high, choice = mid, trial
        status = "interior"
    policies = choice["policies"]
    entropy = math.fsum(
        -w * math.fsum(x * math.log(x) for x in q if x) for w, q in zip(weights, policies)
    )
    return dict(
        **choice,
        entropy=entropy,
        reward=_average(policies, weights, rewards),
        status=status,
        min_kl=min_kl,
        saturation_kl=saturation["kl"],
        floor=floor,
        budget=budget,
    )


def bellman_frontier(reference_logits, aligned_logits, extra_budget, *, weights=None):
    """Apply the implicit advantage construction to paired fixed contexts.

    Both arrays must use the same token ordering within each aligned pair.
    Match the aligned model's mean log-ratio reward and allow extra KL above
    its mean KL. This analyzes supplied scores. It does not run a decoder.
    """
    extra_budget = _number(extra_budget, "extra budget")
    if extra_budget < 0:
        raise ValueError("extra budget must be nonnegative")
    refs = _array(reference_logits, "reference contexts")
    aligned = _array(aligned_logits, "aligned contexts")
    weights = [1.0] * len(refs) if weights is None else _array(weights, "weights")
    if not len(refs) == len(aligned) == len(weights):
        raise ValueError("mismatched context counts")
    contexts, laws = [], []
    for ref, alt, w in zip(refs, aligned, weights):
        p, a = [
            _softmax([_number(x, "logit") for x in _array(row, "logits")]) for row in (ref, alt)
        ]
        if len(p) != len(a) or min(p) == 0 or min(a) == 0:
            raise ValueError("paired supports must match and probabilities must not underflow")
        rewards = [math.log(x) - math.log(y) for x, y in zip(a, p)]
        contexts.append(dict(p=p, reward=rewards, weight=w))
        laws.append(a)
    # With r=log(a/p), KL(q||p) = KL(q||a)+E_q[r]. Thus the aligned
    # policy attains the minimum feasible cost at its own expected reward.
    floor = _average(laws, _weights(weights), [c["reward"] for c in contexts])
    return solve_frontier(contexts, max(0, floor) + extra_budget, floor=floor)
