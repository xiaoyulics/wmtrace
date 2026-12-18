"""Expected multiplicities of nonbaseline winners across categorical interventions."""

from __future__ import annotations

import math

# A common fixed-point grid keeps inclusion-exclusion accurate even near zero.
# 2**-1074 is the smallest positive binary64. Allow 64 further guard bits.
_GRID = 1 << (1074 + 64)


def _weights(row):
    """Exact proportional integer weights, including for subnormal inputs."""
    if not isinstance(row, dict):
        raise ValueError("each arm must be a token probability dictionary")
    parts = {}
    for token, p in row.items():
        if type(token) is not int or token < 0:
            raise ValueError("expected nonnegative integer token IDs")
        if type(p) not in (int, float) or not 0 <= p <= 1:
            raise ValueError("expected finite probabilities in [0, 1]")
        if p:
            parts[token] = p.as_integer_ratio()
    if abs(math.fsum(row.values()) - 1) > 1e-12:
        raise ValueError("each arm must sum to one")
    # All denominators are powers of two. Scaling each arm preserves its race.
    grid = max(d for _, d in parts.values())
    return {v: n * (grid // d) for v, (n, d) in parts.items()}


def _independent(arms, tokens):
    """Poisson-binomial count at each token, weighted by baseline avoidance."""
    totals = [sum(row.values()) for row in arms]
    result = [0] * (len(arms) - 1)
    for v in tokens:
        counts = [totals[0] - arms[0].get(v, 0)]
        for row, total in zip(arms[1:], totals[1:]):
            p = row.get(v, 0)
            counts.append(0)
            for k in range(len(counts) - 1, 0, -1):
                counts[k] = counts[k] * (total - p) + counts[k - 1] * p
            counts[0] *= total - p
        for k, count in enumerate(counts[1:]):
            result[k] += count
    denominator = math.prod(totals)
    return [count / denominator for count in result]


def _shared(arms, tokens):
    """Sum common-winner events for each subset size, then invert binomial moments."""
    j = len(arms) - 1
    moments = [0] * (j + 1)
    for v in tokens:
        active = [row for row in arms[1:] if v in row]
        baseline = arms[0] if v in arms[0] else None
        rows = active + ([baseline] if baseline else [])
        support = tuple(set().union(*rows))
        # For this candidate v all likelihood ratios have one integer denominator.
        scale = math.prod(row[v] for row in rows)
        ratios = []
        for row in rows:
            multiplier = scale // row[v]
            ratios.append([row.get(u, 0) * multiplier for u in support])
        reference = ratios.pop() if baseline else None

        def visit(start, size, envelope):
            for i in range(start, len(ratios)):
                upper = ratios[i] if envelope is None else list(map(max, envelope, ratios[i]))
                h = sum(upper)
                if reference is None:
                    mass = (_GRID * scale) // h
                else:
                    both = sum(map(max, upper, reference))
                    # P(all selected arms choose v) - P(the baseline does too).
                    mass = (_GRID * scale * (both - h)) // (h * both)
                moments[size + 1] += mass
                # Every descendant requires this event too, so its mass can only shrink.
                if mass and i + 1 < len(ratios):
                    visit(i + 1, size + 1, upper)

        visit(0, 0, None)

    result = []
    for k in range(1, j + 1):
        count = sum((-1) ** (s - k) * math.comb(s, k) * moments[s] for s in range(k, j + 1))
        if count < -len(tokens) * math.comb(j, k) * 2 ** (j - k):
            raise ArithmeticError("negative occupancy beyond the fixed-point error bound")
        result.append(max(0, count) / _GRID)
    return result


def occupancy(probabilities: list[dict[int, float]], mode: str = "shared") -> list[float]:
    """Expected number of nonbaseline token IDs chosen by exactly k treatments.

    Supply one baseline followed by 1–7 treatment distributions after filtering.
    Output index k-1 corresponds to k. Shared mode reuses one continuous Gumbel
    per token ID across every arm. Independent mode redraws for each arm.
    Missing token IDs have zero mass. Each distribution is normalized to its
    own sum after an absolute 1e-12 check. No model or random draws are used.
    """
    if not isinstance(probabilities, (list, tuple)) or not 2 <= len(probabilities) <= 8:
        raise ValueError("expected one baseline and 1 to 7 treatment distributions")
    if mode not in ("shared", "independent"):
        raise ValueError("mode must be 'shared' or 'independent'")
    arms = [_weights(row) for row in probabilities]
    tokens = tuple(set().union(*arms[1:]))
    return (_shared if mode == "shared" else _independent)(arms, tokens)
