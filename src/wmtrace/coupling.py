"""Joint winner probabilities for two categorical races with shared Gumbels."""

from __future__ import annotations

from fractions import Fraction
import math


def _weights(masses):
    """Represent binary floats by exact integer weights on a common grid."""
    if not isinstance(masses, dict):
        raise ValueError("expected a token probability dictionary")
    parts = {}
    for token, value in masses.items():
        if type(token) is not int or token < 0:
            raise ValueError("expected nonnegative integer token IDs")
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError("expected finite probabilities in [0, 1]")
        if value:
            parts[token] = value.as_integer_ratio()
    if abs(math.fsum(masses.values()) - 1) > 1e-12:
        raise ValueError("probabilities must sum to one")
    # Every denominator is a power of two, so the largest is a common multiple.
    scale = max(d for _, d in parts.values())
    return {i: n * (scale // d) for i, (n, d) in parts.items()}


def joint_draw(p: dict[int, float], q: dict[int, float]) -> dict[tuple[int, int], float]:
    """Return {(source ID, alternative ID): mass} for one fresh shared draw.

    Inputs are probability tables after all sampling filters. Missing entries
    mean zero. Each table is normalized to its exact sum after a 1e-12 check.
    Only positive representable probabilities are returned. The ideal law
    uses one independent continuous Gumbel per ID shared by both races.
    """
    x, y = _weights(p), _weights(q)
    knots = {}
    for i in x.keys() | y.keys():
        a, b = x.get(i, 0), y.get(i, 0)
        knots[i] = Fraction(a, a + b)
    # Keep coincident knots together, even at the endpoints of the unit interval.
    order = sorted(knots, key=lambda i: (knots[i], i))
    left, right = 0, sum(x.values())
    heights = {}
    for i in order:
        t = knots[i]
        a, b = t.numerator, t.denominator - t.numerator
        # t.denominator * S(t) for the integer weights. Each preceding
        # token contributes a*y[k], each following one contributes b*x[k].
        heights[t] = a * left + b * right
        left += y.get(i, 0)
        right -= x.get(i, 0)

    # Integrate S(t)^-2 over adjacent knot intervals. The product gives
    # every interval a common denominator, making prefix subtraction exact
    # even for knots a tiny fraction of an ulp apart.
    den = math.prod(heights.values())
    area = {}
    prev, total = None, 0
    for t, height in heights.items():
        if prev is not None:
            width = t.numerator * prev.denominator - prev.numerator * t.denominator
            total += width * (den // (heights[prev] * height))
        area[t] = total
        prev = t

    # Areas increase strictly with distinct knots. Equal knots cannot
    # produce different winners. Build no matrix over the full vocabulary.
    ranked = [(j, area[knots[j]]) for j in order if j in y]
    result = {}
    for i in order:
        if i not in x:
            continue
        t = knots[i]
        if i in y:
            mass = t.numerator * y[i] / heights[t]
            if mass:
                result[i, i] = mass
        end = area[t]
        for j, start in ranked:
            if start >= end:
                break
            mass = x[i] * y[j] * (end - start) / den
            if mass:
                result[i, j] = mass
    return result
