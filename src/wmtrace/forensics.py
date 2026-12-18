"""Finite-registry evidence, measured in nats, at a common observed prefix."""

from __future__ import annotations

from fractions import Fraction
import math

from .detection import _law, detection_limit


def _registry(laws, prior):
    if not isinstance(laws, (tuple, list)) or not laws:
        raise ValueError("expected a nonempty list of token laws")
    n = len(laws)
    if prior is None:
        return [Fraction(1, n)] * n
    if not isinstance(prior, (tuple, list)) or len(prior) != n:
        raise ValueError("one prior probability per registry entry is required")
    weights = _law(dict(enumerate(prior)))
    return [weights.get(i, Fraction(0)) for i in range(n)]


def _log(value):
    """Keep tiny deviations from one and avoid overflow in rare-event odds."""
    if Fraction(1, 2) <= value <= 2:
        return math.log1p(float(value - 1))
    if -1022 <= value.numerator.bit_length() - value.denominator.bit_length() < 1023:
        return math.log(float(value))
    return math.log(value.numerator) - math.log(value.denominator)


def _entropy(masses):
    return math.fsum(float(x) * -_log(x) for x in masses if x)


def _channel(laws, observation, weights, plain, alpha, top_k, include_observations=False):
    if type(include_observations) is not bool:
        raise ValueError("include_observations must be a boolean")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if type(alpha) not in (float, int) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    if observation is not None and (type(observation) is not int or observation < 0):
        raise ValueError("expected a nonnegative observed token ID")
    if not isinstance(laws, (tuple, list)) or len(laws) != len(weights):
        raise ValueError("the registry size must stay fixed across observations")
    k = min(top_k, len(weights))
    rows = [_law(law) for law in laws]
    # Index sparse joint masses by the token that would actually be observed.
    joint = {}
    for i, (weight, law) in enumerate(zip(weights, rows)):
        if weight:
            for token, prob in law.items():
                joint.setdefault(token, {})[i] = weight * prob
    mixture = {x: sum(column.values()) for x, column in joint.items()}
    if observation is not None and observation not in mixture:
        raise ValueError("observation has zero probability under this registry and prior")
    map_mass = list_mass = Fraction(0)
    terms = []
    observations = {}
    posterior = probability = surprise = None
    for token, column in joint.items():
        ranked = sorted(column.values(), reverse=True)
        map_mass += ranked[0]
        list_mass += sum(ranked[:k])
        # KL(posterior || prior) is nonnegative. Rounding in log can cost a few ulps.
        mass = mixture[token]
        gain = max(
            0.0,
            math.fsum(
                float(value / mass) * _log(rows[i][token] / mass) for i, value in column.items()
            ),
        )
        terms.append(float(mass) * gain)
        if include_observations or token == observation:
            post = [Fraction(0)] * len(weights)
            for i, value in column.items():
                post[i] = value / mass
            if token == observation:
                probability, surprise, posterior = float(mass), gain, post
            if include_observations:
                observations[str(token)] = dict(
                    posterior=list(map(float, post)), surprise=gain, observation_prob=float(mass)
                )
    drift = power = None
    if plain is not None:
        # Preserve exact equality if normalizing a shared input law moves a last bit.
        marked = plain if mixture == _law(plain) else {x: float(m) for x, m in mixture.items()}
        limits = detection_limit(plain, marked, alpha=alpha)
        drift, power = limits["tv"], limits["power"]
    report = dict(
        information=math.fsum(terms),
        entropy=_entropy(mixture.values()),
        conditional_entropy=math.fsum(
            float(w) * _entropy(law.values()) for w, law in zip(weights, rows) if w
        ),
        prior_entropy=_entropy(weights),
        map_accuracy=float(map_mass),
        list_accuracy=float(list_mass),
        top_k=k,
        drift_tv=drift,
        mixture_power=power,
        posterior=None if posterior is None else list(map(float, posterior)),
        surprise=surprise,
        observation_prob=probability,
    )
    if include_observations:
        report["observations"] = observations
    return report, posterior


def information_profile(
    laws,
    observation=None,
    *,
    prior=None,
    plain=None,
    alpha=0.01,
    top_k=3,
    include_observations=False,
):
    """Evaluate a finite channel at one fixed prefix with a hidden registry index.

    Each law maps token IDs to final sampling probabilities. The prior defaults to
    uniform. The optional observation gives a posterior over the same ordered entries.
    Set include_observations to tabulate all positive-mass token IDs in one pass.
    The optional unmarked law is only the detection null, never an extra candidate.
    """
    weights = _registry(laws, prior)
    return _channel(laws, observation, weights, plain, alpha, top_k, include_observations)[0]


def update_registry(steps, *, prior=None, top_k=3):
    """Follow one observed path with a fixed secret and teacher-forced predictions.

    Supply pairs (laws, observed_token_id) in observation order. All candidate laws
    at a step must condition on the same observed history. Report conditional
    information at each visited prefix, without averaging over other possible paths.
    """
    weights = None
    reports = []
    for laws, token in steps:
        if token is None:
            raise ValueError("each step requires an observed token ID")
        if weights is None:
            weights = _registry(laws, prior)
        # Retain exact posterior ratios even if a displayed probability underflows.
        report, weights = _channel(laws, token, weights, None, 0.01, top_k)
        reports.append(report)
    if not reports:
        raise ValueError("expected at least one observed step")
    return dict(steps=reports, posterior=reports[-1]["posterior"])
