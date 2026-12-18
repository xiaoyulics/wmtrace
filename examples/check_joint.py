"""Audit the first-draw winner-pair law at every recorded switch.

With NumPy installed, run from the checkout:
    PYTHONPATH=src python examples/check_joint.py > docs/joint-audit.json

The recorded probability vectors are the inputs under test. For the selected
examples, simulate both winners from one fresh vector of unit exponential
clocks per replicate. This simulation never calls the pair formula, the
wmtrace noise generator or a wmtrace sampler. It checks conditional sampling
at recorded prefixes. It does not rerun a model or test future continuations.

The simulation compares every ordered pair frequency and the total mismatch
frequency with the proposed law. Hoeffding's inequality and a union bound
give a conservative max-absolute-error threshold assuming iid replicates.
No independence across cells is required. Empirical total variation is
reported separately, without applying that per-cell threshold to it.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from wmtrace.arena import _draw
from wmtrace.coupling import joint_draw
from wmtrace.race import Policy
from wmtrace.study import load_study
from wmtrace.time import disagreement

# Include the paired TV inversion, bakery re-split, broad overlapping
# supports on both model sizes, and the deterministic and equal-law controls.
EXAMPLES = (32, 35, 106, 381, 429, 535, 676)
TOLERANCE = 1e-12
ALPHA = 1e-6


def feasible(p, q):
    """Determine support by comparing the two candidate clocks directly.

    For distinct winners a and b, the ratio E_b / E_a must lie strictly
    between p_b / p_a and q_b / q_a. Other clocks can all be larger. Use
    exact products here to distinguish ties from very narrow intervals.
    """
    left = {t: Fraction(v) for t, v in p.items() if v}
    right = {t: Fraction(v) for t, v in q.items() if v}
    return {
        (a, b)
        for a in left
        for b in right
        if a == b or left[a] * right[b] > left.get(b, 0) * right.get(a, 0)
    }


def simulate(p, q, n, seed, index):
    tokens = sorted(p.keys() | q.keys())
    col = {t: i for i, t in enumerate(tokens)}
    size = len(tokens)
    a = np.array([col[t] for t in p if p[t] > 0])
    b = np.array([col[t] for t in q if q[t] > 0])
    weights_a = np.array([p[tokens[j]] for j in a])
    weights_b = np.array([q[tokens[j]] for j in b])
    rng = np.random.Generator(np.random.PCG64([seed, index]))
    counts = np.zeros(size**2, dtype=np.int64)
    for start in range(0, n, 8192):
        clocks = rng.standard_exponential((min(8192, n - start), size))
        x = a[np.argmin(clocks[:, a] / weights_a, axis=1)]
        y = b[np.argmin(clocks[:, b] / weights_b, axis=1)]
        counts += np.bincount(x * size + y, minlength=size**2)
    return col, counts.reshape(size, size) / n


def compare(p, q, law, n, seed, index):
    col, obs = simulate(p, q, n, seed, index)
    expected = np.zeros_like(obs)
    for (i, j), value in law.items():
        expected[col[i], col[j]] = value
    if np.any((expected == 0) & (obs > 0)):
        raise AssertionError(f"Trial {index} sampled a zero-mass pair")
    error = np.abs(obs - expected)
    off = ~np.eye(len(col), dtype=bool)
    return dict(
        trial=index,
        tokens=len(col),
        positive_pairs=len(law),
        exact_mismatch=float(expected[off].sum()),
        empirical_mismatch=float(obs[off].sum()),
        max_pair_error=float(error.max()),
        empirical_tv=float(error.sum()) / 2,
    )


def audit(n=200_000, seed=61337):
    path = Path(__file__).resolve().parents[1] / "src" / "wmtrace" / "study.json.gz"
    trials = load_study(path)["trials"]
    maxima = dict(mass=0.0, row=0.0, column=0.0, mismatch=0.0)
    examples = []
    min_sampled_mass = 1.0
    pair_count = 0
    for i, trial in enumerate(trials):
        frame = trial["steps"][0]
        policy = Policy(bias=0, **frame["sampling"])
        p, q = (_draw(frame[lane]["rows"], policy)["probs"] for lane in ("a", "b"))
        law = joint_draw(p, q)
        if law.keys() != feasible(p, q):
            raise AssertionError(f"Trial {i} pair support disagrees with clock ordering")
        pair_count += len(law)
        if any(not math.isfinite(x) or x <= 0 for x in law.values()):
            raise AssertionError(f"Trial {i} has invalid pair masses")
        sampled = frame["a"]["id"], frame["b"]["id"]
        if law.get(sampled, 0) <= 0:
            raise AssertionError(f"Trial {i} has no mass at its recorded pair")
        min_sampled_mass = min(min_sampled_mass, law[sampled])
        mismatch = math.fsum(x for (a, b), x in law.items() if a != b)
        errors = dict(
            mass=abs(math.fsum(law.values()) - 1),
            row=max(abs(math.fsum(law.get((a, b), 0) for b in q) - p[a]) for a in p),
            column=max(abs(math.fsum(law.get((a, b), 0) for a in p) - q[b]) for b in q),
            mismatch=abs(mismatch - disagreement(p, q)),
        )
        for key, value in errors.items():
            if not value <= TOLERANCE:
                raise AssertionError(f"Trial {i} has {key} error {value}")
            maxima[key] = max(maxima[key], value)
        if i in EXAMPLES:
            examples.append(compare(p, q, law, n, seed, i))

    if len(trials) != 768 or len(examples) != len(EXAMPLES):
        raise AssertionError("Expected the 768-trial public study")
    events = sum(row["tokens"] ** 2 + 1 for row in examples)
    bound = math.sqrt(math.log(2 * events / ALPHA) / (2 * n))
    for row in examples:
        if (
            max(row["max_pair_error"], abs(row["exact_mismatch"] - row["empirical_mismatch"]))
            > bound
        ):
            raise AssertionError(f"Simulation discrepancy on trial {row['trial']}")
    return dict(
        study_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        checked_trials=len(trials),
        feasible_pairs_across_trials=pair_count,
        tolerance=TOLERANCE,
        max_abs_error=maxima,
        min_recorded_pair_mass=min_sampled_mass,
        simulation=dict(
            numpy=np.__version__,
            generator="PCG64([seed, trial])",
            seed=seed,
            draws_per_trial=n,
            family_alpha=ALPHA,
            events=events,
            max_event_error_limit=bound,
            examples=examples,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit the public study winner-pair laws")
    parser.add_argument("--draws", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=61337)
    args = parser.parse_args()
    if args.draws < 1 or args.seed < 0:
        parser.error("use a positive draw count and a nonnegative seed")
    print(json.dumps(audit(args.draws, args.seed), indent=2, allow_nan=False))
