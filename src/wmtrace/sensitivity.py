"""Separate initial sensitivity to a switch from observed downstream differences."""

from __future__ import annotations

import math

from .arena import _draw
from .curves import _values
from .race import Policy
from .study import SCHEMA
from .time import disagreement


def _initial(frame):
    """Integrate over fresh shared Gumbels at this recorded fork prefix."""
    policy = Policy(bias=0, **frame["sampling"])
    p, q = (_draw(frame[side]["rows"], policy)["probs"] for side in ("a", "b"))
    if p == q:
        return 0.0, 0.0
    tv = 0.5 * math.fsum(abs(p.get(i, 0) - q.get(i, 0)) for i in p.keys() | q.keys())
    return disagreement(p, q), min(tv, 1.0)


def _summarize(study, target, indices):
    n = len(indices)
    horizon = study["plan"]["horizon"]
    flipped = complete = unresolved = differences = 0
    risks, distances, reappeared = [], [], []
    for i in indices:
        trial = study["trials"][i]
        risk, tv = _initial(trial["steps"][0])
        risks.append(risk)
        distances.append(tv)
        flags = _values(trial, "different")
        flipped += flags[0]
        unresolved += flags[-1]
        if len(flags) == horizon:
            complete += 1
            differences += sum(flags)
        # A restored deterministic source can only separate if the first IDs differed.
        if flags[0] and any(not a and b for a, b in zip(flags, flags[1:])):
            reappeared.append(i)
    return dict(
        target=target,
        n=n,
        flipped=flipped,
        flip_rate=flipped / n if n else None,
        expected_flip=math.fsum(risks) / n if n else None,
        tv=math.fsum(distances) / n if n else None,
        reappeared=len(reappeared),
        complete=complete,
        unresolved=unresolved,
        mean_differences=differences / complete if complete else None,
        indices=indices,
        reappeared_indices=reappeared,
    )


def sensitivity(study, *, model=None, prompt=None, at=None, seed=None):
    """Return one diagnostic row per target in a generated or verified study.

    Filters select an exact model ID, prompt text, zero-based position and seed.
    Each observed fork contributes once. At +0, flip_rate uses recorded winners.
    expected_flip integrates over a fresh shared Gumbel draw per recorded prefix.
    tv is the mean total variation lower bound on that disagreement probability.

    reappeared counts trials with a later match followed by another mismatch.
    unresolved counts mismatches on each trial's last paired draw, including EOS.
    mean_differences includes +0 and uses only the complete paired windows.
    Empty means and rates are None. Both index lists address study["trials"].
    """
    if not isinstance(study, dict) or study.get("schema") != SCHEMA:
        raise ValueError(f"expected a {SCHEMA} report")
    plan = study["plan"]
    filters = dict(model=model, prompt=prompt, at=at, seed=seed)
    for key, value in filters.items():
        levels = plan["positions" if key == "at" else key + "s"]
        kind = int if key in ("seed", "at") else str
        if value is not None and (type(value) is not kind or value not in levels):
            raise ValueError(f"unknown {key} filter")

    groups = {target: {} for target in plan["targets"]}
    for i, trial in enumerate(study["trials"]):
        if any(v is not None and trial[k] != v for k, v in filters.items()):
            continue
        cell = tuple(trial[k] for k in filters)
        group = groups[trial["target"]]
        if cell in group:
            raise ValueError("a target appears twice in the same study cell")
        group[cell] = i
    return [_summarize(study, target, list(group.values())) for target, group in groups.items()]
