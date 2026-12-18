"""Exhaustive, replayable counterexamples to fixed pathwise claims."""

from __future__ import annotations

from itertools import combinations

from .arena import _draw
from .curves import _tv, _values
from .race import Policy
from .study import SCHEMA

CLAIMS = {
    "match_absorbs": "After a mismatch, one equal token ID prevents any later paired mismatch.",
    "identical_distribution_absorbs": (
        "After a mismatch, identical replay sampling distributions prevent any later paired mismatch."
    ),
    "stronger_tv_wins": (
        "Within the same full paired window, a strictly larger TV at the switch implies "
        "at least as many mismatched positions."
    ),
}


def _same_distribution(frame):
    policy = Policy(bias=0, **frame["sampling"])
    p, q = (_draw(frame[side]["rows"], policy)["probs"] for side in ("a", "b"))
    return p == q


def _resplit(trial, flags, exact):
    """Return eligibility and the most delayed refutation, if observed."""
    previous = start = best = None
    eligible = False
    for lag, mismatch in enumerate(flags):
        if mismatch:
            if start is not None and (best is None or lag - start > best["delay"]):
                best = dict(
                    previous_mismatch=previous,
                    witness_lag=start,
                    lag=lag,
                    delay=lag - start,
                    matching_run=lag - previous - 1,
                )
            previous, start = lag, None
        elif previous is not None and start is None and lag + 1 < len(flags):
            if not exact or _same_distribution(trial["steps"][lag]):
                eligible, start = True, lag
    return eligible, best


def _inversions(groups, target):
    """Compare each unordered pair once, always putting the larger TV first."""
    eligible = 0
    hits = []
    for group in groups.values():
        for left, right in combinations(group, 2):
            (tv, i, name, flags), (other, j, ref, baseline) = sorted((left, right), reverse=True)
            if tv == other or (target is not None and name != target):
                continue
            eligible += 1
            difference = sum(baseline) - sum(flags)
            if difference <= 0:
                continue
            # The first offset after which even a mismatch on every remaining
            # draw for the higher-TV arm cannot erase its deficit.
            deficit = 0
            for lag, (high, low) in enumerate(zip(flags, baseline)):
                deficit += low - high
                if deficit > len(flags) - lag - 1:
                    break
            hits.append(
                dict(
                    trial=i,
                    target=name,
                    lag=lag,
                    witness_lag=0,
                    reference_trial=j,
                    reference_target=ref,
                    tv=tv,
                    reference_tv=other,
                    changed=sum(flags),
                    reference_changed=sum(baseline),
                    deficit=difference,
                )
            )
    hits.sort(key=lambda r: (-r["deficit"], r["trial"], r["reference_trial"]))
    return eligible, hits


def witnesses(
    study,
    *,
    claim="match_absorbs",
    model=None,
    prompt=None,
    seed=None,
    at=None,
    target=None,
    limit=5,
):
    """Test a fixed claim in a generated or verified study and rank counterexamples.

    Trial IDs and lags are zero-based. witness_lag is the premise, lag is the
    earliest proof for that premise. For stronger_tv_wins, target restricts the
    higher-TV arm. No text fields from the prompt or completions are returned.
    """
    if not isinstance(study, dict) or study.get("schema") != SCHEMA:
        raise ValueError(f"expected a {SCHEMA} report")
    if not isinstance(claim, str) or claim not in CLAIMS:
        raise ValueError("unknown claim")
    if type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError("limit must be an integer in 1..20")
    plan = study["plan"]
    filters = dict(model=model, prompt=prompt, seed=seed, at=at)
    for key, value in dict(filters, target=target).items():
        levels = plan["positions" if key == "at" else key + "s"]
        kind = int if key in ("seed", "at") else str
        if value is not None and (type(value) is not kind or value not in levels):
            raise ValueError(f"unknown {key} filter")
    eligible = 0
    hits = []
    groups = {}
    seen = set()
    contrast = claim == "stronger_tv_wins"
    for i, trial in enumerate(study["trials"]):
        if any(v is not None and trial[k] != v for k, v in filters.items()):
            continue
        name = trial["target"]
        cell = tuple(trial[k] for k in filters)
        if (cell, name) in seen:
            raise ValueError("duplicate trial in study cell")
        seen.add((cell, name))
        if not contrast and target is not None and name != target:
            continue
        flags = _values(trial, "different")
        if contrast:
            if len(flags) == plan["horizon"]:
                groups.setdefault(cell, []).append((_tv(trial["steps"][0]), i, name, flags))
        else:
            qualifies, case = _resplit(trial, flags, claim == "identical_distribution_absorbs")
            eligible += qualifies
            if case is not None:
                hits.append(dict(trial=i, target=name, **case))
    if contrast:
        eligible, hits = _inversions(groups, target)
    else:
        hits.sort(key=lambda r: (-r["delay"], r["trial"]))
    return dict(
        claim=claim,
        statement=CLAIMS[claim],
        unit="full_window_target_pair" if contrast else "trial_with_followup",
        eligible=eligible,
        violations=len(hits),
        status="refuted" if hits else "no_violation_observed" if eligible else "no_eligible_cases",
        examples=hits[:limit],
    )
