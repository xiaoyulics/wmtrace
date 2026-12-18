"""Descriptive paired comparisons for the seven-stage coding fixture."""

from __future__ import annotations

import math
from statistics import fmean

from .fixture import ARMS, READ_KEY, TASKS, Fixture, action_id, episode
from .trajmark import verify


def _index(runs, ids):
    indexed = {r["qid"]: r for r in runs}
    if len(indexed) != len(runs) or set(indexed) != set(ids):
        raise ValueError("Each arm needs exactly one run per fixture task")
    return indexed


def _replay(index, arm, record):
    """Re-execute the fixture from the archived distributions, without a model."""
    weights = record["weights"]
    choices = iter(row for row in weights if len(row) > 1)

    def policy(prompt, names):
        row = next(choices, {})
        if set(row) != set(names):
            raise ValueError("Recorded action menu differs from fixture")
        return row

    replay = episode(index, arm, policy)
    for field, value in replay.items():
        if record.get(field) != value:
            raise ValueError(f"{record['qid']} {arm} failed execution replay at {field}")
    return replay


def _tv(p, q):
    # DualTrace draws one random variate per *positive* weight (all on fallback).
    # Losing even one action may shift the coupling of every following stage.
    def normalize(row):
        total = math.fsum(row.values())
        if not total:
            return {a: 1 / len(row) for a in row}
        return {a: x / total for a, x in row.items() if x}

    p, q = normalize(p), normalize(q)
    if p.keys() != q.keys():
        raise ValueError("Different positive action supports break the shared draw schedule")
    return math.fsum(abs(p[a] - q[a]) for a in p) / 2


def _case(plain, tally, traj):
    report = verify(traj["events"], READ_KEY)
    if report["decision"] != "CLEAN":
        raise ValueError("Paired comparison requires a clean TrajMark record")
    natural = report["natural"]
    events = [traj["events"][i] for i in natural]
    proposals = traj["proposals"]
    tv = []
    for p, t, q in zip(plain["weights"], tally["weights"], traj["weights"]):
        _tv(p, t)  # Check that tally also preserves the draw schedule.
        tv.append(_tv(p, q))
    changed = [g["action"] != a for g, a in zip(plain["groups"], proposals)]
    rewrites = [i for i, e in enumerate(events) if proposals[i] != action_id(e)]
    first_q6 = natural[rewrites[0]] if rewrites else None
    first_q12 = report["roles"][0]["index"]
    exposure = []
    for index in natural:
        read_changed = first_q6 is not None and first_q6 < index
        seal_inserted = first_q12 < index
        if seal_inserted:
            exposure.append("both" if read_changed else "q12_only")
        else:
            exposure.append("q6_only" if read_changed else "neither")
    canonical = all(
        p["observations"][0] == t["observations"][0]
        for p, t in zip(plain["groups"], tally["groups"])
    )
    return dict(
        qid=plain["qid"],
        tally_actions=plain["events"] == tally["events"],
        tally_observations=canonical,
        tally_weights=plain["weights"] == tally["weights"],
        tally_extra=sum(len(g["observations"]) - 1 for g in tally["groups"]),
        first_q6=first_q6,
        first_q12=first_q12,
        q6_stages=rewrites,
        q12_actions=len(report["roles"]),
        tv=tv,
        changed=changed,
        exposure=exposure,
        first_change=next((i for i, d in enumerate(changed) if d), None),
        patch_changed=changed[5],
        plain_passed=plain["events"][6]["status"] == "success",
        traj_passed=events[6]["status"] == "success",
    )


def paired_agents(model: dict) -> dict:
    """Pair tasks by ID, replay all five arms and compare the three shared-RNG arms.

    TRACE selection and dual use keyed races. Their task outcomes are reported
    separately. Total variation compares menu distributions at the histories
    actually visited. It cannot isolate the causal contribution of each seal.
    """
    ids = [Fixture(i).qid for i in range(len(TASKS))]
    arms = {arm: _index(model["trace"]["runs"][arm], ids) for arm in ARMS}
    arms["traj"] = _index(model["traj"]["runs"], ids)
    cases = []
    passed = {arm: 0 for arm in arms}
    for i, qid in enumerate(ids):
        runs = {a: _replay(i, a, records[qid]) for a, records in arms.items()}
        row = _case(runs["plain"], runs["tally"], runs["traj"])
        cases.append(row)
        for arm in ARMS:
            passed[arm] += int(runs[arm]["events"][6]["status"] == "success")
        passed["traj"] += int(row["traj_passed"])
    effective = arms["plain"][ids[0]]["effective"]
    stages = [
        dict(
            stage=i,
            choice=choice,
            mean_tv=fmean(r["tv"][i] for r in cases),
            changed=sum(r["changed"][i] for r in cases),
        )
        for i, choice in enumerate(effective)
    ]
    exposure = {}
    for group in ("neither", "q6_only", "q12_only", "both"):
        values = [
            r["tv"][i]
            for r in cases
            for i, choice in enumerate(effective)
            if choice and r["exposure"][i] == group
        ]
        exposure[group] = dict(choices=len(values), mean_tv=fmean(values) if values else None)
    matches = {
        name: sum(r["tally_" + name] for r in cases)
        for name in ("actions", "observations", "weights")
    }
    return dict(
        tasks=len(ids),
        passed=passed,
        tally=dict(
            invariant=all(n == len(ids) for n in matches.values()),
            matches=matches,
            extra_observations=sum(r["tally_extra"] for r in cases),
        ),
        traj=dict(
            q6_changed=sum(r["first_q6"] is not None for r in cases),
            q12_actions=sum(r["q12_actions"] for r in cases),
            proposal_changed=sum(any(r["changed"]) for r in cases),
            patch_changed=sum(r["patch_changed"] for r in cases),
            plain_passed=passed["plain"],
            traj_passed=passed["traj"],
            gained=sum(r["traj_passed"] and not r["plain_passed"] for r in cases),
            lost=sum(r["plain_passed"] and not r["traj_passed"] for r in cases),
            mean_tv=fmean(stage["mean_tv"] for stage in stages if stage["choice"]),
            stages=stages,
            exposure=exposure,
        ),
        cases=cases,
    )
