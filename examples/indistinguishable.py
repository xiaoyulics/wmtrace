"""How often do distinct one-step watermark interventions leave the same changed path?"""

import json
from collections import defaultdict

from wmtrace import load_study


def sequence(trial, arm):
    return tuple(s[arm]["id"] for s in trial["steps"] if s[arm] is not None)


def measure(study):
    blocks = defaultdict(list)
    for i, trial in enumerate(study["trials"]):
        key = (
            trial["model"],
            tuple(trial["prompt_ids"]),
            tuple(trial["prefix_ids"]),
            trial["seed"],
            trial["at"],
        )
        blocks[key].append((i, trial))
    changes = 0
    any_changed = 0
    shared = []
    violations = []
    for entries in blocks.values():
        plain = sequence(entries[0][1], "a")
        if len(entries) != 4 or len({p["target"] for _, p in entries}) != 4:
            raise ValueError("expected one entry per watermark in each complete block")
        by_first = defaultdict(list)
        for i, p in entries:
            if sequence(p, "a") != plain:
                raise ValueError("unmatched baseline")
            ids = sequence(p, "b")
            if ids[0] != plain[0]:
                changes += 1
                by_first[ids[0]].append((i, ids))
        any_changed += bool(by_first)
        for siblings in by_first.values():
            if len(siblings) < 2:
                continue
            bucket = shared if len({ids for _, ids in siblings}) == 1 else violations
            bucket.append([i for i, _ in siblings])
    return dict(
        blocks=len(blocks),
        blocks_with_any_change=any_changed,
        trials=len(study["trials"]),
        changed_first_token=changes,
        changed_trials_sharing_entire_path=sum(map(len, shared)),
        shared_changed_groups=shared,
        same_changed_first_but_different_path=violations,
    )


if __name__ == "__main__":
    print(json.dumps(measure(load_study()), indent=2))
