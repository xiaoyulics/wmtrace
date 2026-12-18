"""Compare three rules on the same confirmation negatives. See docs/replication.md."""

import argparse
import json
from pathlib import Path

from recheck import SCORES, THRESHOLD, TARGET, rows, verified_bytes
from wmtrace import audit_policy, rank_threshold


def prepare(directory):
    groups = {"calibration": {}, "confirmation": {}}
    for row in rows(verified_bytes(SCORES, directory)):
        doc = row["id"].rsplit("/", 1)[0]
        cell = row["key_id"] + "@" + row["group"]
        scores = groups[doc.rsplit("-", 1)[0]].setdefault(doc, {})
        if cell in scores:
            raise ValueError("duplicate decision")
        scores[cell] = row["score"]
    cal, test = groups["calibration"], groups["confirmation"]
    names = set(next(iter(cal.values())))
    if len(cal) != 5000 or len(test) != 5000 or len(names) != 30 or set(cal) & set(test):
        raise ValueError("unexpected split sizes or reused document IDs")
    if any(set(v) != names for d in (cal, test) for v in d.values()):
        raise ValueError("incomplete panel")
    return cal, test, sorted(names)


def compare(directory=None):
    cal, test, names = prepare(directory)
    separate = {
        name: rank_threshold((v[name] for v in cal.values()), target=TARGET) for name in names
    }
    joint = rank_threshold((max(v.values()) for v in cal.values()), target=TARGET)
    rules = {
        "nominal": dict.fromkeys(names, THRESHOLD),
        "separate": separate,
        "joint": dict.fromkeys(names, joint),
    }
    results = {}
    for tag, thresholds in rules.items():
        data = (
            {"id": doc, "key_id": name, "label": 0, "score": score}
            for doc, scores in test.items()
            for name, score in scores.items()
        )
        # Family of three fixed rules. Inference still needs iid negatives.
        report = audit_policy(data, thresholds=thresholds, target=TARGET, confidence=1 - 0.05 / 3)
        results[tag] = report
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    reports = compare(args.data_dir)
    if args.json:
        print(
            json.dumps(
                dict(
                    credit="Nisaharan Genhatharan (2026), CC BY-SA 4.0. See docs/replication.md.",
                    rules=reports,
                ),
                indent=2,
            )
        )
    else:
        print("Exploratory analysis of public scores. Nisaharan Genhatharan (2026), CC BY-SA 4.0.")
        for name, report in reports.items():
            cell = report["cells"][0]
            print(
                f"{name:9}  {cell['fp']:4} / {cell['negatives']}   FPR {cell['fpr']:.2%}   upper {cell['fpr_upper']:.3%}"
            )
