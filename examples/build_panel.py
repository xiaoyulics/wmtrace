"""Aggregate 30 aligned binary decisions per output. See docs/replication.md."""

import argparse
import json
from collections import Counter
from pathlib import Path

from recheck import THRESHOLD, recheck
from joint import prepare


def main(directory):
    report = recheck(directory)
    fields = [(cell["key_id"], cell["group"]) for cell in report["cells"]]
    bit = {pair: 1 << i for i, pair in enumerate(fields)}
    cal, test, names = prepare(directory)
    if names != [key + "@" + length for key, length in fields]:
        raise ValueError("wrong cell order")
    masks = [
        sum(bit[field] for field, name in zip(fields, names) if scores[name] >= THRESHOLD)
        for group in (cal, test)
        for scores in group.values()
    ]
    report["patterns"] = sorted(Counter(masks).items())

    # Any selected maximum has 50th order statistic >= each selected
    # column's 50th. Only that tail and its ties can affect the joint cutoff.
    # Use row indices solely to retain overlap. No document IDs or text.
    tails = []
    for name in names:
        cutoff = sorted((s[name] for s in cal.values()), reverse=True)[49]
        tails.append(
            dict(
                cutoff=cutoff,
                cal=[[j, s[name]] for j, s in enumerate(cal.values()) if s[name] >= cutoff],
                test=[
                    [j, s[name]]
                    for j, s in enumerate(test.values())
                    if s[name] >= min(THRESHOLD, cutoff)
                ],
            )
        )
    report["tails"] = tails
    report["credit"] = (
        "Derived from Nisaharan Genhatharan (2026), When nominal false-positive rates fail. CC BY-SA 4.0. See docs/replication.md."
    )
    report["source"] = (
        "https://github.com/nisaharan/when-nominal-false-positive-rates-fail/tree/41cffb3bcd7f647b744670bd1c8afa84c9f2dc9a"
    )
    out = Path(__file__).resolve().parents[1] / "src/wmtrace/panel.json"
    out.write_text(json.dumps(report, separators=(",", ":")) + "\n")
    print(
        len(report["patterns"]),
        "patterns.",
        sum(bool(v) for v in masks),
        "outputs flagged at least once.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    main(parser.parse_args().data_dir)
