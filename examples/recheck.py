"""Recompute 30 published KGW null counts. See docs/replication.md for attribution."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import NormalDist, median
from urllib.request import urlopen

from wmtrace import audit_scores


REVISION = "41cffb3bcd7f647b744670bd1c8afa84c9f2dc9a"
ROOT = (
    "https://raw.githubusercontent.com/nisaharan/when-nominal-false-positive-rates-fail/"
    f"{REVISION}/results/phase2-nominal-fpr/"
)
SCORES = "null-scores.csv.gz"
REFERENCE = "nominal-fpr-cells.csv"
SHA256 = {
    SCORES: "72c56a95950753a1135a24bb7c5eb17b1754dad94fdcdf31d8c0fed65c74e7b0",
    REFERENCE: "3e7495ca8b5b2c09015d5d8d6a50da11c0167545ec51fe9bc0d829274e2f769f",
}
TARGET = 0.01
# Upstream uses z > Phi^-1(.99). Convert to wmtrace's inclusive comparator.
THRESHOLD = math.nextafter(NormalDist().inv_cdf(1 - TARGET), math.inf)


def verified_bytes(name, directory):
    if directory is None:
        with urlopen(ROOT + name, timeout=60) as response:
            content = response.read(10 * 1024 * 1024)
    else:
        content = (directory / name).read_bytes()
    if hashlib.sha256(content).hexdigest() != SHA256[name]:
        raise ValueError(f"SHA-256 mismatch for {name} at revision {REVISION}")
    return io.BytesIO(content)


def rows(source, maxima=None):
    with gzip.open(source, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["scheme"] != "kgw":
                continue
            if row["variant"] != "kgw_author_selfhash_v1" or row["statistic"] != "z_score":
                raise ValueError("Unexpected KGW variant or statistic")
            prompt, length = row["prompt_id"], row["length"]
            z = float(row["value"])
            if maxima is not None:
                # Join by prompt to preserve dependence across keys and prefixes.
                for rule in (length, "all"):
                    index = prompt, rule
                    maxima[index] = max(maxima.get(index, -math.inf), z)
            # Each prefix is a distinct scored item. Prefixes share a prompt
            # across cells and must never be pooled as independent examples.
            yield {
                "id": f"{prompt}/{length}",
                "key_id": row["key_id"],
                "label": 0,
                "group": length,
                "score": z,
            }


def recheck(directory=None, any_hit=False):
    scores = verified_bytes(SCORES, directory)
    reference = verified_bytes(REFERENCE, directory)
    with io.TextIOWrapper(reference, encoding="utf-8", newline="") as stream:
        expected = {
            (row["key_id"], row["length"]): (int(row["n"]), int(row["exceed"]))
            for row in csv.DictReader(stream)
            if row["run"] == "smollm2_n10000" and row["scheme"] == "kgw"
        }
    maxima = {} if any_hit else None
    report = audit_scores(rows(scores, maxima), threshold=THRESHOLD, target=TARGET, confidence=0.95)
    observed = {
        (cell["key_id"], cell["group"]): (cell["negatives"], cell["fp"]) for cell in report["cells"]
    }
    if len(report["cells"]) != 30 or observed != expected:
        raise ValueError("KGW cell counts differ from the published 30-cell table")
    if any_hit:
        # Four hypothetical rules form a separate family. Each rule makes
        # exactly one decision on each of the same 10,000 prompts.
        combined = (
            {"id": prompt, "key_id": f"any-key@{length}", "label": 0, "score": z}
            for (prompt, length), z in maxima.items()
        )
        report = audit_scores(combined, threshold=THRESHOLD, target=TARGET, confidence=0.95)
        if len(report["cells"]) != 4 or any(c["negatives"] != 10000 for c in report["cells"]):
            raise ValueError("Combined decisions are missing prompts")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Read both pinned files offline")
    parser.add_argument("--any-hit", action="store_true", help="Audit four any-key decision rules")
    parser.add_argument("--json", action="store_true", help="Print the full audit as JSON")
    args = parser.parse_args()
    report = recheck(args.data_dir, args.any_hit)
    if args.json:
        report["source"] = {
            "credit": "Nisaharan Genhatharan (2026), When nominal false-positive rates fail",
            "license": "https://creativecommons.org/licenses/by-sa/4.0/",
            "input": ROOT + SCORES,
            "sha256": SHA256[SCORES],
            "analysis": "maximum per prompt for each rule"
            if args.any_hit
            else "per key and length",
        }
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    cells = report["cells"]
    print("KGW | 30/30 published counts matched | 10,000 negatives per cell")
    print("Source: Nisaharan Genhatharan (2026), CC BY-SA 4.0. See docs/replication.md.")
    if args.any_hit:
        print("Additional analysis of four hypothetical rules")
        print("Rule               Flags     FPR")
        for cell in cells:
            print(f"{cell['key_id']:<16} {cell['fp']:>7} {cell['fpr']:>7.2%}")
        return
    above = sum(cell["fpr"] > TARGET for cell in cells)
    supported = sum(cell["supports_target"] for cell in cells)
    print("Tokens   Minimum   Median    Maximum   Above 1%")
    for length in ("128", "256", "512"):
        rates = [c["fpr"] for c in cells if c["group"] == length]
        print(
            f"{length:>6} {min(rates):>9.2%} {median(rates):>8.3%} {max(rates):>10.2%}"
            f" {sum(r > TARGET for r in rates):>7}/10"
        )
    print(f"{above}/30 empirical rates exceed 1%.")
    print(f"{supported}/30 simultaneous 95% upper bounds are at most 1%.")


if __name__ == "__main__":
    main()
