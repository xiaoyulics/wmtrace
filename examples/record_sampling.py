"""Rebuild the Sampling Lab fixtures from two pinned, local CPU snapshots."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from elsewhen.sampling import BASE, POLICIES, SCHEMA, TRIALS, provenance
from wmtrace import HFEngine, TimeMachine
from wmtrace.race import make_noise
from wmtrace.study import load_study


def capture(machine, trial):
    at, horizon = trial["at"], trial["horizon"]
    parent = machine.record(
        trial["prompt"],
        seed=trial["seed"],
        policy=BASE,
        steps=at + horizon,
        capacity=BASE.top_k,
    )
    branches = {
        name: machine.fork(parent, at, policy=p, once=True, steps=horizon)
        for name, p in POLICIES.items()
    }
    for tape in [parent, *branches.values()]:
        machine.verify(tape)
        if len(tape["steps"]) != at + horizon:
            raise ValueError("unexpected early stop")
    if any(
        parent["info"][k] != trial["info"][k]
        for k in ("weights_sha256", "tokenizer_sha256", "revision")
    ):
        raise ValueError("incorrect model snapshot")
    ids = [s["id"] for s in parent["steps"]]
    plain = trial["prefix_ids"] + [s["a"]["id"] for s in trial["steps"]]
    if parent["prompt_ids"] != trial["prompt_ids"] or ids != plain:
        raise ValueError("baseline differs from Watermark Lab")
    noise_sha256 = []
    for i in range(at, at + horizon):
        draws = make_noise(parent["info"]["vocab_size"], trial["seed"], i)
        digest = hashlib.sha256(draws.numpy().astype("<f8", copy=False).tobytes()).hexdigest()
        if digest != trial["noise_sha256"][i - at]:
            raise ValueError(f"random field differs at {i}")
        noise_sha256.append(digest)
    return dict(a=parent, branches=branches, at=at, noise_sha256=noise_sha256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smol-135m", type=Path, required=True)
    parser.add_argument("--smol-360m", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, default=Path("sampling.json.gz"))
    mode.add_argument("--check", action="store_true", help="compare to the package without writing")
    args = parser.parse_args()
    panel = load_study()["trials"]
    records = {}
    for name, index in TRIALS.items():
        machine = (
            TimeMachine(args.smol_135m)
            if panel[index]["model"] == "smol-135m"
            else TimeMachine(engine=HFEngine(args.smol_360m))
        )
        record = capture(machine, panel[index])
        records[name] = dict(record, trial=index)
        print(name, "baseline", record["a"]["text"])
        for policy, branch in record["branches"].items():
            if args.check:
                bundled = provenance(f"sampling-{name}-{policy}")
                if bundled != dict(
                    trial=index,
                    a=record["a"],
                    b=branch,
                    at=record["at"],
                    noise_sha256=record["noise_sha256"],
                ):
                    raise ValueError(f"{name} {policy} differs from the bundled recording")
            print(name, policy, branch["text"])
        del machine
    data = json.dumps(
        dict(schema=SCHEMA, records=records), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    if args.check:
        print("All eight pairs match the bundled recordings.")
    else:
        with args.output.open("wb") as f:
            with gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as z:
                z.write(data)
    print("Uncompressed SHA-256", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
