"""Publish only public inputs, outputs and proofs. Keep the epoch opening private."""

import argparse
import gzip
import json
import os
import time
from pathlib import Path

from wmtrace import dispute


def prove(models, binary, keys):
    binary = str(binary.resolve())
    info = dispute.setup(64, keys, binary=binary)
    print("Setup complete", info)
    for model in models:
        with gzip.open(model + ".raw.gz", "rt") as f:
            data = json.load(f)
        sk, blind = map(int, json.loads(Path(model + ".private").read_text()))
        public = dispute.commitment(sk, blind)
        assert data["model"] == model and len(data["zk"]) == 8
        data.update(
            constraints=info["constraints"], proof_job=os.getenv("PBS_JOBID", "local").split(".")[0]
        )
        for row in data["zk"]:
            start = time.monotonic()
            tokens = row["tokens"]
            proof = dispute.prove(tokens, sk, blind, keys, binary=binary)
            if not dispute.verify(tokens, proof, public, keys, binary=binary):
                raise ValueError("dispute failed")
            if dispute.verify(
                tokens, {**proof, "verdict": 1 - proof["verdict"]}, public, keys, binary=binary
            ):
                raise ValueError("inverted verdict accepted")
            if dispute.verify(tokens[::-1], proof, public, keys, binary=binary):
                raise ValueError("reversed document accepted")
            row.update(proof)
            print(model, row["arm"], proof["verdict"], round(time.monotonic() - start, 3), "s")
        with gzip.open(model + ".public.gz", "xt") as f:
            json.dump(data, f, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--keys", type=Path, required=True)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    prove(args.models, args.binary, args.keys)
