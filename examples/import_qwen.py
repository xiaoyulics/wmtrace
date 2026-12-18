"""Recover the exact three-watermark references for examples/qwen/reconcile.py.

Run python examples/import_qwen.py --from-bundle --output projected from a
checkout to extract the shared records. For archival use, replace --from-bundle
with a directory holding the two original model-name.jsonl.gz captures.
Both routes check the output against the historical uncompressed SHA-256
digests in the two reconciliation audits. Existing files are never replaced.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

CAPTURES = {
    "Qwen2.5-0.5B": (
        "89d0ceca8d680e646a15a7cdccac423ab141fb478ab15d25fb184c41705e27d4",
        "qwen-05b.jsonl.gz",
    ),
    "Qwen3-1.7B-Base": (
        "81804c1954e0f17669cf2c35c1244a81cfb726e2a8cacbbb9384292090ed2dcf",
        "qwen-17b.jsonl.gz",
    ),
}
METADATA = (
    "batch",
    "config_sha256",
    "device",
    "dtype",
    "eos_ids",
    "field",
    "horizon",
    "key",
    "masked_ids",
    "model",
    "numpy",
    "prompt",
    "prompt_ids",
    "prompt_index",
    "revision",
    "seed",
    "torch",
    "transformers",
    "vocab_size",
)
ARMS = ("plain", "kgw", "unigram", "gamma")


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def project(row):
    arms = {key: row["arms"][key] for key in ARMS}
    first = {key: row["first"][key] for key in ARMS}
    if hashlib.sha256(canonical(row["first"])).hexdigest() != row["first_sha256"]:
        raise ValueError("unexpected first-token evidence")
    digest = hashlib.sha256(canonical(first)).hexdigest()
    used = {str(token) for ids in arms.values() for token in ids}
    return dict(
        {key: row[key] for key in METADATA},
        schema="wmtrace.qwen/1",
        arms=arms,
        labels={key: row["labels"][key] for key in used},
        first=first,
        first_sha256=digest,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "source", type=Path, nargs="?", help="directory of original model-name.jsonl.gz files"
    )
    parser.add_argument(
        "--from-bundle", action="store_true", help="extract from the published study"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="new directory for three-watermark files"
    )
    args = parser.parse_args()
    if args.from_bundle == bool(args.source):
        parser.error("choose exactly one of --from-bundle or SOURCE")
    root = Path(__file__).resolve().parents[1]
    for _, filename in CAPTURES.values():
        if (args.output / filename).exists():
            parser.error(f"refusing to replace {args.output / filename}")
    panels = {}
    for model, (digest, filename) in CAPTURES.items():
        audit = json.loads(
            (root / "docs" / filename.replace(".jsonl.gz", "-audit.json")).read_bytes()
        )
        if args.from_bundle:
            source = root / "src" / "wmtrace" / filename
            digest = audit["merged_sha256"]
        else:
            source = args.source / (model + ".jsonl.gz")
        raw = gzip.decompress(source.read_bytes())
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"unrecognized source capture for {model}")
        data = b"".join(canonical(project(json.loads(line))) + b"\n" for line in raw.splitlines())
        if hashlib.sha256(data).hexdigest() != audit["original"]["sha256"]:
            raise ValueError(f"projection mismatch for {model}")
        panels[filename] = data
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, data in panels.items():
        with (args.output / filename).open("xb") as out:
            with gzip.GzipFile(filename="", fileobj=out, mode="wb", compresslevel=9, mtime=0) as z:
                z.write(data)
        print(
            filename,
            data.count(b"\n"),
            "rows, uncompressed SHA-256",
            hashlib.sha256(data).hexdigest(),
        )


if __name__ == "__main__":
    main()
