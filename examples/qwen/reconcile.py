r"""Audit a three-watermark capture against a fresh seven-watermark run.

From a checkout with wmtrace installed, run one model at a time.

    python examples/import_qwen.py --from-bundle --output reference
    python examples/qwen/reconcile.py reference/qwen-05b.jsonl.gz \
        Qwen2.5-0.5B.jsonl.gz --audit audit.json --output combined.jsonl.gz

Omit --output for a comparison only. Both inputs must pass wmtrace.qwen.verify.
Rows are aligned by zero-based prompt index and seed. Metadata, retained first
draws, complete token paths including EOS and every original label must match
exactly. Differences are reported in the audit and leave --output untouched.
The audit is also printed to stdout. Exit codes are 0 for a match, 1 for a
disagreement, 2 for invalid input or an I/O error. SHA-256 values refer to
uncompressed JSONL bytes unless explicitly marked as gzip.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import zlib

from wmtrace import qwen

SHARED = ("plain", "kgw", "unigram", "gamma")
EXTRA = ("sweet", "delta", "dipmark", "synthid")
CONTENT = {"arms", "labels", "first", "first_sha256"}


def _encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _index(path, expected, info):
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    info["sha256"] = _sha(data)
    checked = qwen.verify(paths=[path])
    if len(checked["models"]) != 1:
        raise ValueError("each file must contain exactly one model")
    model = checked["models"][0]
    if checked["sha256"][model["model"]] != info["sha256"]:
        raise ValueError("input changed while reading")
    rows = {}
    for line in data.splitlines():
        record = json.loads(line)
        if set(record["arms"]) != set(expected):
            raise ValueError(f"expected precisely {', '.join(expected)}")
        key = record["prompt_index"], record["seed"]
        if key in rows:
            raise ValueError(f"duplicate cell {key}")
        rows[key] = line
    info.update(
        verified=True,
        rows=len(rows),
        model=model["model"],
        revision=model["revision"],
        first_decisions=checked["first_decisions"],
    )
    return rows


def _example(audit, key, issue, **details):
    if len(audit["examples"]) < 20:
        audit["examples"].append(dict(prompt_index=key[0], seed=key[1], issue=issue, **details))


def _merge(a, b):
    """Select original reference evidence and only the four additional methods."""
    row = {k: v for k, v in a.items() if k not in CONTENT}
    for group in ("arms", "first"):
        row[group] = {
            name: source[group][name]
            for source, names in ((a, SHARED), (b, EXTRA))
            for name in names
        }
    ids = {str(t) for path in row["arms"].values() for t in path}
    labels = {**b["labels"], **a["labels"]}
    row["labels"] = {i: labels[i] for i in ids}
    row["first_sha256"] = _sha(_encode(row["first"]))
    # The independent rerun should be byte-identical under canonical serialization.
    if _encode(row) != _encode(b):
        raise ValueError("reconstructed row differs from independent capture")
    return row


def _compare(original, replica, audit):
    common = sorted(original.keys() & replica.keys())
    missing = sorted(original.keys() - replica.keys())
    extra = sorted(replica.keys() - original.keys())
    audit.update(
        common_cells=len(common),
        missing_cells=len(missing),
        extra_cells=len(extra),
        different_cells=0,
        metadata_mismatches={},
        labels_checked=0,
        label_mismatches=0,
    )
    for key in missing:
        _example(audit, key, "missing cell")
    for key in extra:
        _example(audit, key, "extra cell")
    audit["arms"] = {
        name: dict(
            first_evidence_mismatches=0,
            first_winner_mismatches=0,
            different_paths=0,
            original_tokens=0,
            replica_tokens=0,
            unequal_positions=0,
            unpaired_positions=0,
        )
        for name in SHARED
    }
    data = bytearray()
    for key in common:
        a, b = json.loads(original[key]), json.loads(replica[key])
        different = False
        for field in sorted((a.keys() | b.keys()) - CONTENT):
            if field not in a or field not in b or _encode(a[field]) != _encode(b[field]):
                counts = audit["metadata_mismatches"]
                counts[field] = counts.get(field, 0) + 1
                _example(audit, key, "metadata", field=field)
                different = True
        for name in SHARED:
            stats = audit["arms"][name]
            if _encode(a["first"][name]) != _encode(b["first"][name]):
                stats["first_evidence_mismatches"] += 1
                _example(audit, key, "first evidence", arm=name)
                different = True
            x, y = a["arms"][name], b["arms"][name]
            stats["original_tokens"] += len(x)
            stats["replica_tokens"] += len(y)
            stats["first_winner_mismatches"] += x[0] != y[0]
            if x != y:
                offsets = [i for i, (left, right) in enumerate(zip(x, y)) if left != right]
                stats["different_paths"] += 1
                stats["unequal_positions"] += len(offsets)
                stats["unpaired_positions"] += abs(len(x) - len(y))
                lag = offsets[0] if offsets else min(len(x), len(y))
                _example(audit, key, "token path", arm=name, lag=lag)
                different = True
        for token, label in sorted(a["labels"].items()):
            audit["labels_checked"] += 1
            if b["labels"].get(token) != label:
                audit["label_mismatches"] += 1
                _example(audit, key, "label", token=int(token))
                different = True
        audit["different_cells"] += different
        if not different and not missing and not extra and not audit["different_cells"]:
            data.extend(_encode(_merge(a, b)) + b"\n")
    if missing or extra or audit["different_cells"]:
        audit["status"] = "mismatch"
        return None
    audit.update(status="matched", merged_sha256=_sha(data))
    return bytes(data)


def reconcile(original, replica):
    """Return JSON-ready audit and uncompressed merged bytes, or None on disagreement."""
    audit = dict(
        schema="wmtrace.qwen-reconciliation/1",
        status="invalid",
        examples=[],
        shared_arms=list(SHARED),
        added_arms=list(EXTRA),
    )
    records = {}
    for name, path, arms in (("original", original, SHARED), ("replica", replica, SHARED + EXTRA)):
        info = audit[name] = dict(verified=False)
        try:
            records[name] = _index(Path(path), arms, info)
        except (OSError, EOFError, zlib.error, ValueError) as exc:
            info["error"] = str(exc)
    if len(records) != 2:
        return audit, None
    return audit, _compare(records["original"], records["replica"], audit)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("original", type=Path)
    parser.add_argument("replica", type=Path)
    parser.add_argument("--audit", type=Path, help="write the JSON comparison report")
    parser.add_argument(
        "--output", type=Path, help="write deterministic gzip JSONL only on success"
    )
    args = parser.parse_args(argv)
    paths = [p for p in (args.original, args.replica, args.audit, args.output) if p]
    if len({p.resolve() for p in paths}) != len(paths) or any(
        a.exists() and b.exists() and a.samefile(b) for i, a in enumerate(paths) for b in paths[:i]
    ):
        parser.error("choose distinct input and output files")
    if args.output and not args.output.name.endswith(".jsonl.gz"):
        parser.error("--output must end in .jsonl.gz")
    audit, data = reconcile(args.original, args.replica)
    if data is not None and args.output:
        buffer = io.BytesIO()
        with gzip.GzipFile(filename="", fileobj=buffer, mode="wb", mtime=0, compresslevel=9) as z:
            z.write(data)
        try:
            args.output.write_bytes(buffer.getvalue())
            audit["gzip_sha256"] = _sha(buffer.getvalue())
        except OSError as exc:
            audit.update(status="invalid", error=str(exc))
    if args.audit:
        try:
            args.audit.write_bytes(_encode(audit) + b"\n")
        except OSError as exc:
            audit.update(status="invalid", error=str(exc))
    print(_encode(audit).decode())
    return {"matched": 0, "mismatch": 1, "invalid": 2}[audit["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
