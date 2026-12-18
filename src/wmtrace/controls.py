"""A deterministic, post-hoc wrong-key check on *fixed* baseline transcripts."""

import hashlib
import math
from functools import lru_cache
import json

from .dual import DualTrace


def control_key(index):
    """Public, domain-separated demonstration keys. Never use as owner secrets."""
    if type(index) is not int or index < 0:
        raise ValueError("expected a nonnegative key index")
    material = hashlib.sha512(f"wmtrace/trace/null/v1/{index}".encode("ascii")).digest()
    return DualTrace(material[:32], material[32:])


def key_sweep(trajectories, count=512, alpha=0.01):
    """Recompute a fixed-log diagnostic, reporting both tails for every key pair."""
    if type(count) is not int or count < 1:
        raise ValueError("expected a positive number of key pairs")
    batch = list(trajectories)
    rows = []
    for i in range(count):
        report = control_key(i).detect(batch, alpha, details=False)
        rows.append(
            dict(
                index=i,
                selection=report["selection"]["p"],
                tally=report["tally"]["p"],
                p=report["p"],
                reject=report["reject"],
            )
        )
    hits = sum(r["reject"] for r in rows)
    rate, z = hits / count, 1.959963984540054
    denom = 1 + z * z / count
    center = (rate + z * z / (2 * count)) / denom
    radius = z * math.sqrt(rate * (1 - rate) / count + (z / (2 * count)) ** 2) / denom
    return dict(
        count=count,
        alpha=alpha,
        hits=hits,
        rate=rate,
        wilson95=[max(0.0, center - radius), min(1.0, center + radius)],
        rows=rows,
    )


@lru_cache(maxsize=2)
def _panel(serialized):
    return json.dumps(key_sweep(json.loads(serialized)), allow_nan=False)


def controls(batch):
    # Memoize only serialized public study data. Callers get fresh objects.
    return json.loads(_panel(json.dumps(batch)))
