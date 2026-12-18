"""Deterministic educational replay of two public-key continuations."""

import json
import math
from pathlib import Path

from .core import Trace, repeat_mask


def bank():
    return json.loads(Path(__file__).with_name("bank.json").read_text(encoding="utf-8"))


def demo(insert=19, *, marked_only=False) -> Trace:
    """Insert a prefix of the marked continuation after token 65 of the clean one."""
    data = bank()
    pair, cut = data["pair"], data["cut"]
    clean, marked = pair["clean"], pair["marked"]
    n, m = len(clean["ids"]), len(marked["ids"])
    if type(insert) is not int or not 0 <= insert <= m:
        raise ValueError(f"insert must be between 0 and {m}")

    def stitch(field):
        a, b = clean[field], marked[field]
        return b if marked_only else a[:cut] + b[:insert] + a[cut:]

    def row(bits):
        a, b, edges = bits[:n], bits[n : n + m], bits[n + m :]
        if marked_only:
            selected = b
        elif not insert:
            selected = a
        else:
            selected = a[:cut] + edges[0] + b[1:insert] + edges[insert] + a[cut + 1 :]
        return [None] + [int(x) for x in selected[1:]]

    gamma = pair["gamma"]
    return Trace(
        [row(bits) for bits in data["rows"]],
        center=gamma,
        scale=math.sqrt(gamma * (1 - gamma)),
        name="hf-lefthash",
        pieces=stitch("pieces"),
        repeats=repeat_mask(stitch("ids")),
        metadata={
            "model": pair["model"],
            "revision": pair["revision"],
            "ngram_order": 2,
            "demo": True,
            "control_seed": data["seed"],
            "marked_span": [0, m] if marked_only else [cut, cut + insert],
            "key_law": "Public HF example key, controls uniform in [1, 2**31-1]. Illustrative ranks only.",
        },
    )
