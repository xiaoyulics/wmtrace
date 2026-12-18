"""Synthetic example with a real random-key null. No external dependencies."""

from hashlib import blake2b
import secrets
from pathlib import Path

from wmtrace import capture, run, render_html


def keygen():
    return secrets.token_bytes(16)


def score(ids, key):
    # A toy greenlist. This hash convention is specific to this example.
    result = [None]
    for a, b in zip(ids, ids[1:]):
        code = blake2b(f"{a}/{b}".encode(), key=key, digest_size=1).digest()[0]
        result.append(int(code < 64))
    return result


if __name__ == "__main__":
    tokens = [11, 7, 4, 6, 5, 10, 6, 8, 3, 99] * 8
    trace = capture(
        tokens,
        score,
        key=keygen(),
        sample_key=keygen,
        draws=999,
        center=0.25,
        scale=(0.25 * 0.75) ** 0.5,
        order=2,
        metadata={"key_law": "iid 16 bytes", "fixture": "synthetic bigrams"},
    )
    trace.save("custom.wmtrace.json")
    Path("custom.html").write_text(render_html(trace), encoding="utf-8")
    print(run(trace))
