"""Orchestrate the local wmprove binary for a fixed ZK-Bind detector policy."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import subprocess

from . import zkbind
from .poseidon import P, permute

_PUBLIC = ("commitment", "digest", "threshold", "verdict", "proof")
_FIELDS = set(_PUBLIC) | {"n", "verified", "bytes", "vk_sha256"}
_MAX_N = 1024


def _size(n):
    if type(n) is not int or not 1 <= n <= _MAX_N:
        raise ValueError(f"expected 1 to {_MAX_N} unique bigrams")
    return n


def commitment(sk, blind):
    """Commit to a BN254 scalar key with an independent random blinding scalar."""
    return str(permute(sk, blind, 0)[0])


def _run(binary, action, n, keys, payload=None):
    # Keep witnesses off argv, disk and error messages.
    result = subprocess.run(
        [binary, action, str(n), str(keys)],
        input=json.dumps(payload).encode() if payload is not None else b"",
        capture_output=True,
    )
    if result.returncode:
        raise RuntimeError(f"wmprove {action} failed with status {result.returncode}")
    try:
        response = json.loads(result.stdout)
    except ValueError:
        response = None
    if type(response) is not dict:
        raise RuntimeError(f"invalid response to wmprove {action}")
    return response


def _vk_hash(n, keys):
    return hashlib.sha256((Path(keys) / f"{n}.vk").read_bytes()).hexdigest()


def setup(n, keys, *, binary="wmprove"):
    """Create a local research setup for a particular unique bigram count."""
    _size(n)
    directory = Path(keys)
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    if any((directory / f"{n}.{ext}").exists() for ext in ("pk", "vk")):
        raise FileExistsError(f"keys already present for n={n}")
    result = _run(binary, "setup", n, directory)
    if (
        result.get("n") != n
        or type(result.get("constraints")) is not int
        or result.get("vk_sha256") != _vk_hash(n, directory)
        or not (directory / f"{n}.pk").is_file()
    ):
        raise RuntimeError("wmprove setup returned inconsistent keys")
    return result


def _valid_encoding(bundle):
    proof, size = bundle.get("proof"), bundle.get("bytes")
    if type(proof) is not str or type(size) is not int or size != 128:
        return False
    if len(proof) != 4 * ((size + 2) // 3):
        return False
    try:
        raw = base64.b64decode(proof, validate=True)
    except ValueError:
        return False
    return len(raw) == size and base64.b64encode(raw).decode() == proof


def prove(tokens, sk, blind, keys, *, binary="wmprove"):
    """Prove a response decision and return only public data."""
    tokens = tuple(tokens)
    pairs = zkbind.windows(tokens)
    n = _size(len(pairs))
    vk_hash = _vk_hash(n, keys)
    result = zkbind.detect(tokens, sk)
    public = dict(
        commitment=commitment(sk, blind),
        digest=str(result["h_doc"]),
        threshold=result["tau_base"],
        verdict=result["verdict"],
    )
    private = dict(sk=str(sk), blind=str(blind), pairs=pairs)
    reply = _run(binary, "prove", n, keys, {**public, **private})
    if (
        reply.get("n") != n
        or reply.get("verified") is not True
        or reply.get("vk_sha256") != vk_hash
        or not _valid_encoding(reply)
    ):
        raise RuntimeError("wmprove failed proof self-checks")
    return dict(
        **public, n=n, vk_sha256=vk_hash, verified=True, proof=reply["proof"], bytes=reply["bytes"]
    )


def verify(tokens, bundle, commitment, keys, *, binary="wmprove"):
    """Verify against independent token IDs, a public epoch commitment and trusted keys."""
    if type(bundle) is not dict or set(bundle) != _FIELDS or not _valid_encoding(bundle):
        return False
    if (
        type(commitment) is not str
        or not 1 <= len(commitment) <= 77
        or not commitment.isascii()
        or not commitment.isdecimal()
        or int(commitment) >= P
        or str(int(commitment)) != commitment
        or bundle["commitment"] != commitment
        or bundle["verified"] is not True
        or type(bundle["verdict"]) is not int
        or bundle["verdict"] not in (0, 1)
        or type(bundle["n"]) is not int
        or type(bundle["threshold"]) is not int
    ):
        return False
    try:
        tokens = tuple(tokens)
        n = _size(len(zkbind.windows(tokens)))
    except (TypeError, ValueError):
        return False
    if n != bundle["n"]:
        return False
    try:
        vk_hash = _vk_hash(n, keys)
    except FileNotFoundError:
        return False
    if (
        bundle["vk_sha256"] != vk_hash
        or bundle["digest"] != str(zkbind.document_hash(tokens))
        or bundle["threshold"] != zkbind.threshold(n)
    ):
        return False
    try:
        response = _run(binary, "verify", n, keys, {k: bundle[k] for k in _PUBLIC})
    except RuntimeError:
        return False
    return response.get("verified") is True and response.get("vk_sha256") == vk_hash
