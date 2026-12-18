"""BN254 Poseidon2. Parameters and known-answer vectors from proof/params.

Offline research only. Python arbitrary-precision arithmetic is not constant time.
"""

import json
from pathlib import Path

P = 21888242871839275222246405745257275088548364400416034343698204186575808495617
_PARAMETERS = json.loads(Path(__file__).with_name("poseidon.json").read_text())
_KEYS = {int(t): [tuple(map(int, row)) for row in p["keys"]] for t, p in _PARAMETERS.items()}
_DIAG = tuple(map(int, _PARAMETERS["4"]["diag"]))


def _mix(x):
    if len(x) == 3:
        total = sum(x)
        return [(a + total) % P for a in x]
    a, b, c, d = x
    return [
        (5 * a + 7 * b + c + 3 * d) % P,
        (4 * a + 6 * b + c + d) % P,
        (a + 3 * b + 5 * c + 7 * d) % P,
        (a + b + 4 * c + 6 * d) % P,
    ]


def permute(*state):
    """Apply the reference width 3 or 4 permutation, returning all field elements."""
    t = len(state)
    if t not in _KEYS or any(type(a) is not int or not 0 <= a < P for a in state):
        raise ValueError("Expected three or four canonical BN254 scalar field elements")
    keys = _KEYS[t]
    x = _mix(state)
    for rc in keys[:4]:
        x = _mix([pow(a + b, 5, P) for a, b in zip(x, rc)])
    if t == 3:
        a, b, c = x
        for rc in keys[4:60]:
            a = pow(a + rc[0], 5, P)
            total = a + b + c
            a, b, c = (total + a) % P, (total + b) % P, (total + 2 * c) % P
        x = [a, b, c]
    else:
        a, b, c, d = x
        w, u, v, z = _DIAG
        for rc in keys[4:60]:
            a = pow(a + rc[0], 5, P)
            total = a + b + c + d
            a, b, c, d = (
                (total + w * a) % P,
                (total + u * b) % P,
                (total + v * c) % P,
                (total + z * d) % P,
            )
        x = [a, b, c, d]
    for rc in keys[60:]:
        x = _mix([pow(a + b, 5, P) for a, b in zip(x, rc)])
    return tuple(x)
