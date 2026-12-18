"""TrajMark reference state machine for canonical visible coding-agent actions.

See docs/trajmark.md for this adapter's wire format and limits. Only release
session.events. Detailed diagnostics belong inside the trusted verifier.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import unicodedata
from collections import defaultdict
from fractions import Fraction
from typing import Callable, Iterable, Mapping

PROFILE = "wmtrace.trajmark/1"
READS = {
    "EXPLORE": ("dir", "meta", "tree", "files"),
    "SEARCH": ("content", "name", "symbol", "import"),
    "LOCATE": ("range", "whole", "head", "tail"),
}
Q6 = {family: codes[:2] for family, codes in READS.items()}
Q12 = tuple(code for codes in READS.values() for code in codes)
CRITICAL = frozenset(("GENERATE_FIX", "REFACTOR", "RUN_TESTS", "REPRODUCE"))
_STATUS = ("success", "failed", "unknown")
Executor = Callable[[dict], str]


def _key(value):
    if isinstance(value, str):
        value = value.encode("utf-8")
    if not isinstance(value, bytes) or not value:
        raise ValueError("A nonempty TrajMark key is required")
    return value


def _label(value):
    if type(value) is not int or not 0 <= value < 64:
        raise ValueError("Expected a six-bit integer label (0..63)")
    return value


def _parameters(rate, threshold=3.09):
    for name, value in [("rate", rate), ("threshold", threshold)]:
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if rate > 1:
        raise ValueError("rate must be at most one")


def _encode(x):
    """Injective typed encoding with byte lengths, including nested sequences."""
    if x is None:
        tag, data = b"n", b""
    elif type(x) is int:
        tag, data = b"i", str(x).encode("ascii")
    elif isinstance(x, str):
        tag, data = b"s", x.encode("utf-8")
    elif isinstance(x, bytes):
        tag, data = b"b", x
    elif isinstance(x, (list, tuple)):
        tag, data = b"l", b"".join(map(_encode, x))
    else:
        raise TypeError("Unknown field type")
    return tag + len(data).to_bytes(8, "big") + data


def _mac(key, domain, *fields):
    return hmac.digest(key, _encode((PROFILE, domain, *fields)), "sha256")


def _basename(path):
    if not path:
        return None
    parts = path.replace("\\", "/").split("/")
    if not parts[0] or not parts[-1] or parts[-1] == "." or ".." in parts:
        return None
    if ":" in parts[0] or "\x00" in path:
        return None
    return unicodedata.normalize("NFC", parts[-1].lower())


def _slot(action, seen):
    if action["class"] in READS:
        name = _basename(action["target"])
        if name and name not in seen:
            seen.add(name)
            return name
    return None


def _equation(key, family, name, rate):
    draw = int.from_bytes(_mac(key, "owner-select", name)[:8], "big")
    num, den = float(rate).as_integer_ratio()
    if draw * den >= num << 64:
        return None
    counter = 0
    while True:
        row = _mac(key, "owner-row", name, counter)[-1] & 63
        if row:
            break
        counter += 1
    mask = _mac(key, "owner-mask", name)[-1] & 1
    orientation = _mac(key, "owner-orient", family, name)[-1] & 1
    return row, mask ^ orientation


def _dot(row, label):
    return bin(row & label).count("1") % 2


def _canonical(action):
    if not isinstance(action, Mapping) or not isinstance(action.get("class"), str):
        raise ValueError("A visible action needs a string class")
    record = {field: action.get(field) for field in ("class", "subtype", "target")}
    if any(v is not None and not isinstance(v, str) for v in record.values()):
        raise ValueError("Expected strings or null for subtype and target")
    status = action.get("status")
    record["status"] = status if status in _STATUS else "unknown"
    if action.get("header") == "finish":
        record["header"] = "finish"
    return record


def _read(action):
    code = action["subtype"]
    return code if code in READS.get(action["class"], ()) else None


class _Chain:
    """Shared causal transitions for online execution and public replay."""

    def __init__(self, key):
        self.key = key
        self.counts = [0] * 12
        self.critical = []
        self.prev_critical = False
        self.digests = []
        self.ordinary = []
        self.groups = []

    def append(self, action):
        code = _read(action)
        if code:
            self.counts[Q12.index(code)] += 1
        critical = action["class"] in CRITICAL
        if critical:
            self.critical.append((len(self.critical), action["class"], _basename(action["target"])))
        boundary = critical and not self.prev_critical
        self.prev_critical = critical
        if not boundary:
            return ()
        return ("ordinary", "group") if len(self.ordinary) % 2 else ("ordinary",)

    def expect(self, role):
        m, g = len(self.ordinary), len(self.groups)
        prev = self.ordinary[-1] if m else "GENESIS"
        payload = self.counts, self.critical
        if role == "ordinary":
            number, fields = m + 1, (m + 1, prev, payload)
        elif role == "group":
            number, fields = g + 1, (g + 1, *self.digests[-2:], *self.ordinary[-2:])
        else:
            state = _encode((self.digests, self.ordinary, self.groups))
            number, fields = 1, (m, g, prev, hashlib.sha256(state).digest(), payload)
        digest = _mac(self.key, role, *fields)
        return number, digest, Q12[int.from_bytes(digest, "big") % 12]

    def advance(self, role, digest, observed):
        if role == "ordinary":
            self.digests.append(digest)
            self.ordinary.append(observed)
            self.counts = [0] * 12
            self.critical = []
        elif role == "group":
            self.groups.append(observed)


class TrajMark:
    """Online wrapper. Each step executes the rewritten request, then scheduled seals.

    Pass owner=None for integrity only, integrity=False for owner only, or
    disable both for a separate unmarked control. Call finish exactly once.
    """

    def __init__(self, key, owner=63, *, rate=0.30, integrity=True, seal_target="README.md"):
        _parameters(rate)
        if type(integrity) is not bool:
            raise ValueError("integrity must be boolean")
        if not isinstance(seal_target, str) or not _basename(seal_target):
            raise ValueError("seal_target must be a repository file")
        self._key = _key(key)
        self._owner = None if owner is None else _label(owner)
        self._rate = rate
        self._seal_target = seal_target
        self._seen = set()
        self._chain = _Chain(self._key) if integrity else None
        self._events = []
        self._closed = False

    @property
    def events(self) -> list[dict]:
        """Snapshot of only public fields, in execution order."""
        return [e.copy() for e in self._events]

    def _execute(self, action, execute):
        event = _canonical(action)
        status = execute(action.copy())
        if status not in _STATUS:
            raise ValueError("Executor must return success, failed, or unknown")
        event["status"] = status
        self._events.append(event)

    def _seal(self, role, execute):
        _, digest, code = self._chain.expect(role)
        family = next(f for f, codes in READS.items() if code in codes)
        request = {"class": family, "subtype": code, "target": self._seal_target}
        if role == "terminal":
            request["header"] = "finish"
        self._execute(request, execute)
        self._chain.advance(role, digest, code)

    def step(self, action: Mapping, execute: Executor) -> list[dict]:
        """Run one proposal. Extra request fields reach the executor verbatim."""
        if self._closed:
            raise RuntimeError("Closed, interrupted or reentrant TrajMark session")
        event = _canonical(action)
        if "header" in action or "status" in action:
            raise ValueError("Only unexecuted proposals without header or status are admitted")
        family = event["class"]
        if family in READS and not _read(event):
            raise ValueError(f"Unknown READ subtype for {family}")
        self._closed = True  # An interrupted callback cannot safely be retried.
        start = len(self._events)
        request = dict(action)
        name = _slot(event, self._seen)
        if name and self._owner is not None:
            equation = _equation(self._key, family, name, self._rate)
            if equation:
                row, flip = equation
                request["subtype"] = Q6[family][_dot(row, self._owner) ^ flip]
        self._execute(request, execute)
        if self._chain:
            for role in self._chain.append(self._events[-1]):
                self._seal(role, execute)
        self._closed = False
        return [e.copy() for e in self._events[start:]]

    def finish(self, execute: Executor) -> list[dict]:
        """Execute an explicit terminal READ even when the suffix is empty."""
        if self._closed:
            raise RuntimeError("Closed, interrupted or reentrant TrajMark session")
        self._closed = True
        if self._chain:
            self._seal("terminal", execute)
            return [self._events[-1].copy()]
        return []


def _replay(records, key):
    chain = _Chain(key)
    roles, natural = [], []
    cursor = start = pair_start = 0

    def consume(role):
        nonlocal cursor, start, pair_start
        number, digest, expected = chain.expect(role)
        issues = []
        if cursor < len(records):
            event = records[cursor]
            observed = _read(event) or "INVALID"
            status = event["status"]
            if observed != expected:
                issues.append("wrong_class" if observed == "INVALID" else "wrong_subtype")
            if status != "success":
                issues.append(status)
            if ("header" in event) != (role == "terminal"):
                issues.append("wrong_header")
        else:
            observed, status = "MISSING", "unknown"
            issues.append("missing")
        roles.append(
            dict(
                role=role,
                ordinal=number,
                index=cursor,
                start=pair_start if role == "group" else start,
                end=cursor,
                expected=expected,
                observed=observed,
                status=status,
                issues=issues,
            )
        )
        chain.advance(role, digest, observed)
        cursor += int(cursor < len(records))
        start = cursor
        if role == "group":
            pair_start = cursor

    while cursor < len(records) and "header" not in records[cursor]:
        event = records[cursor]
        natural.append(cursor)
        cursor += 1
        for role in chain.append(event):
            consume(role)
    consume("terminal")
    for i in range(cursor, len(records)):
        event = records[i]
        roles.append(
            dict(
                role="trailing",
                ordinal=i - cursor + 1,
                index=i,
                start=i,
                end=i,
                expected=None,
                observed=_read(event),
                status=event["status"],
                issues=["trailing"],
            )
        )
    return roles, natural


def verify(events: Iterable[Mapping], key) -> dict:
    """Independently replay Q12 from visible records and localize every alarm."""
    records = [_canonical(e) for e in events]
    roles, natural = _replay(records, _key(key))
    alarms = [r for r in roles if r["issues"]]
    return dict(
        profile=PROFILE,
        decision="ALARM" if alarms else "CLEAN",
        roles=roles,
        alarms=alarms,
        natural=natural,
    )


def compare(clean: Iterable[Mapping], edited: Iterable[Mapping], key) -> dict:
    """Compute paired-clean alarms before looking at any annotated edit sites.

    Regions are mapped by role and ordinal to inclusive clean coordinates.
    An extra role has no corresponding clean region. A terminal mismatch can
    also arise from upstream history even if its suffix is unmodified.
    """
    baseline, trial = verify(clean, key), verify(edited, key)
    reference = {(r["role"], r["ordinal"]): r for r in baseline["roles"]}
    new_alarms, regions = [], []
    for alarm in trial["alarms"]:
        old = reference.get((alarm["role"], alarm["ordinal"]))
        issues = [issue for issue in alarm["issues"] if not old or issue not in old["issues"]]
        if not issues:
            continue
        new_alarms.append(dict(alarm, issues=issues))
        if old and old["observed"] != "MISSING" and old["role"] != "trailing":
            regions.append(
                dict(
                    role=old["role"],
                    ordinal=old["ordinal"],
                    start=old["start"],
                    end=old["end"],
                    width=old["end"] - old["start"] + 1,
                )
            )
    return dict(
        clean=baseline["decision"],
        edited=trial["decision"],
        detected=bool(new_alarms),
        new_alarms=new_alarms,
        regions=sorted(regions, key=lambda r: r["width"]),
    )


def _rank(rows):
    basis = {}
    for value in rows:
        while value:
            pivot = value.bit_length()
            if pivot not in basis:
                basis[pivot] = value
                break
            value ^= basis[pivot]
    return len(basis)


def _z(h, n):
    return (2 * h - n) / math.sqrt(n) if n else 0.0


def _fixed_claim_bound(n, threshold):
    if not n or threshold > _z(n, n):
        return 0.0
    # Invert the actual floating-point gate, even at a user-supplied cutoff
    # equal to a previously reported z. Direct ceiling can be one hit off.
    low, h = 0, n
    while low < h:
        mid = (low + h) // 2
        if _z(mid, n) < threshold:
            low = mid + 1
        else:
            h = mid
    # Integer binomial tail via symmetry. This is a bound for a predeclared
    # claim with an independent wrong key, never a p-value for the winner.
    total = term = 1
    for i in range(1, n - h + 1):
        term = term * (n - i + 1) // i
        total += term
    return total / (1 << n)


def attribute(
    batch: Iterable[Iterable[Mapping]], key, claim=63, *, rate=0.30, threshold=3.09, integrity=True
) -> dict:
    """Replay a predeclared, same-key batch and score all 64 deployment labels."""
    key = _key(key)
    _label(claim)
    _parameters(rate, threshold)
    if type(integrity) is not bool:
        raise ValueError("integrity must be boolean")
    votes = defaultdict(lambda: [0, 0])
    basenames = set()
    for stream in batch:
        events = [_canonical(e) for e in stream]
        natural = _replay(events, key)[1] if integrity else range(len(events))
        seen = set()
        for i in natural:
            event = events[i]
            name = _slot(event, seen)
            if not name:
                continue
            family, code = event["class"], event["subtype"]
            if code not in Q6[family]:
                continue
            equation = _equation(key, family, name, rate)
            if equation:
                row, flip = equation
                bit = Q6[family].index(code) ^ flip
                votes[(name, row)][bit] += 1
        basenames.update(seen)
    retained = [(row, int(b > a)) for (_, row), (a, b) in votes.items() if a != b]
    n = len(retained)
    rank = _rank(row for row, _ in retained)
    distance = min(sum(_dot(row, v) for row, _ in retained) for v in range(1, 64))
    scores = [sum(_dot(row, w) == bit for row, bit in retained) for w in range(64)]
    runner_up, best = sorted(scores)[-2:]
    margin = best - runner_up
    z = _z(best, n)
    claim_z = _z(scores[claim], n)
    owner = scores.index(best) if rank == 6 and margin and z >= threshold else None
    decision = "ABSTAIN" if owner is None else ("ACCEPT" if owner == claim else "REJECT")
    return dict(
        profile=PROFILE,
        decision=decision,
        claim=claim,
        owner=owner,
        threshold=threshold,
        rate=rate,
        basenames=len(basenames),
        retained=n,
        ties=len(votes) - n,
        rank=rank,
        distance=distance,
        margin=margin,
        scores=scores,
        claim_hits=scores[claim],
        claim_z=claim_z,
        z=z,
        fixed_claim_bound=_fixed_claim_bound(n, threshold),
    )


def capacity(basenames: int, *, rate=0.30, threshold=3.09) -> dict:
    """Frozen-pool probabilities of full rank and clean acceptance (paper Eq. 21)."""
    _parameters(rate, threshold)
    if type(basenames) is not int or basenames < 0:
        raise ValueError("basenames must be a nonnegative integer")
    minimum = max(6, math.ceil(Fraction(threshold) ** 2))
    if minimum <= 2**52:
        if _z(minimum, minimum) < threshold:
            minimum += 1
        elif minimum > 6 and _z(minimum - 1, minimum - 1) >= threshold:
            minimum -= 1
    # The selection grid is discrete, which matters below a 2^-64 threshold.
    probability = math.ceil(Fraction(rate) * (1 << 64)) / (1 << 64)
    ranks = [1.0] + [0.0] * 6
    full = accept = 0.0
    n = basenames
    for m in range(n + 1):
        if probability in (0, 1):
            mass = float(m == n * probability)
        else:
            mass = math.exp(
                math.lgamma(n + 1)
                - math.lgamma(m + 1)
                - math.lgamma(n - m + 1)
                + m * math.log(probability)
                + (n - m) * math.log1p(-probability)
            )
        full += mass * ranks[6]
        if m >= minimum:
            accept += mass * ranks[6]
        # A rank-r span contains 2**r - 1 of the 63 possible nonzero rows.
        for r in range(5, -1, -1):
            gain = ranks[r] * (64 - (1 << r)) / 63
            ranks[r + 1] += gain
            ranks[r] -= gain
    return dict(
        basenames=n,
        minimum=minimum,
        rate=rate,
        threshold=threshold,
        full_rank=min(1.0, full),
        accept=min(1.0, accept),
    )
