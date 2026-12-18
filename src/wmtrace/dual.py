"""TRACE for agent trajectories, Gao et al., arXiv:2607.08400, Algorithms 1 & 2.

See docs/trace-agent.md for the wire format, null and trust boundary. This
is a wmtrace profile of the paper. Detection requires no model or logits.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import random
from collections.abc import Iterable, Mapping


def _identifier(value, name):
    if not isinstance(value, str) or not value:
        raise ValueError(f"expected a nonempty string for {name}")
    return value


def _check_group(group):
    if not isinstance(group, Mapping):
        raise ValueError("expected an action and an observation list")
    _identifier(group.get("action"), "action")
    obs = group.get("observations")
    if not isinstance(obs, list) or not all(isinstance(o, str) for o in obs):
        raise ValueError("observations must be a list of strings")


def regroup(records: Iterable[Mapping]) -> list[dict]:
    """Recover group boundaries from dec / obs tags alone, retaining empty groups."""
    groups = []
    for record in records:
        if not isinstance(record, Mapping) or not isinstance(record.get("content"), str):
            raise ValueError("expected a tagged record with string content")
        value = record["content"]
        if record.get("role") == "dec":
            groups.append({"action": _identifier(value, "action"), "observations": []})
        elif record.get("role") == "obs" and groups:
            groups[-1]["observations"].append(value)
        else:
            raise ValueError("expected a decision followed by zero or more observations")
    return groups


def records(groups: Iterable[Mapping]) -> list[dict]:
    """Export visible log records. Execution metadata stays with the verifier."""
    result = []
    for group in groups:
        _check_group(group)
        result.append({"role": "dec", "content": group["action"]})
        result.extend({"role": "obs", "content": o} for o in group["observations"])
    return result


def _unpack(trajectory):
    if not isinstance(trajectory, Mapping):
        raise ValueError("expected a trajectory")
    qid = _identifier(trajectory.get("qid"), "qid")
    if ("records" in trajectory) == ("groups" in trajectory):
        raise ValueError("provide exactly one of records and groups")
    if "records" in trajectory:
        groups = regroup(trajectory["records"])
    else:
        groups = trajectory["groups"]
        if not isinstance(groups, list):
            raise ValueError("groups must be a list")
        for group in groups:
            _check_group(group)
    effective = trajectory.get("effective")
    if (
        not isinstance(effective, list)
        or len(effective) != len(groups)
        or any(type(b) is not bool for b in effective)
    ):
        raise ValueError("expected one trusted effectiveness flag per executed decision")
    return qid, groups, effective


def rewrite(trajectory: Mapping, actions: Mapping[int, str]) -> dict:
    """Replace observed action IDs at zero-based indices, keeping the skeleton fixed."""
    qid, groups, effective = _unpack(trajectory)
    if any(type(i) is not int or not 0 <= i < len(groups) for i in actions):
        raise ValueError("invalid decision index")
    output = [
        {
            "action": _identifier(actions.get(i, g["action"]), "action"),
            "observations": list(g["observations"]),
        }
        for i, g in enumerate(groups)
    ]
    return {"qid": qid, "groups": output, "effective": effective.copy()}


def delete(trajectory: Mapping, rate: float, seed: int) -> dict:
    """Drop each observation independently. Every decision survives."""
    if type(rate) not in (float, int) or not 0 <= rate <= 1:
        raise ValueError("rate must be in [0, 1]")
    rng = random.Random(seed)
    output = rewrite(trajectory, {})
    for group in output["groups"]:
        group["observations"] = [o for o in group["observations"] if rng.random() >= rate]
    return output


def _encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _hash(data):
    return hashlib.sha512(data).digest()


def _draw(key, nonce):
    # Midpoints of 2**52 equal bins. Both endpoints stay strictly inside (0, 1).
    bits = int.from_bytes(hmac.digest(key, nonce, "sha512")[:8], "big") >> 12
    return (bits + 0.5) * 2**-52


def _logsum(terms):
    peak = max(terms)
    return min(0.0, peak + math.log(math.fsum(math.exp(t - peak) for t in terms)))


def _selection(scores):
    n = len(scores)
    x = math.fsum(scores)
    # Integer-shape Gamma survival via Poisson CDF. Avoid factorial overflow.
    if n and x:
        lx = math.log(x)
        log_p = _logsum([j * lx - math.lgamma(j + 1) - x for j in range(n)])
    else:
        log_p = 0.0
    z = (x - n) / math.sqrt(n) if n else None
    return {"n": n, "x": x, "z": z, "p": math.exp(log_p), "log_p": log_p}


def _tally(n, x):
    # Inclusive upper tail, Binomial(n, 1/2). Outside {1, 2} counts as a miss.
    if x == 0:
        p, log_p = 1.0, 0.0
    elif x == n:
        p, log_p = 2.0**-n, -n * math.log(2)
    elif n <= 1024:
        # Avoid rounding the decision away from the inclusive boundary.
        term = numerator = 1
        for j in range(1, n - x + 1):
            term = term * (n - j + 1) // j
            numerator += term
        p = numerator / (1 << n)
        log_p = math.log(p)
    else:
        offset = math.lgamma(n + 1) - n * math.log(2)
        log_p = _logsum(
            [offset - math.lgamma(j + 1) - math.lgamma(n - j + 1) for j in range(x, n + 1)]
        )
        p = math.exp(log_p)
    z = (2 * x - n) / math.sqrt(n) if n else None
    return {"n": n, "x": x, "z": z, "p": p, "log_p": log_p}


class DualTrace:
    """Two independent byte keys. Only the visible log sees tally augmentation.

    The default key window includes redundant records. Set coupled=False on
    both embedder and verifier for the genuine-action window of Appendix E.
    """

    def __init__(self, selection_key: bytes, tally_key: bytes, *, coupled: bool = True):
        if any(not isinstance(k, bytes) or not k for k in (selection_key, tally_key)):
            raise ValueError("provide two nonempty byte keys")
        if selection_key == tally_key:
            raise ValueError("selection and tally require independent keys")
        if type(coupled) is not bool:
            raise ValueError("coupled must be a boolean")
        self._key = selection_key
        self._tally_key = _hash(tally_key)
        self.coupled = coupled

    def _context(self, previous):
        identities = None  # bootstrap differs from a group with all observations deleted
        if previous is not None:
            _check_group(previous)
            count = len(previous["observations"]) if self.coupled else 1
            identities = [previous["action"]] * count
        return _hash(_encode(identities) + self._key)

    def select(
        self,
        probabilities: Mapping[str, float],
        previous: Mapping | None = None,
        *,
        selection: bool = True,
        rng: random.Random | None = None,
    ) -> str:
        """Run a keyed exponential race over actions. Weights need not sum to one.

        All-zero weights use the uniform fallback. For the unmarked selection
        ablation supply selection=False and a seeded, caller-owned RNG.
        """
        if not isinstance(probabilities, Mapping) or not probabilities:
            raise ValueError("provide at least one admissible action")
        if type(selection) is not bool or (not selection and rng is None):
            raise ValueError("selection must be boolean and unmarked selection requires rng")
        for action, p in probabilities.items():
            _identifier(action, "action")
            if type(p) not in (float, int) or not math.isfinite(p) or p < 0:
                raise ValueError("action weights must be finite and nonnegative")
        ctx = self._context(previous)
        uniform = not any(probabilities.values())
        clocks = []
        for action in sorted(probabilities):
            p = 1.0 if uniform else probabilities[action]
            if p:
                r = (
                    _draw(ctx, action.encode("utf-8"))
                    if selection
                    else (rng.getrandbits(52) + 0.5) * 2**-52
                )
                clocks.append((math.log(-math.log(r)) - math.log(p), action))
        return min(clocks)[1]

    def target(self, qid: str, index: int) -> int:
        """Keyed target for zero-based index. The paper numbers decisions from one."""
        _identifier(qid, "qid")
        if type(index) is not int or index < 0:
            raise ValueError("index must be a nonnegative integer")
        return 1 + int(_draw(self._tally_key, _hash(_encode([qid, index + 1]))) >= 0.5)

    def group(
        self,
        qid: str,
        index: int,
        action: str,
        observation: str,
        *,
        admissible: bool = True,
        tally: bool = True,
    ) -> dict:
        """Log the result of one completed action. Never execute a second call."""
        if type(admissible) is not bool or type(tally) is not bool:
            raise ValueError("admissible and tally must be booleans")
        group = {"action": action, "observations": [observation]}
        _check_group(group)
        if self.target(qid, index) == 2 and tally and admissible:
            group["observations"].append(observation)
        return group

    def detect(
        self, trajectories: Iterable[Mapping], alpha: float = 0.01, *, details: bool = True
    ) -> dict:
        """Pool evidence under a *single* key pair, retaining first effective occurrences.

        Supply qid, records (or groups), and trusted effective flags separately
        for each trajectory. Only use details=True in a private audit.
        """
        if type(alpha) not in (float, int) or not 0 < alpha < 1:
            raise ValueError("alpha must lie strictly between zero and one")
        seen_selection, seen_tally = set(), set()
        scores, rows = [], []
        hits = total = 0
        for trajectory in trajectories:
            qid, groups, effective = _unpack(trajectory)
            previous = None
            for index, (group, eligible) in enumerate(zip(groups, effective)):
                action = group["action"]
                k = len(group["observations"])
                ctx = self._context(previous)
                point = (ctx, action)
                target = self.target(qid, index)
                hit = k == target
                phi = -math.log1p(-_draw(ctx, action.encode("utf-8")))
                selection_used = eligible and point not in seen_selection
                tally_used = eligible and (qid, index) not in seen_tally
                if selection_used:
                    seen_selection.add(point)
                    scores.append(phi)
                if tally_used:
                    seen_tally.add((qid, index))
                    hits += hit
                total += eligible
                if details:
                    rows.append(
                        {
                            "qid": qid,
                            "index": index,
                            "action": action,
                            "k": k,
                            "target": target,
                            "hit": hit,
                            "phi": phi,
                            "effective": eligible,
                            "selection_used": selection_used,
                            "tally_used": tally_used,
                        }
                    )
                previous = group  # even an ineligible decision sets the next window
        selection = _selection(scores)
        tally = _tally(len(seen_tally), hits)
        log_p = min(0.0, math.log(2) + min(selection["log_p"], tally["log_p"]))
        p = min(1.0, 2 * min(selection["p"], tally["p"]))
        result = {
            "effective": total,
            "selection": selection,
            "tally": tally,
            "alpha": alpha,
            "p": p,
            "log_p": log_p,
            "reject": p <= alpha,
        }
        if details:
            result["rows"] = rows
        return result
