"""Compose aligned black-box detector decisions before measuring error."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral

from .risk import _finite, audit_scores


def audit_policy(
    rows,
    *,
    thresholds: Mapping[str, float],
    min_hits: int = 1,
    confidence: float = 0.95,
    target: float = 0.01,
) -> dict:
    """Apply a fixed k-of-m rule, making one decision per independent document.

    Use one key_id per test (e.g., 'key7@512') and the SAME id, label and
    group for a document across tests. Every document must have exactly the
    specified tests. Higher scores are stronger evidence for every test.
    """
    if not isinstance(thresholds, Mapping) or not thresholds:
        raise ValueError("supply a nonempty test-to-threshold mapping")
    if type(min_hits) is not int or not 1 <= min_hits <= len(thresholds):
        raise ValueError("min_hits must be in 1..number of tests")
    cutoffs = {k: _finite(v, "threshold") for k, v in thresholds.items()}
    if any(not isinstance(k, str) or not k.strip() for k in cutoffs):
        raise ValueError("test names must be nonblank strings")
    docs = {}
    for i, row in enumerate(rows, 1):
        if not isinstance(row, Mapping):
            raise ValueError(f"row {i} must be a mapping")
        doc, key, group = row.get("id"), row.get("key_id"), row.get("group", "all")
        if (
            not isinstance(doc, str)
            or not doc.strip()
            or not isinstance(key, str)
            or key not in cutoffs
        ):
            raise ValueError(f"row {i} requires a document id and a declared test")
        label = row.get("label")
        if isinstance(label, bool) or not isinstance(label, Integral) or label not in (0, 1):
            raise ValueError(f"row {i} requires integer label 0 or 1")
        if not isinstance(group, str) or not group.strip():
            raise ValueError(f"row {i} requires a nonblank group")
        flags = docs.setdefault(doc, (label, group, {}))
        if (label, group) != flags[:2] or key in flags[2]:
            raise ValueError(f"repeated test or inconsistent document at row {i}")
        flags[2][key] = _finite(row.get("score"), "score") >= cutoffs[key]

    def decisions():
        for doc, (label, group, flags) in docs.items():
            if len(flags) != len(cutoffs):
                raise ValueError("incomplete test panel for a document")
            yield dict(id=doc, label=label, group=group, key_id="policy", score=sum(flags.values()))

    report = audit_scores(decisions(), threshold=min_hits, target=target, confidence=confidence)
    report["policy"] = dict(min_hits=min_hits, thresholds=cutoffs)
    return report


def rank_threshold(negatives, *, target: float = 0.01) -> float:
    """Inclusive cutoff for a one-sided split rank test using float scores.

    Pass one predeclared statistic per exchangeable negative document, for
    example the maximum over all keys and windows. The next document must
    be exchangeable under the null with the calibration documents.
    """
    import math
    from fractions import Fraction

    target = _finite(target, "target")
    if not 0 < target < 1:
        raise ValueError("target must be strictly between 0 and 1")
    xs = sorted((_finite(v, "score") for v in negatives), reverse=True)
    k = math.floor(Fraction(str(target)) * (len(xs) + 1))
    if k < 1:
        raise ValueError("too few calibration negatives to resolve target")
    # >= nextafter(x, inf) implements > x for finite Python floats.
    cutoff = math.nextafter(xs[k - 1], math.inf)
    if not math.isfinite(cutoff):
        raise ValueError("strict cutoff not representable, rescale scores")
    return cutoff
