"""Fixed-key audits for frozen detector scores, using only the standard library."""

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral, Real


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is outside the float range") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _log_tail(n, k, log_choose, log_p, log_q):
    """Log P(Bin(n,p) <= k) when k <= np. Sum down from the largest mass."""
    log_mass = math.fsum((log_choose, k * log_p, (n - k) * log_q))
    term = total = 1.0
    odds = math.exp(log_q - log_p)
    for i in range(k, 0, -1):
        term *= i / (n - i + 1) * odds
        if total + term == total:
            break
        total += term
    return log_mass + math.log(total)


def _fpr_upper(fp, n, log_alpha):
    """Invert the binomial lower tail for a one-sided Clopper–Pearson bound."""
    if n == 0:
        return None
    if fp == n:
        return 1.0
    if fp == 0:
        return -math.expm1(log_alpha / n)

    # For p below the empirical rate, compare the complementary tail.
    # This keeps the series decreasing even for low requested confidence.
    log_confidence = math.log(-math.expm1(log_alpha))
    if min(fp, n - fp) <= 128:
        log_choose = math.log(math.comb(n, fp))
    else:
        log_choose = math.lgamma(n + 1) - math.lgamma(fp + 1) - math.lgamma(n - fp + 1)
    log_next = log_choose + math.log((n - fp) / (fp + 1))
    lo, hi = 0.0, 1.0
    while True:
        p = (lo + hi) / 2
        if p == lo or p == hi:
            return hi
        log_p, log_q = math.log(p), math.log1p(-p)
        if p * n >= fp:
            too_low = _log_tail(n, fp, log_choose, log_p, log_q) > log_alpha
        else:
            too_low = _log_tail(n, n - fp - 1, log_next, log_q, log_p) < log_confidence
        if too_low:
            lo = p
        else:
            hi = p


def _needed(log_alpha, target):
    # Keep the quotient representable even for very small positive targets.
    ratio = Fraction(log_alpha) / Fraction(math.log1p(-target))
    n = math.ceil(ratio)
    # Check the same floating-point bound we report near an integer cutoff.
    if n <= 2**53:
        if n > 1 and _fpr_upper(0, n - 1, log_alpha) <= target:
            return n - 1
        if _fpr_upper(0, n, log_alpha) > target:
            return n + 1
    return n


@dataclass
class _Counts:
    negatives: int = 0
    positives: int = 0
    fp: int = 0
    tp: int = 0


def audit_scores(
    rows: Iterable[Mapping[str, object]],
    *,
    threshold: float,
    target: float = 0.01,
    confidence: float = 0.95,
) -> dict:
    """Audit score >= threshold on held-out, independently sampled documents.

    Rows contain id, key_id, label (0/1), score and optionally group.
    FPR upper bounds cover the observed key/group family simultaneously
    under the assumptions in docs/risk.md. TPR is descriptive only.
    """
    threshold = _finite(threshold, "threshold")
    target = _finite(target, "target")
    confidence = _finite(confidence, "confidence")
    if not 0 < target < 1 or not 0 < confidence < 1:
        raise ValueError("target and confidence must each be strictly between 0 and 1")

    seen = set()
    counts = defaultdict(_Counts)
    for index, row in enumerate(rows, 1):
        if not isinstance(row, Mapping):
            raise ValueError(f"row {index} must be a mapping")
        doc, key, group = row.get("id"), row.get("key_id"), row.get("group", "all")
        for field, value in (("id", doc), ("key_id", key), ("group", group)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"row {index} requires a nonblank string for {field}")
        if (key, doc) in seen:
            raise ValueError(f"row {index} has a duplicate (key_id, id) pair")
        seen.add((key, doc))
        label = row.get("label")
        if isinstance(label, bool) or not isinstance(label, Integral) or label not in (0, 1):
            raise ValueError(f"row {index} requires integer label 0 or 1")
        flagged = _finite(row.get("score"), f"row {index} score") >= threshold
        cell = counts[key, group]
        if label:
            cell.positives += 1
            cell.tp += flagged
        else:
            cell.negatives += 1
            cell.fp += flagged

    if not counts:
        raise ValueError("at least one score row is required")
    log_alpha = math.log1p(-confidence) - math.log(len(counts))
    cells = []
    for (key, group), c in sorted(counts.items()):
        upper = _fpr_upper(c.fp, c.negatives, log_alpha)
        cells.append(
            {
                "key_id": key,
                "group": group,
                "negatives": c.negatives,
                "positives": c.positives,
                "fp": c.fp,
                "tp": c.tp,
                "fpr": c.fp / c.negatives if c.negatives else None,
                "tpr": c.tp / c.positives if c.positives else None,
                "fpr_upper": upper,
                "supports_target": upper is not None and upper <= target,
            }
        )
    return {
        "threshold": threshold,
        "target": target,
        "confidence": confidence,
        "n_cells": len(cells),
        "per_cell_alpha": (1 - confidence) / len(cells),
        "zero_fp_required": _needed(log_alpha, target),
        "supports_target": all(cell["supports_target"] for cell in cells),
        "cells": cells,
    }
