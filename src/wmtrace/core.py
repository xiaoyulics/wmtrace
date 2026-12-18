"""Detector-independent traces and whole-search randomization ranks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence


def _number(x):
    return type(x) in (float, int) and math.isfinite(x)


def _canonical(value):
    return json.dumps(
        value, ensure_ascii=True, sort_keys=True, allow_nan=False, separators=(",", ":")
    )


@dataclass(frozen=True)
class Trace:
    """Row 0 is the candidate. Matched reference keys follow. None = excluded token."""

    rows: Sequence[Sequence[Optional[float]]]
    center: float = 0.0
    scale: float = 1.0
    name: str = "custom"
    pieces: Optional[Sequence[str]] = None
    repeats: Optional[Sequence[bool]] = None
    metadata: dict = field(default_factory=dict)
    schema: str = "wmtrace/1"

    def __post_init__(self):
        if self.schema != "wmtrace/1":
            raise ValueError("unsupported schema")
        if not _number(self.center) or not _number(self.scale) or self.scale <= 0:
            raise ValueError("expected finite center and positive finite scale")
        if not isinstance(self.name, str) or not isinstance(self.metadata, dict):
            raise ValueError("name must be a string and metadata an object")
        _canonical(self.metadata)
        if "replay_plan" in self.metadata:
            params = self.metadata["replay_plan"]
            if not isinstance(params, dict) or set(params) - {"deduplicate", "widths"}:
                raise ValueError("invalid replay_plan metadata")
            plan = Plan(**params)
            if plan.deduplicate and self.repeats is None:
                raise ValueError("deduplication needs a repeat mask")
            object.__setattr__(self, "metadata", {**self.metadata, "replay_plan": asdict(plan)})
        rows = tuple(tuple(row) for row in self.rows)
        if len(rows) < 2 or not rows[0] or all(v is None for v in rows[0]):
            raise ValueError("need candidate, >=1 control and >=1 scored position")
        n = len(rows[0])
        for row in rows:
            if len(row) != n or any(
                (v is None) != (base is None) or (v is not None and not _number(v))
                for v, base in zip(row, rows[0])
            ):
                raise ValueError("rows need equal lengths, finite scores and a shared mask")
        object.__setattr__(self, "rows", rows)
        for attr, kind in (("pieces", str), ("repeats", bool)):
            seq = getattr(self, attr)
            if seq is not None:
                if isinstance(seq, str) or len(seq) != n or any(type(v) is not kind for v in seq):
                    raise ValueError(f"invalid {attr} or length mismatch")
                object.__setattr__(self, attr, tuple(seq))

    def to_dict(self):
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    def digest(self):
        """Checksum of Python-normalized payload. Does not certify provenance."""
        return sha256(_canonical(self.to_dict()).encode()).hexdigest()

    def save(self, path):
        Path(path).write_text(_canonical(self.to_dict()) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema") != "wmtrace/1":
            raise ValueError("expected a wmtrace/1 file")
        return cls(**data)


def repeat_mask(ids: Sequence[int], order: int = 2):
    """Mark subsequent occurrences of each full n-gram, document-wide."""
    if type(order) is not int or order < 1:
        raise ValueError("order must be a positive integer")
    seen = set()
    mask = []
    for i in range(1, len(ids) + 1):
        gram = tuple(ids[max(0, i - order) : i])
        mask.append(i >= order and gram in seen)
        if i >= order:
            seen.add(gram)
    return mask


def capture(
    ids: Iterable[int],
    scorer: Any,
    *,
    key: Any,
    sample_key: Callable[[], Any],
    draws: int = 999,
    center: float = 0.0,
    scale: float = 1.0,
    order: Optional[int] = None,
    pieces: Optional[Sequence[str]] = None,
    metadata: Optional[dict] = None,
) -> Trace:
    """Run scorer(ids, key) or scorer.score(ids, key) for every key.

    Use the SAME key law for the target and independent controls. Keys and
    token IDs are not stored. Scores and user-supplied fields may leak data.
    """
    if type(draws) is not int or draws < 1:
        raise ValueError("draws must be a positive integer")
    ids = tuple(ids)
    score = getattr(scorer, "score", scorer)
    mask = None if order is None else repeat_mask(ids, order)
    rows = []
    for b in range(draws + 1):
        values = score(ids, key if b == 0 else sample_key())
        row = tuple(None if x is None else float(x) for x in values)
        if len(row) != len(ids):
            raise ValueError("scorer must return one entry per input token")
        rows.append(row)
    meta = dict(metadata or {})
    meta["ngram_order"] = order
    return Trace(rows, center, scale, getattr(scorer, "name", "custom"), pieces, mask, meta)


@dataclass(frozen=True)
class Plan:
    """Unit-stride windows in original token coordinates, plus the full text."""

    widths: tuple[int, ...] = (16, 32, 48, 64, 96)
    deduplicate: bool = False

    def __post_init__(self):
        widths = tuple(self.widths)
        if any(type(w) is not int or w < 1 for w in widths):
            raise ValueError("widths must be positive integers")
        if type(self.deduplicate) is not bool:
            raise ValueError("deduplicate must be boolean")
        object.__setattr__(self, "widths", tuple(sorted(set(widths))))


def _prefix(row, mask):
    out = [0.0]
    for v, keep in zip(row, mask):
        out.append(out[-1] + (v if keep else 0))
    return out


def _windows(mask, plan, center, scale):
    n = len(mask)
    counts = [0]
    for keep in mask:
        counts.append(counts[-1] + keep)
    for width in [w for w in plan.widths if w < n] + [n]:
        for start in range(n - width + 1):
            end = start + width
            m = counts[end] - counts[start]
            if m:
                yield start, end, m, m * center, scale * math.sqrt(m)


def _score(prefix, win):
    start, end, _, offset, denom = win
    return (prefix[end] - prefix[start] - offset) / denom


def _rank(observed, controls):
    tail = sum(s >= observed for s in controls)
    return (1 + tail) / (1 + len(controls))


def run(trace: Trace, plan: Optional[Plan] = None) -> dict:
    """Rescan the full plan for each control, including the whole document.

    The returned winner_only_rank is a deliberately post-selected diagnostic.
    Only search_rank accounts for the search under the random-key null.
    """
    if plan is None:
        plan = Plan(**trace.metadata.get("replay_plan", {}))
    if plan.deduplicate and trace.repeats is None:
        raise ValueError("deduplication needs a repeat mask")
    mask = [
        s is not None and not (plan.deduplicate and trace.repeats[i])
        for i, s in enumerate(trace.rows[0])
    ]
    if not any(mask):
        raise ValueError("no scoreable positions left")
    windows = list(_windows(mask, plan, trace.center, trace.scale))
    observed = _prefix(trace.rows[0], mask)
    best = max(windows, key=lambda w: _score(observed, w))
    score = _score(observed, best)
    whole = _score(observed, windows[-1])
    maxima, at_best, global_scores = [], [], []
    for row in trace.rows[1:]:
        prefix = _prefix(row, mask)
        maxima.append(max(_score(prefix, win) for win in windows))
        at_best.append(_score(prefix, best))
        global_scores.append(_score(prefix, windows[-1]))
    if not all(map(math.isfinite, [score, whole, *maxima, *at_best, *global_scores])):
        raise ValueError("non-finite statistic, rescale the scores")
    return {
        "schema": "wmtrace.result/1",
        "trace_sha256": trace.digest(),
        "plan": asdict(plan),
        "tokens": len(mask),
        "scored": sum(mask),
        "windows": len(windows),
        "controls": len(maxima),
        "rank_floor": 1 / len(trace.rows),
        "peak": {"start": best[0], "end": best[1], "scored": best[2], "score": score},
        "whole_score": whole,
        "whole_rank": _rank(whole, global_scores),
        "winner_only_rank": _rank(score, at_best),
        "search_rank": _rank(score, maxima),
        "controls_at_least_peak": sum(x >= score for x in maxima),
    }
