"""Counterfactual sampling on a shared prompt and a token-indexed Gumbel field.

A path stores references to frames. Each distinct prefix gets one model pass and
one evaluation per stateless watermark. Only the diagonal feeds back into the LM.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from pathlib import Path
import re

from .race import Policy, make_noise, race
from .time import DEMO_KEY, _json, disagreement

SCHEMA = "wmtrace.arena/1"
COUPLING = "wmtrace.gumbel/1"
DEFAULT_MODEL = "smol-135m"
ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,47}")


def _ids(names, what):
    names = list(names)
    if (
        not names
        or any(not isinstance(n, str) or not ID.fullmatch(n) for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError(f"expected distinct {what} IDs (1–48 letters, digits, dots, - or _)")
    return names


def _params(prompt, steps, seed, sampling):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be nonempty")
    if type(steps) is not int or not 1 <= steps <= 2048:
        raise ValueError("choose 1..2048 steps")
    if type(seed) is not int or not 0 <= seed < 2**53:
        raise ValueError("seed must be a nonnegative integer below 2**53")
    if not isinstance(sampling, dict) or set(sampling) != {"top_k", "top_p", "temperature"}:
        raise ValueError("invalid sampling configuration")
    return Policy(bias=0, **sampling)


def _top_rows(raw, marked, noise, k):
    """Retain the exact global top k *after* the watermark, breaking ties by ID."""
    import torch

    values, indices = torch.topk(marked, min(marked.numel(), k + 1))
    if len(values) > k and values[k - 1] == values[k] and values[k].isfinite():
        cutoff = values[k]
        above = indices[values > cutoff]
        tied = (marked == cutoff).nonzero(as_tuple=True)[0]
        indices = torch.cat([above, tied[: k - len(above)]])
    else:
        indices = indices[:k][values[:k].isfinite()]
    rows = [
        list(row)
        for row in zip(
            indices.tolist(),
            raw[indices].tolist(),
            marked[indices].tolist(),
            noise[indices].tolist(),
        )
    ]
    rows.sort(key=lambda row: (-row[2], row[0]))
    return rows


def _draw(rows, policy):
    return race(([tid, marked, 0, g] for tid, _, marked, g in rows), policy)


def _run(engine, alias, algorithms, key, report, policy, progress):
    import torch
    from .algorithms import Step, transform

    prompt = tuple(engine.encode(report["prompt"]))
    n = report["steps"]
    if len(prompt) + n - 1 > engine.context_limit:
        raise ValueError(f"{alias} needs a shorter prompt or fewer steps")
    vocab = engine.vocab_size
    out = dict(
        id=alias,
        info={**engine.info, "vocab_size": vocab, "eos_ids": sorted(engine.eos_ids)},
        prompt_ids=list(prompt),
        paths=[],
        frames=[],
        labels={},
        noise_sha256=[],
    )
    engine.start(list(prompt))
    # Never seed with path, prefix, algorithm, rank, model, or branch order.
    # Hash one whole field per visited index. Recreate it on demand to bound RAM.
    lookup = {}
    token_ids = set()
    for lane, name in enumerate(algorithms):
        ids = []
        refs = []
        for i in range(n):
            prefix = tuple(ids)
            if prefix not in lookup:
                raw = engine.logits([*prompt, *ids])
                if (
                    not isinstance(raw, torch.Tensor)
                    or raw.shape != (vocab,)
                    or raw.device.type != "cpu"
                    or not raw.is_floating_point()
                    or raw.isnan().any()
                    or raw.isposinf().any()
                    or not raw.isfinite().any()
                ):
                    raise ValueError(f"{alias} returned invalid logits at step {i}")
                raw = raw.detach().double()
                noise = make_noise(vocab, report["seed"], i)
                if i == len(out["noise_sha256"]):
                    # Use little-endian float64 bytes, independent of host endianness.
                    out["noise_sha256"].append(
                        hashlib.sha256(
                            noise.numpy().astype("<f8", copy=False).tobytes()
                        ).hexdigest()
                    )
                step = Step(index=i, prompt_ids=prompt, generated_ids=prefix, key=key, model=alias)
                decisions = []
                for algo, processor in algorithms.items():
                    try:
                        marked = transform(processor, step, raw)
                        rows = _top_rows(raw, marked, noise, policy.top_k)
                        result = _draw(rows, policy)
                    except Exception as exc:
                        raise ValueError(
                            f"algorithm {algo} failed on {alias} at step {i}: {exc}"
                        ) from exc
                    token_ids.update(row[0] for row in rows)
                    decisions.append(dict(id=result["winner"], rows=rows))
                lookup[prefix] = len(out["frames"])
                out["frames"].append(dict(index=i, decisions=decisions))
            ref = lookup[prefix]
            refs.append(ref)
            tid = out["frames"][ref]["decisions"][lane]["id"]
            ids.append(tid)
            if tid in engine.eos_ids:
                break
        out["paths"].append(
            dict(
                algorithm=name,
                ids=ids,
                frames=refs,
                text=engine.decode(ids),
                stop="eos" if ids[-1] in engine.eos_ids else "limit",
            )
        )
        if progress:
            progress(alias, name, len(ids))
    out["labels"] = {str(t): engine.piece(t) for t in sorted(token_ids)}
    return out


class Arena:
    """A local registry of model adapters and pure full-vocabulary processors.

    Supply engines or zero-argument factories. Registered code is trusted,
    is never loaded from reports, and runs only in the local Python process.
    Reusing an Arena reuses loaded engines. Serialize calls on the same object.
    """

    def __init__(self, models=None, algorithms=None, *, key=DEMO_KEY):
        from .algorithms import builtins
        from .engine import Engine

        if type(key) is not int or not 0 < key < 2**64:
            raise ValueError("expected a positive uint64 watermark key")
        self._key = key
        self.models = dict(models) if models is not None else {DEFAULT_MODEL: Engine}
        self.algorithms = dict(algorithms) if algorithms is not None else builtins()
        _ids(self.models, "model")
        _ids(self.algorithms, "algorithm")
        self._engines = {}

    def register(self, name, processor):
        """Add one stateless algorithm without modifying wmtrace."""
        _ids([*self.algorithms, name], "algorithm")
        if not callable(processor):
            raise TypeError("a processor must be callable")
        self.algorithms[name] = processor
        return self

    def model(self, name):
        if name not in self.models:
            raise ValueError(f"unknown model {name}")
        if name not in self._engines:
            obj = self.models[name]
            if isinstance(obj, type) or not hasattr(obj, "logits"):
                obj = obj()
            self._engines[name] = obj
        return self._engines[name]

    def catalog(self):
        from .algorithms import describe

        return dict(
            models=list(self.models),
            algorithms=[{**describe(a), "id": k} for k, a in self.algorithms.items()],
        )

    def study(self, plan, *, checkpoint=None, progress=None):
        """Execute a crossed one-step propagation study with this registry."""
        from .study import run_study

        return run_study(self, plan, checkpoint=checkpoint, progress=progress)

    def intervene(
        self, parent, *, model=DEFAULT_MODEL, source="kgw", target="plain", at=0, horizon=32
    ):
        """Switch one draw on a recorded path, then resume its original schedule.

        Both paths run for up to horizon draws including position at (zero-based).
        The parent can be a verified Arena comparison or a Time Machine tape.
        """
        from .pulse import intervene

        return intervene(
            self, parent, model=model, source=source, target=target, at=at, horizon=horizon
        )

    def compare(
        self,
        prompt,
        *,
        models=None,
        algorithms=None,
        steps=48,
        seed=2026,
        temperature=0.8,
        top_k=40,
        top_p=0.95,
        progress=None,
    ):
        from .algorithms import describe

        sampling = dict(temperature=temperature, top_k=top_k, top_p=top_p)
        policy = _params(prompt, steps, seed, sampling)
        names = _ids(self.models if models is None else models, "model")
        algs = _ids(self.algorithms if algorithms is None else algorithms, "algorithm")
        if not set(names) <= self.models.keys() or not set(algs) <= self.algorithms.keys():
            raise ValueError("unknown model or algorithm, check your registry")
        if len(algs) < 2:
            raise ValueError("select at least two algorithms")
        selected = {k: self.algorithms[k] for k in algs}
        report = dict(
            schema=SCHEMA,
            seed=seed,
            steps=steps,
            prompt=prompt,
            sampling=sampling,
            coupling=COUPLING,
            key_mode="public-hf-demo" if self._key == DEMO_KEY else "external",
            algorithms=[{**describe(a), "id": k} for k, a in selected.items()],
            models=[],
        )
        for name in names:
            report["models"].append(
                _run(self.model(name), name, selected, self._key, report, policy, progress)
            )
        return report


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _check_paths(model, names, limit):
    paths = model["paths"]
    _check([p["algorithm"] for p in paths] == names, "path order differs from algorithm order")
    frames = model["frames"]
    stop = set(model["info"]["eos_ids"])
    seen = {}
    inverse = {}
    count = 0
    for lane, path in enumerate(paths):
        ids, refs = path["ids"], path["frames"]
        _check(
            isinstance(path["text"], str) and 1 <= len(ids) == len(refs) <= limit,
            "invalid path length",
        )
        _check(not stop.intersection(ids[:-1]), "path continues after EOS")
        expected = "eos" if ids[-1] in stop else "limit"
        _check(
            path["stop"] == expected and (expected == "eos" or len(ids) == limit),
            "invalid stopping rule",
        )
        for i, (tid, ref) in enumerate(zip(ids, refs)):
            _check(
                type(ref) is int and 0 <= ref < len(frames) and type(tid) is int,
                "invalid path reference",
            )
            frame = frames[ref]
            # Use the predecessor edge to identify the whole prefix without quadratic storage.
            edge = (refs[i - 1], ids[i - 1]) if i else (None, None)
            _check(
                seen.setdefault(edge, ref) == ref and inverse.setdefault(ref, edge) == edge,
                "prefix points to inconsistent frames",
            )
            _check(
                frame["index"] == i and frame["decisions"][lane]["id"] == tid, "wrong path winner"
            )
            count += 1
    _check(len(inverse) == len(frames), "unreachable frame")
    return count


def verify_arena(report, *, check_noise=False):
    """Replay retained top-k rows and check histories. A model pass is not implied.

    With check_noise, also regenerate each CPU field and compare every stored draw.
    """
    try:
        _check(
            report["schema"] == SCHEMA and report["coupling"] == COUPLING, "unknown arena format"
        )
        policy = _params(report["prompt"], report["steps"], report["seed"], report["sampling"])
        names = _ids((item["id"] for item in report["algorithms"]), "algorithm")
        _check(len(names) >= 2, "need at least two algorithms")
        model_ids = _ids((item["id"] for item in report["models"]), "model")
        counts = dict(
            models=len(model_ids),
            algorithms=len(names),
            frames=0,
            decisions=0,
            tokens=0,
            noise_regenerated=bool(check_noise),
        )
        roots = {}
        streams = {}
        for model in report["models"]:
            vocab = model["info"]["vocab_size"]
            _check(
                type(vocab) is int
                and vocab > 0
                and model["prompt_ids"]
                and all(type(i) is int and 0 <= i < vocab for i in model["prompt_ids"]),
                "invalid prompt IDs",
            )
            counts["tokens"] += _check_paths(model, names, report["steps"])
            size = max(map(lambda p: len(p["ids"]), model["paths"]))
            _check(len(model["noise_sha256"]) == size, "missing field fingerprints")
            observed = streams.setdefault(vocab, {})
            for frame in model["frames"]:
                i = frame["index"]
                _check(
                    type(i) is int and len(frame["decisions"]) == len(names),
                    "invalid decision count",
                )
                counts["frames"] += 1
                raw = {}
                shared = observed.setdefault(i, {})
                for decision in frame["decisions"]:
                    rows = decision["rows"]
                    _check(1 <= len(rows) <= policy.top_k, "invalid retained support")
                    _check(
                        rows == sorted(rows, key=lambda row: (-row[2], row[0])), "wrong top-k order"
                    )
                    for tid, x, marked, g in rows:
                        _check(
                            type(tid) is int
                            and 0 <= tid < vocab
                            and type(x) in (int, float)
                            and math.isfinite(x)
                            and isinstance(model["labels"][str(tid)], str),
                            "invalid candidate",
                        )
                        _check(raw.setdefault(tid, x) == x, "mismatched raw logits on same prefix")
                        _check(shared.setdefault(tid, g) == g, "inconsistent shared draw")
                    _check(
                        type(decision["id"]) is int
                        and _draw(rows, policy)["winner"] == decision["id"],
                        "winner does not replay",
                    )
                    counts["decisions"] += 1
            for i, h in enumerate(model["noise_sha256"]):
                _check(
                    isinstance(h, str)
                    and re.fullmatch("[a-f0-9]{64}", h)
                    and roots.setdefault((vocab, i), h) == h,
                    "inconsistent field fingerprints",
                )
                if check_noise:
                    draws = make_noise(vocab, report["seed"], i)
                    actual = hashlib.sha256(
                        draws.numpy().astype("<f8", copy=False).tobytes()
                    ).hexdigest()
                    _check(
                        actual == h and all(float(draws[j]) == v for j, v in observed[i].items()),
                        "random stream mismatch",
                    )
        return counts
    except (TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f"invalid arena recording: {exc}") from exc


def inspect_arena(report, index, *, model=None, prefix=None):
    """Winners by algorithm at one step. prefix=None follows each actual history.

    Set prefix to a lane ID to ask every algorithm about that lane's context.
    Missing positions after EOS return None. Indices start at zero.
    """
    if type(index) is not int or not 0 <= index < report["steps"]:
        raise ValueError("step is outside the experiment")
    chosen = (
        report["models"][0]
        if model is None
        else next((m for m in report["models"] if m["id"] == model), None)
    )
    if chosen is None:
        raise ValueError("unknown model")
    paths = {p["algorithm"]: p for p in chosen["paths"]}
    if prefix is not None and prefix not in paths:
        raise ValueError("unknown prefix algorithm")
    policy = Policy(bias=0, **report["sampling"])
    out = {}
    for j, name in enumerate(paths):
        refs = paths[prefix if prefix is not None else name]["frames"]
        if len(refs) <= index:
            out[name] = None
            continue
        ref = refs[index]
        d = chosen["frames"][ref]["decisions"][j]
        sample = _draw(d["rows"], policy)
        winner = d["id"]
        out[name] = dict(
            id=winner,
            token=chosen["labels"][str(winner)],
            frame=ref,
            probability=sample["probs"][winner],
            entropy=sample["entropy"],
            probs=sample["probs"],
        )
    return out


def paired_summary(report, *, model=None, reference=None):
    """Count positional changes and one-step effects on the reference history."""
    selected = (
        report["models"][0]
        if model is None
        else next((m for m in report["models"] if m["id"] == model), None)
    )
    if selected is None:
        raise ValueError("unknown model")
    paths = {p["algorithm"]: p for p in selected["paths"]}
    ref = reference if reference is not None else next(iter(paths))
    if ref not in paths:
        raise ValueError("unknown reference algorithm")
    result = {}
    indices = range(len(paths[ref]["ids"]))
    fixed = [inspect_arena(report, i, model=selected["id"], prefix=ref) for i in indices]
    for name, p in paths.items():
        changes = [i for i, (x, y) in enumerate(zip(paths[ref]["ids"], p["ids"])) if x != y]
        switches = [i for i in indices if fixed[i][name]["id"] != fixed[i][ref]["id"]]
        probs = [
            0.0
            if row[ref]["probs"] == row[name]["probs"]
            else disagreement(row[ref]["probs"], row[name]["probs"])
            for row in fixed
        ]
        result[name] = dict(
            aligned=min(len(paths[ref]["ids"]), len(p["ids"])),
            different=len(changes),
            first_change=changes[0] if changes else None,
            reference_steps=len(fixed),
            local_switches=len(switches),
            mean_switch_probability=sum(probs) / len(probs),
        )
    return result


def load_arena(path=None):
    if path is None:
        with gzip.open(Path(__file__).with_name("arena.json.gz"), "rt", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = json.loads(Path(path).read_text("utf-8"))
    verify_arena(data)
    return data


def save_arena(report, path):
    verify_arena(report)
    Path(path).write_text(_json(report) + "\n", encoding="utf-8")
