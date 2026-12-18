"""Crossed, paired one-step studies. Each completed cell is independently replayable."""

from __future__ import annotations

import gzip
from itertools import product
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .algorithms import Step, describe
from .arena import COUPLING, SCHEMA as ARENA, _check, _ids, _params
from .pulse import SCHEMA as PULSE, _decision, _digest, verify_pulse
from .race import make_noise
from .time import DEMO_KEY, _json

SCHEMA = "wmtrace.study/1"
KEYS = {"models", "prompts", "seeds", "positions", "source", "targets", "horizon", "sampling"}


def validate_plan(plan, lab=None):
    """Validate the complete design before any model loading."""
    _check(isinstance(plan, dict) and set(plan) == KEYS, "expected a complete study plan")
    for key in ("models", "prompts", "seeds", "positions", "targets"):
        _check(isinstance(plan[key], list) and plan[key], f"choose at least one item for {key}")
    _ids(plan["models"], "model")
    algorithms = _ids([plan["source"], *plan["targets"]], "algorithm")
    _check(
        all(isinstance(s, str) and s.strip() for s in plan["prompts"]), "expected nonempty prompts"
    )
    _check(
        all(type(i) is int and 0 <= i < 2048 for i in plan["positions"]), "invalid fork positions"
    )
    for seed in plan["seeds"]:
        _params(plan["prompts"][0], plan["horizon"], seed, plan["sampling"])
    for key in ("prompts", "seeds", "positions"):
        _check(len(set(plan[key])) == len(plan[key]), f"duplicate {key}")
    _check(
        max(plan["positions"]) + plan["horizon"] <= 2048, "window exceeds 2,048 generated tokens"
    )
    if lab is not None:
        _check(set(plan["models"]) <= lab.models.keys(), "choose registered model IDs")
        _check(set(algorithms) <= lab.algorithms.keys(), "choose registered algorithms")
    return plan


def cells(plan):
    return product(plan["models"], plan["prompts"], plan["seeds"])


def _cell(lab, plan, model, prompt, seed):
    """One source path. Evaluate targets at requested frames on that exact prefix.

    Restoring the stateless source means targets that pick the same first ID
    have identical continuations at this intervention point. Cache by that ID
    only within this fork. Never merge distinct histories on a later match.
    """
    engine = lab.model(model)
    prompt_ids = tuple(engine.encode(prompt))
    horizon = plan["horizon"]
    stop = max(plan["positions"]) + horizon
    _check(len(prompt_ids) + stop - 1 <= engine.context_limit, "window exceeds model context")
    policy = _params(prompt, horizon, seed, plan["sampling"])
    source = plan["source"]
    vocab = engine.vocab_size
    engine.start(list(prompt_ids))
    algs = {k: dict(describe(lab.algorithms[k]), id=k) for k in (source, *plan["targets"])}
    info = dict(engine.info, vocab_size=vocab, eos_ids=sorted(engine.eos_ids))
    hashes = {}

    def evaluate(ids, names):
        i = len(ids)
        raw = engine.logits([*prompt_ids, *ids])
        _check(
            getattr(raw, "shape", None) == (engine.vocab_size,),
            "model returned wrong logit dimension",
        )
        _check(getattr(raw, "shape", None) == (vocab,), "bad model logit shape")
        step = Step(i, prompt_ids, tuple(ids), lab._key, model)
        g = make_noise(vocab, seed, i)
        if i not in hashes:
            hashes[i] = _digest(g)
        return {
            k: dict(_decision(lab.algorithms[k], step, raw, g, policy), algorithm=k) for k in names
        }

    base, ids, starts = [], [], {}
    for i in range(stop):
        names = algs if i in plan["positions"] else (source,)
        decisions = evaluate(ids, names)
        base.append(decisions[source])
        if len(names) > 1:
            starts[i] = decisions
        ids.append(base[-1]["id"])
        if ids[-1] in engine.eos_ids:
            break

    trials, skipped = [], []
    labels = {}
    for at in plan["positions"]:
        if at >= len(ids):
            skipped.append(
                dict(
                    model=model,
                    prompt=prompt,
                    seed=seed,
                    at=at,
                    reason="eos",
                    eos_id=ids[-1],
                    eos_index=len(ids) - 1,
                )
            )
            continue
        a = base[at : at + horizon]
        tails = {ids[at]: a[1:]}
        for target in plan["targets"]:
            first = starts[at][target]
            chosen = first["id"]
            if chosen not in tails:
                history = ids[:at] + [chosen]
                suffix = []
                while len(history) < at + horizon and history[-1] not in engine.eos_ids:
                    decision = evaluate(history, (source,))[source]
                    history.append(decision["id"])
                    suffix.append(decision)
                tails[chosen] = suffix
            b = [first, *tails[chosen]]
            n = max(len(a), len(b))
            used = set(ids[:at])
            for d in a + b:
                used.update(row[0] for row in d["rows"])
            for tid in used - labels.keys():
                labels[tid] = engine.piece(tid)
            steps = [
                dict(
                    index=at + j,
                    sampling=plan["sampling"].copy(),
                    a=a[j] if j < len(a) else None,
                    b=b[j] if j < len(b) else None,
                )
                for j in range(n)
            ]
            report = dict(
                schema=PULSE,
                parent_schema=ARENA,
                model=model,
                info=info,
                prompt=prompt,
                prompt_ids=list(prompt_ids),
                prefix_ids=ids[:at],
                seed=seed,
                coupling=COUPLING,
                key_mode="public-hf-demo" if lab._key == DEMO_KEY else "external",
                source=source,
                target=target,
                at=at,
                horizon=horizon,
                algorithms=[algs[source], algs[target]],
                noise_sha256=[hashes[at + j] for j in range(n)],
                steps=steps,
                labels={str(t): labels[t] for t in sorted(used)},
                prefix_text=engine.decode(ids[:at]),
                a_text=engine.decode(ids[at : at + horizon]),
                b_text=engine.decode([d["id"] for d in b]),
            )
            trials.append(report)
    return dict(
        schema=SCHEMA,
        plan=dict(plan, models=[model], prompts=[prompt], seeds=[seed]),
        trials=trials,
        skipped=skipped,
    )


def _write(data, path):
    path = Path(path)
    with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            if path.suffix == ".gz":
                with gzip.GzipFile(
                    filename="", mode="wb", fileobj=handle, compresslevel=4, mtime=0
                ) as z:
                    z.write(_json(data).encode())
            else:
                handle.write((_json(data) + "\n").encode())
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def _read(path):
    path = Path(path)
    with (
        gzip.open(path, "rt", encoding="utf-8")
        if path.suffix == ".gz"
        else path.open(encoding="utf-8")
    ) as stream:
        return json.load(stream)


def run_study(lab, plan, *, checkpoint=None, progress=None):
    """Run a crossed design and optionally resume completed cells from disk.

    A checkpoint is tied to the plan, algorithm fingerprints and model metadata.
    Keep the same trusted implementation and environment when resuming.
    """
    validate_plan(plan, lab)
    plan = json.loads(_json(plan))
    total = len(plan["models"]) * len(plan["prompts"]) * len(plan["seeds"])
    if checkpoint is not None:
        _check(lab._key == DEMO_KEY, "automatic resume requires the public demo key")
        directory = Path(checkpoint)
        directory.mkdir(parents=True, exist_ok=True)
        manifest = dict(
            schema=SCHEMA,
            plan=plan,
            algorithms={k: describe(lab.algorithms[k]) for k in (plan["source"], *plan["targets"])},
            info={k: lab.model(k).info for k in plan["models"]},
        )
        path = directory / "manifest.json"
        if path.exists():
            _check(
                _json(_read(path)) == _json(manifest),
                "checkpoint plan, models or algorithms differ",
            )
        else:
            _check(not any(directory.glob("cell-*.json.gz")), "missing checkpoint manifest")
            _write(manifest, path)
    out = dict(schema=SCHEMA, plan=plan, trials=[], skipped=[])
    for i, (model, prompt, seed) in enumerate(cells(plan)):
        file = directory / f"cell-{i:08}.json.gz" if checkpoint is not None else None
        if file is not None and file.exists():
            value = _read(file)
            _check(
                value["plan"] == dict(plan, models=[model], prompts=[prompt], seeds=[seed]),
                "wrong checkpoint cell",
            )
            verify_study(value)
        else:
            value = _cell(lab, plan, model, prompt, seed)
            if file is not None:
                verify_study(value)
                _write(value, file)
        out["trials"].extend(value["trials"])
        out["skipped"].extend(value["skipped"])
        if progress:
            progress(i + 1, total)
    verify_study(out)
    return out


def _verify(study, check_noise):
    _check(study["schema"] == SCHEMA, "expected wmtrace.study/1")
    p = validate_plan(study["plan"])
    _check(
        isinstance(study["trials"], list) and isinstance(study["skipped"], list),
        "invalid study records",
    )
    n = 1
    for k in ("models", "prompts", "seeds", "positions"):
        n *= len(p[k])
    expected = n * len(p["targets"])
    _check(
        len(study["trials"]) + len(study["skipped"]) * len(p["targets"]) == expected,
        "incomplete study",
    )
    cells_seen = set()
    info, algorithms, encoded, fields, bases, restored = {}, {}, {}, {}, {}, {}
    labels, switch_logits = {}, {}
    # Store one set of full trajectory prefixes per cell, so overlapping
    # interventions cannot quietly switch the reference path.
    prefixes = {}
    modes = set()
    steps = decisions = 0

    def location(t):
        for k in ("model", "prompt", "seed", "at"):
            _check(t[k] in p["positions" if k == "at" else k + "s"], "cell outside study plan")
        _check(type(t["seed"]) is int and type(t["at"]) is int, "invalid cell coordinates")
        return t["model"], t["prompt"], t["seed"]

    for t in study["trials"]:
        cell = location(t)
        model, prompt, seed = cell
        at = t["at"]
        _check(t["target"] in p["targets"] and t["source"] == p["source"], "algorithm outside plan")
        key = cell + (at, t["target"])
        _check(key not in cells_seen, "duplicate trial")
        cells_seen.add(key)
        _check(
            t["parent_schema"] == ARENA
            and t["horizon"] == p["horizon"]
            and t["steps"][0]["sampling"] == p["sampling"],
            "inconsistent schedule or sampling",
        )
        checks = verify_pulse(t)
        modes.add(t["key_mode"])
        decisions += checks["decisions"]
        steps += checks["steps"]
        _check(info.setdefault(model, t["info"]) == t["info"], "model metadata changed")
        _check(
            encoded.setdefault((model, prompt), t["prompt_ids"]) == t["prompt_ids"],
            "inconsistent prompt tokens",
        )
        model_labels = labels.setdefault(model, {})
        vocab = t["info"]["vocab_size"]
        for key, piece in t["labels"].items():
            _check(
                isinstance(key, str)
                and key.isdecimal()
                and key == str(int(key))
                and int(key) < vocab
                and isinstance(piece, str),
                "invalid token label",
            )
            _check(model_labels.setdefault(key, piece) == piece, "inconsistent token label")
        # All targets see one model evaluation at the switch. Two target
        # supports can intersect on a token absent from the source top-k.
        raw = switch_logits.setdefault((cell, at), {})
        for side in ("a", "b"):
            for tid, logit, _, _ in t["steps"][0][side]["rows"]:
                _check(raw.setdefault(tid, logit) == logit, "inconsistent switch raw logit")
        for d in t["algorithms"]:
            _check(algorithms.setdefault(d["id"], d) == d, "inconsistent algorithm metadata")
        for i, v in enumerate(t["prefix_ids"]):
            _check(prefixes.setdefault((cell, i), v) == v, "inconsistent reference prefix")
        first = t["steps"][0]["b"]["id"]
        for j, f in enumerate(t["steps"]):
            i = at + j
            _check(bases.setdefault((cell, i), f["a"]) == f["a"], "inconsistent reference decision")
            if f["a"] is not None:
                token = f["a"]["id"]
                _check(
                    prefixes.setdefault((cell, i), token) == token, "inconsistent reference history"
                )
            if j:
                _check(
                    restored.setdefault((cell, at, first, j), f["b"]) == f["b"],
                    "inconsistent restored history",
                )
            fk = (seed, vocab, i)
            digest, draws = fields.setdefault(fk, (t["noise_sha256"][j], {}))
            _check(digest == t["noise_sha256"][j], "inconsistent cross-trial field")
            for d in (f["a"], f["b"]):
                if d:
                    for tid, _, _, g in d["rows"]:
                        _check(draws.setdefault(tid, g) == g, "inconsistent cross-trial draws")
    _check(len(modes) <= 1, "inconsistent key mode")
    end_by_cell = {}
    for skip in study["skipped"]:
        cell = location(skip)
        i = skip["eos_index"]
        v = skip["eos_id"]
        _check(
            skip["reason"] == "eos"
            and type(i) is int
            and 0 <= i < skip["at"]
            and type(v) is int
            and v >= 0,
            "invalid EOS exclusion",
        )
        _check(end_by_cell.setdefault(cell, (i, v)) == (i, v), "conflicting EOS exclusions")
        if cell[0] in info:
            _check(v in info[cell[0]]["eos_ids"], "invalid EOS token")
        _check(
            prefixes.setdefault((cell, i), v) == v and (cell, i + 1) not in prefixes,
            "conflicting EOS",
        )
        for target in p["targets"]:
            key = cell + (skip["at"], target)
            _check(key not in cells_seen, "duplicate exclusion")
            cells_seen.add(key)
    _check(len(cells_seen) == expected, "missing study entries")
    if check_noise:
        for (seed, vocab, i), (digest, draws) in fields.items():
            g = make_noise(vocab, seed, i)
            _check(
                _digest(g) == digest and all(float(g[t]) == v for t, v in draws.items()),
                "noise field mismatch",
            )
    return dict(
        trials=len(study["trials"]),
        skipped=len(study["skipped"]),
        steps=steps,
        decisions=decisions,
        fields=len(fields),
        noise_regenerated=bool(check_noise),
    )


def verify_study(study, *, check_noise=False):
    """Replay pulses and check the design, labels, shared switch logits and noise."""
    try:
        return _verify(study, check_noise)
    except (KeyError, TypeError, IndexError, OverflowError, AttributeError) as exc:
        raise ValueError(f"invalid study: {exc}") from exc


def save_study(study, path):
    """Write ordinary study JSON or gzip-compressed JSON according to the suffix."""
    verify_study(study)
    _write(study, path)


def load_study(path=None):
    """Open the bundled study or a previously exported batch recording."""
    study = _read(Path(__file__).with_name("study.json.gz") if path is None else path)
    verify_study(study)
    return study
