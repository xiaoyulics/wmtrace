"""One-step algorithm interventions with a common, absolute-indexed random field.

A is the recorded path (extended if necessary). B switches algorithms once, then
uses the same policy schedule on its own full prefix. Only the sampler's field
is coupled. Watermark transforms can depend on all tokens in their own path.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import re

from .algorithms import KGW, Plain, Step, _BUILTINS, describe, transform
from .arena import (
    COUPLING,
    DEFAULT_MODEL,
    SCHEMA as ARENA,
    _check,
    _check_paths,
    _draw,
    _ids,
    _params,
    _top_rows,
)
from .race import Policy, make_noise
from .time import DEMO_KEY, SCHEMA as TIME, _json, disagreement, replay

SCHEMA = "wmtrace.pulse/1"


def _digest(noise):
    return hashlib.sha256(noise.numpy().astype("<f8", copy=False).tobytes()).hexdigest()


def _time_source(policy):
    return "kgw" if policy["bias"] else "plain"


def _time_processor(gamma, policy):
    return KGW(gamma, policy["bias"]) if policy["bias"] else Plain()


def _time_decision(step):
    # The tape retains top-k or more *per color*, so the exact top-k after
    # adding the recorded bias is recoverable without the language model.
    policy = step["policy"]
    rows = [[t, x, x + policy["bias"] * color, g] for t, x, color, g in step["rows"]]
    rows.sort(key=lambda row: (-row[2], row[0]))
    return dict(id=step["id"], rows=rows[: policy["top_k"]])


def _decision(algorithm, step, raw, noise, policy):
    marked = transform(algorithm, step, raw)
    rows = _top_rows(raw, marked, noise, policy.top_k)
    return dict(id=_draw(rows, policy)["winner"], rows=rows)


def _origin(lab, parent, model, source, target, at, horizon):
    """Resolve only existing local registrations. A tape supplies its own schedule."""
    _ids([source, target], "algorithm")
    _ids([model], "model")
    _check(model in lab.models, "unknown model")
    _check(target in lab.algorithms, "unknown target algorithm")
    _check(type(at) is int and at >= 0, "choose a nonnegative integer fork index")
    _check(type(horizon) is int and 1 <= horizon <= 2048, "choose a horizon of 1..2048")
    _check(
        isinstance(parent, dict) and parent.get("schema") in (ARENA, TIME),
        "expected a Time Machine or Arena recording",
    )
    time = parent["schema"] == TIME
    key_mode = "public-hf-demo" if lab._key == DEMO_KEY else "external"
    _check(parent["key_mode"] == key_mode, "watermark key mode differs from recording")
    target_fn = lab.algorithms[target]
    alternate = None
    if time:
        replay(parent)
        _check(parent["sampler"] == "lefthash-1/gumbel-v1", "unknown Time Machine sampler")
        data = parent
        steps = parent["steps"]
        _check(at < len(steps), "fork outside the recorded path")
        _check(
            not any(s["forced"] for s in steps[at : at + horizon]),
            "window includes a forced token. Choose a shorter window or fork after it",
        )
        original = steps[at]["policy"]
        _check(source == _time_source(original), "source must match the selected tape policy")
        source_fn = _time_processor(parent["gamma"], original)
        ids = [s["id"] for s in steps]
        recorded = [_time_decision(s) for s in steps[at : at + horizon]]
    else:
        _check(parent["coupling"] == COUPLING, "unsupported Arena sampler")
        _check(source in lab.algorithms, "unknown source algorithm")
        source_fn = lab.algorithms[source]
        names = _ids((item["id"] for item in parent["algorithms"]), "algorithm")
        _check(source in names, "source was not recorded")
        for k, fn in ((source, source_fn), (target, target_fn)):
            if k in names:
                _check(
                    parent["algorithms"][names.index(k)] == dict(describe(fn), id=k),
                    f"{k} differs from the recorded algorithm. Run a new comparison",
                )
        data = next((m for m in parent["models"] if m["id"] == model), None)
        _check(data is not None, "model was not recorded")
        _check_paths(data, names, parent["steps"])
        _check(
            len(data["noise_sha256"]) == max(len(p["ids"]) for p in data["paths"]),
            "incomplete reference noise field",
        )
        lane = names.index(source)
        path = data["paths"][lane]
        ids = path["ids"]
        _check(at < len(ids), "fork outside the recorded path")
        frames = [data["frames"][ref] for ref in path["frames"][at : at + horizon]]
        recorded = [f["decisions"][lane] for f in frames]
        if target in names:
            alternate = frames[0]["decisions"][names.index(target)]
    return data, ids[:at], recorded, alternate, source_fn, target_fn


def intervene(lab, parent, *, model=DEFAULT_MODEL, source="kgw", target="plain", at=0, horizon=32):
    """Intervene at one zero-based generated position on a verified parent.

    Pass an Arena and either a comparison or Time Machine tape. For a tape,
    use source="kgw" when the selected bias is positive and "plain" otherwise.
    A forced token may precede the window but cannot be inside it.

    The output records up to horizon positions including the switch. A null
    side means that path already reached EOS. After the recorded tail, keep
    the final policy. Each row stores ID, raw logit, transformed logit and
    shared Gumbel, in that order. Compare IDs when decoding splits Unicode.

    Recheck the fork against the current engine and both available transforms.
    Reuse captured reference decisions only for matching, fingerprinted models
    with built-in processors and the public demo key. Re-evaluate other cases,
    since private keys and plugin state are deliberately absent from reports.
    """
    try:
        data, prefix, recorded, alternate, source_fn, target_fn = _origin(
            lab, parent, model, source, target, at, horizon
        )
    except (TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f"invalid parent recording: {exc}") from exc
    time = parent["schema"] == TIME
    engine = lab.model(model)
    vocab = engine.vocab_size
    prompt = list(engine.encode(parent["prompt"]))
    info = dict(copy.deepcopy(engine.info), vocab_size=vocab, eos_ids=sorted(engine.eos_ids))
    _check(prompt == data["prompt_ids"], "prompt IDs differ from recording")
    for k in (
        "model",
        "revision",
        "weights_sha256",
        "tokenizer_sha256",
        "template_sha256",
        "vocabulary_sha256",
        "config_sha256",
        "vocab_size",
        "eos_ids",
    ):
        if k in data["info"]:
            _check(info.get(k) == data["info"][k], f"model {k} differs from recording")
    _check(not set(engine.eos_ids).intersection(prefix), "fork after EOS")
    _check(len(prompt) + at + horizon - 1 <= engine.context_limit, "window exceeds model context")
    out = dict(
        schema=SCHEMA,
        parent_schema=parent["schema"],
        model=model,
        info=info,
        prompt=parent["prompt"],
        prompt_ids=prompt,
        prefix_ids=prefix,
        seed=parent["seed"],
        coupling=COUPLING,
        key_mode=parent["key_mode"],
        source=source,
        target=target,
        at=at,
        horizon=horizon,
        algorithms=[dict(describe(source_fn), id=source), dict(describe(target_fn), id=target)],
        noise_sha256=[],
        steps=[],
    )
    if time:
        out["gamma"] = parent["gamma"]

    def context(i, ids):
        return Step(i, tuple(prompt), tuple(ids), lab._key, model)

    def logits(ids):
        raw = engine.logits(prompt + ids)
        _check(getattr(raw, "shape", None) == (vocab,), "model logits have the wrong size")
        return raw

    reuse = (
        out["key_mode"] == "public-hf-demo"
        and type(source_fn) in _BUILTINS.values()
        and bool(info.get("weights_sha256"))
        and info == data["info"]
    )
    # Visit contiguous prefixes per path to avoid swapping KV caches every step.
    # Keep only the fork logits and regenerate noise from its absolute address.
    engine.start(list(prompt))
    ids = prefix[:]
    reference_done = False
    schedule = []
    for offset in range(horizon):
        i = at + offset
        frame = dict(index=i, a=None, b=None)
        if time:
            policy = parent["steps"][min(i, len(parent["steps"]) - 1)]["policy"]
            frame["time_policy"] = policy.copy()
            sampling = {k: v for k, v in policy.items() if k != "bias"}
            name = _time_source(policy)
            algorithm = _time_processor(parent["gamma"], policy)
        else:
            sampling = parent["sampling"].copy()
            name, algorithm = source, source_fn
        frame["sampling"] = sampling
        sample = _params(out["prompt"], horizon, out["seed"], sampling)
        schedule.append((name, algorithm, sample))
        noise = make_noise(vocab, out["seed"], i)
        digest = _digest(noise)
        if not time and i < len(data["noise_sha256"]):
            _check(data["noise_sha256"][i] == digest, "random field differs from recording")
        out["noise_sha256"].append(digest)
        out["steps"].append(frame)
        if reference_done:
            continue
        saved = recorded[offset] if offset < len(recorded) else None
        if offset and saved and reuse:
            decision = copy.deepcopy(saved)
            _check(
                all(float(noise[t]) == g for t, _, _, g in decision["rows"]),
                "reference draws differ from recording",
            )
        else:
            raw = logits(ids)
            step = context(i, ids)
            decision = _decision(algorithm, step, raw, noise, sample)
            if saved:
                _check(
                    decision == saved,
                    "reference differs from recording. Check model, key and precision",
                )
            if not offset:
                switched = _decision(target_fn, step, raw, noise, sample)
                if alternate:
                    _check(
                        switched == alternate,
                        "alternative differs from recorded fixed-prefix decision",
                    )
        frame["a"] = dict(decision, algorithm=name)
        ids.append(decision["id"])
        reference_done = ids[-1] in engine.eos_ids
        if reference_done and (switched["id"] in engine.eos_ids or switched["id"] == ids[at]):
            break

    # An unchanged first winner leaves the entire conditioning history intact.
    # Once the paths diverge, a later single matching ID never licenses reuse.
    same = switched["id"] == out["steps"][0]["a"]["id"]
    branch = prefix[:]
    for offset, frame in enumerate(out["steps"]):
        if not offset:
            frame["b"] = dict(switched, algorithm=target)
        elif same:
            frame["b"] = copy.deepcopy(frame["a"])
        else:
            i = frame["index"]
            name, algorithm, sample = schedule[offset]
            decision = _decision(
                algorithm,
                context(i, branch),
                logits(branch),
                make_noise(vocab, out["seed"], i),
                sample,
            )
            frame["b"] = dict(decision, algorithm=name)
        branch.append(frame["b"]["id"])
        if branch[-1] in engine.eos_ids:
            break
    while out["steps"][-1]["a"] is None and out["steps"][-1]["b"] is None:
        out["steps"].pop()
        out["noise_sha256"].pop()
    used = set(prefix)
    for frame in out["steps"]:
        for lane in ("a", "b"):
            if frame[lane]:
                used.update(row[0] for row in frame[lane]["rows"])
    out["labels"] = {str(t): engine.piece(t) for t in sorted(used)}
    out.update(
        prefix_text=engine.decode(prefix) if prefix else "",
        a_text=engine.decode(ids[at:]),
        b_text=engine.decode(branch[at:]),
    )
    verify_pulse(out)
    return out


def verify_pulse(report, *, check_noise=False):
    """Check the recorded schedules, draws, stop rules and retained evidence.

    This replay needs no model. Enable check_noise to regenerate and hash each
    complete CPU random field with PyTorch. A fresh model run is needed to test
    raw logits and omitted candidates against a checkpoint.
    """
    try:
        _check(
            report["schema"] == SCHEMA and report["coupling"] == COUPLING, "invalid pulse format"
        )
        _check(report["parent_schema"] in (TIME, ARENA), "unknown parent format")
        _check(report["key_mode"] in ("public-hf-demo", "external"), "unknown watermark key mode")
        _ids([report["model"]], "model")
        names = _ids([report["source"], report["target"]], "algorithm")
        _check([d["id"] for d in report["algorithms"]] == names, "algorithm metadata mismatch")
        for d in report["algorithms"]:
            _check(
                isinstance(d["name"], str)
                and isinstance(d["params"], dict)
                and (
                    d["source_sha256"] is None or re.fullmatch("[a-f0-9]{64}", d["source_sha256"])
                ),
                "invalid algorithm metadata",
            )
        vocab = report["info"]["vocab_size"]
        _check(type(vocab) is int and vocab > 0, "invalid vocabulary size")
        eos = set(report["info"]["eos_ids"])
        _check(all(type(t) is int and 0 <= t < vocab for t in eos), "invalid EOS IDs")
        prefix, prompt = report["prefix_ids"], report["prompt_ids"]
        _check(
            type(report["at"]) is int
            and isinstance(prompt, list)
            and isinstance(prefix, list)
            and len(prefix) == report["at"]
            and prompt
            and not eos.intersection(prefix)
            and all(type(t) is int and 0 <= t < vocab for t in prompt + prefix)
            and all(isinstance(report["labels"][str(t)], str) for t in prefix),
            "invalid fork prefix",
        )
        steps, horizon = report["steps"], report["horizon"]
        _check(
            type(horizon) is int and 1 <= len(steps) == len(report["noise_sha256"]) <= horizon,
            "invalid horizon or missing field fingerprint",
        )
        if "context_limit" in report["info"]:
            _check(
                len(prompt) + len(prefix) + horizon - 1 <= report["info"]["context_limit"],
                "window exceeds model context",
            )
        done = set()
        decisions = 0
        same = True
        for offset, frame in enumerate(steps):
            i = frame["index"]
            _check(type(i) is int and i == report["at"] + offset, "invalid absolute index")
            sampling = frame["sampling"]
            policy = _params(report["prompt"], horizon, report["seed"], sampling)
            source = report["source"]
            if report["parent_schema"] == TIME:
                tape = frame["time_policy"]
                Policy(**tape)
                _check(
                    0 < report["gamma"] < 1
                    and tape == dict(sampling, bias=tape["bias"])
                    and (offset or source == _time_source(tape)),
                    "invalid Time Machine schedule",
                )
                source = _time_source(tape)
                if offset == 0:
                    expected = (
                        {"gamma": report["gamma"], "delta": tape["bias"]} if tape["bias"] else {}
                    )
                    _check(
                        report["algorithms"][0]["name"] == source
                        and report["algorithms"][0]["params"] == expected,
                        "Time Machine source differs from its initial policy",
                    )
            else:
                _check(
                    sampling == steps[0]["sampling"] and "time_policy" not in frame,
                    "sampling changed",
                )
            target = source if offset else report["target"]
            _check(len(done) < 2, "steps after both paths reached EOS")
            observed = {}
            raw = {}
            for lane, name in (("a", source), ("b", target)):
                d = frame[lane]
                _check((lane in done) == (d is None), "path missing early or continued after EOS")
                if d is None:
                    continue
                _check(d["algorithm"] == name, "incorrect one-step algorithm schedule")
                rows = d["rows"]
                _check(1 <= len(rows) <= policy.top_k, "invalid retained support")
                _check(rows == sorted(rows, key=lambda r: (-r[2], r[0])), "incorrect top-k order")
                for token, x, marked, g in rows:
                    _check(
                        type(token) is int
                        and 0 <= token < vocab
                        and type(x) in (int, float)
                        and math.isfinite(x)
                        and isinstance(report["labels"][str(token)], str),
                        "invalid candidate",
                    )
                    if report["parent_schema"] == TIME and (offset or lane == "a"):
                        _check(marked in (x, x + tape["bias"]), "incorrect Time Machine bias")
                    if same:
                        _check(
                            raw.setdefault(token, x) == x, "mismatched raw logits on shared prefix"
                        )
                    _check(observed.setdefault(token, g) == g, "inconsistent shared draw")
                _check(
                    type(d["id"]) is int and d["id"] == _draw(rows, policy)["winner"],
                    "winner does not replay",
                )
                decisions += 1
                if d["id"] in eos:
                    done.add(lane)
            if same:
                if offset:
                    _check(
                        frame["a"] == frame["b"], "identical histories produced different decisions"
                    )
                else:
                    same = frame["a"]["id"] == frame["b"]["id"]
            digest = report["noise_sha256"][offset]
            _check(re.fullmatch("[a-f0-9]{64}", digest), "invalid field fingerprint")
            if check_noise:
                draws = make_noise(vocab, report["seed"], i)
                _check(
                    digest == _digest(draws)
                    and all(float(draws[t]) == v for t, v in observed.items()),
                    "random stream mismatch",
                )
        _check(len(done) == 2 or len(steps) == horizon, "truncated before horizon")
        return dict(steps=len(steps), decisions=decisions, noise_regenerated=bool(check_noise))
    except (TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f"invalid pulse recording: {exc}") from exc


def pulse_summary(report):
    """Describe observed positional effects. Offsets include the intervention at +0.

    Only pairs count. Total variation and conditional winner disagreement use
    each path's own temperature-scaled, truncated distribution at that position.
    The latter asks about a fresh shared draw with these prefixes held fixed.
    last_change is the last observed mismatch within this window. A stretch of
    matches can end in another mismatch if earlier histories still differ.
    """
    verify_pulse(report)
    changed, tv, switch = [], [], []
    paired = 0
    for offset, frame in enumerate(report["steps"]):
        a, b = frame["a"], frame["b"]
        if a is None or b is None:
            tv.append(None)
            switch.append(None)
            continue
        paired += 1
        if a["id"] != b["id"]:
            changed.append(offset)
        policy = Policy(bias=0, **frame["sampling"])
        p, q = (_draw(d["rows"], policy)["probs"] for d in (a, b))
        tv.append(
            min(1.0, 0.5 * math.fsum(abs(p.get(t, 0) - q.get(t, 0)) for t in p.keys() | q.keys()))
        )
        switch.append(0.0 if p == q else disagreement(p, q))
    return dict(
        paired=paired,
        changed=len(changed),
        first_change=changed[0] if changed else None,
        last_change=changed[-1] if changed else None,
        downstream_changed=sum(i > 0 for i in changed),
        tv=tv,
        switch_probability=switch,
    )


def load_pulse(path):
    """Read a paired JSON recording and replay its retained decisions."""
    report = json.loads(Path(path).read_text("utf-8"))
    verify_pulse(report)
    return report


def save_pulse(report, path):
    """Validate and write a portable paired JSON recording."""
    verify_pulse(report)
    Path(path).write_text(_json(report) + "\n", encoding="utf-8")
