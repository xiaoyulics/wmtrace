"""Record and intervene on a coupled, autoregressive sampling path."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from typing import Optional

from .race import Policy, compress, make_noise, race

SCHEMA = "wmtrace.time/1"
DEMO_KEY = 15485863
DEFAULT_PROMPT = (
    "Write a short, vivid story. A radio astronomer hears a message "
    "from a star that went dark a hundred years ago. Begin with the message."
)


def _json(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    )


def _hash_step(step):
    """Restore float fields after a JS round trip (2.0 -> 2 and -0.0 -> 0)."""

    def real(x):
        return float(x) or 0.0

    out = step.copy()
    out["rows"] = [[i, real(x), g, real(u)] for i, x, g, u in step["rows"]]
    out["policy"] = {
        k: real(v) if k in ("bias", "temperature", "top_p") else v
        for k, v in step["policy"].items()
    }
    for k in ("raw_entropy", "raw_green", "raw_logz"):
        if k in out:
            out[k] = real(out[k])
    return out


def fingerprint(tape):
    """Identify a path independently of labels, environment and inline previews."""
    data = {k: v for k, v in tape.items() if k not in ("atlas", "info", "labels")}
    data["steps"] = [_hash_step(s) for s in tape["steps"]]
    return hashlib.sha256(_json(data).encode()).hexdigest()


def disagreement(p, q):
    """Probability of unequal winners under iid shared continuous Gumbels.

    p and q are probability dictionaries on a common vocabulary. Exponential
    clocks give a closed form even when their truncated supports differ.
    """
    ids = p.keys() | q.keys()
    agree = 0.0
    for i in p.keys() & q.keys():
        if p[i] > 0 and q[i] > 0:
            agree += 1 / math.fsum(max(p.get(j, 0) / p[i], q.get(j, 0) / q[i]) for j in ids)
    return min(1.0, max(0.0, 1 - agree))


def _step(tape, at):
    if type(at) is not int or not 0 <= at < len(tape["steps"]):
        raise ValueError("step is outside the recording (indices start at 0)")
    return tape["steps"][at]


def inspect_step(tape, at, policy=None):
    """Compare distributions conditional on the same *recorded* prefix.

    base is the sampler before any clamp. Omit its shared-noise switch
    probability when the recorded token was forced.
    """
    step = _step(tape, at)
    original = Policy(**step["policy"])
    if policy is None:
        policy = replace(original, bias=0.0)
    if policy.top_k > tape["capacity"]:
        raise ValueError("top_k exceeds retained per-color capacity")
    a, b = (race(step["rows"], p) for p in (original, policy))
    return dict(
        recorded=step["id"],
        forced=step["forced"],
        base=a,
        alternative=b,
        switch_probability=None if step["forced"] else disagreement(a["probs"], b["probs"]),
    )


def replay(tape):
    """Model-free check of every stored decision against candidate evidence."""
    if not isinstance(tape, dict) or tape.get("schema") != SCHEMA:
        raise ValueError("expected wmtrace.time/1")
    cap = tape["capacity"]
    if type(cap) is not int or not 1 <= cap <= 256 or not tape["steps"]:
        raise ValueError("invalid capacity or empty recording")
    forced = 0
    for i, step in enumerate(tape["steps"]):
        policy = Policy(**step["policy"])
        if policy.top_k > cap or not 1 <= len(step["rows"]) <= 2 * cap:
            raise ValueError(f"bad support at step {i}")
        result = race(step["rows"], policy)
        green_count = sum(r[2] for r in step["rows"])
        if max(green_count, len(step["rows"]) - green_count) > cap:
            raise ValueError(f"per-color capacity exceeded at step {i}")
        if type(step["forced"]) is not bool or type(step["id"]) is not int:
            raise ValueError("invalid step metadata")
        if step["forced"]:
            forced += 1
            if step["id"] not in {r[0] for r in step["rows"]}:
                raise ValueError(f"forced token missing at step {i}")
        elif result["winner"] != step["id"]:
            raise ValueError(f"replay mismatch at step {i}")
        if str(step["id"]) not in tape["labels"]:
            raise ValueError(f"missing token label at step {i}")
    return dict(
        steps=len(tape["steps"]),
        matched=len(tape["steps"]) - forced,
        forced=forced,
        sha256=fingerprint(tape),
    )


def load_tape(path):
    tape = json.loads(Path(path).read_text("utf-8"))
    replay(tape)
    return tape


def save_tape(tape, path):
    replay(tape)
    Path(path).write_text(_json(tape) + "\n", encoding="utf-8")


def _validate(steps, policy, capacity, seed, gamma):
    if type(steps) is not int or not 1 <= steps <= 2048:
        raise ValueError("choose 1..2048 generated steps")
    if type(seed) is not int or not 0 <= seed < 2**53:
        raise ValueError("use a nonnegative integer seed below 2**53")
    if type(capacity) is not int or not policy.top_k <= capacity <= 256:
        raise ValueError("choose a per-color capacity between top_k and 256")
    if type(gamma) not in (float, int) or not 0 < gamma < 1:
        raise ValueError("gamma must be in (0,1)")


class TimeMachine:
    """One local, single-user autoregressive debugger. Model loads on construction."""

    def __init__(self, snapshot=None, *, key=DEMO_KEY, threads=2, engine=None):
        if type(key) is not int or not 0 < key < 2**64:
            raise ValueError("expected a positive uint64 research key")
        if engine is None:
            from .engine import Engine

            engine = Engine(snapshot, threads=threads)
        self.engine = engine
        self._key = key
        self._prompt = None
        self._labels = {}

    def _start(self, prompt_ids):
        if self._prompt != prompt_ids:
            self.engine.start(list(prompt_ids))
            self._prompt = list(prompt_ids)

    def _frame(self, ids, seed, i, gamma, capacity):
        logits = self.engine.logits(ids)
        green = self.engine.green(ids[-1], self._key, gamma)
        noise = make_noise(len(logits), seed, i)
        rows = compress(logits, green, noise, capacity)
        logp = logits.double().log_softmax(0)
        p = logp.exp()
        return dict(
            rows=rows,
            raw_entropy=float(-(p * logp).nansum() / math.log(2)),
            raw_green=float((p * green).sum()),
            raw_logz=float(logits.double().logsumexp(0)),
        )

    def _roll(self, tape, steps, policy, *, parent=None, once=False, force=None):
        self._start(tape["prompt_ids"])
        ids = tape["prompt_ids"] + [s["id"] for s in tape["steps"]]
        start = len(tape["steps"])
        for i in range(start, start + steps):
            p = policy
            if once and i > start:
                p = Policy(**parent["steps"][min(i, len(parent["steps"]) - 1)]["policy"])
            frame = self._frame(ids, tape["seed"], i, tape["gamma"], tape["capacity"])
            if parent is not None and i == start and frame["rows"] != parent["steps"][i]["rows"]:
                raise ValueError(
                    "fork prefix differs from capture. Check model, key, engine and precision"
                )
            override = i == start and force is not None
            token = force if override else race(frame["rows"], p)["winner"]
            if override and (type(token) is not int or token not in {r[0] for r in frame["rows"]}):
                raise ValueError("force must be a token ID from this step's retained candidates")
            tape["steps"].append(dict(frame, id=token, forced=override, policy=asdict(p)))
            ids.append(token)
            if token in self.engine.eos_ids:
                break
        used = {r[0] for s in tape["steps"] for r in s["rows"]}
        for tid in used - self._labels.keys():
            self._labels[tid] = self.engine.piece(tid)
        tape["labels"] = {str(k): self._labels[k] for k in sorted(used)}
        tape["text"] = self.engine.decode(ids[len(tape["prompt_ids"]) :])
        return tape

    def record(
        self,
        prompt=DEFAULT_PROMPT,
        *,
        steps=72,
        seed=2026,
        policy=Policy(),
        capacity=64,
        gamma=0.25,
    ):
        """Generate a fresh path using the debugger's shared-noise sampler."""
        _validate(steps, policy, capacity, seed, gamma)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("a nonempty prompt is required")
        tape = dict(
            schema=SCHEMA,
            prompt=prompt,
            prompt_ids=self.engine.encode(prompt),
            info=self.engine.info,
            seed=seed,
            gamma=gamma,
            capacity=capacity,
            key_mode="public-hf-demo" if self._key == DEMO_KEY else "external",
            sampler="lefthash-1/gumbel-v1",
            steps=[],
        )
        return self._roll(tape, steps, policy)

    def fork(
        self, tape, at, *, policy: Optional[Policy] = None, steps=None, once=False, force=None
    ):
        """Keep [0, at), then sample again with the same per-step/token Gumbels.

        With once=True the parent's scheduled policy resumes after one step.
        A force intervention pins the first ID, even outside the sampling support.
        """
        from copy import deepcopy

        s = _step(tape, at)
        if steps is None:
            steps = len(tape["steps"]) - at
        if policy is None:
            policy = replace(Policy(**s["policy"]), bias=0.0)
        _validate(steps, policy, tape["capacity"], tape["seed"], tape["gamma"])
        if tape["schema"] != SCHEMA or tape["prompt_ids"] != self.engine.encode(tape["prompt"]):
            raise ValueError("incompatible recording or prompt tokenizer")
        if type(once) is not bool:
            raise ValueError("once must be boolean")
        # Check the inherited decisions too, even when the fork frame itself
        # agrees with a fresh model pass. This does not replace verify().
        report = replay(tape)
        result = {
            k: deepcopy(v)
            for k, v in tape.items()
            if k not in ("steps", "text", "atlas", "labels", "fork")
        }
        result["steps"] = deepcopy(tape["steps"][:at])
        result["fork"] = dict(parent=report["sha256"], at=at, once=once, force=force)
        return self._roll(result, steps, policy, parent=tape, once=once, force=force)

    def verify(self, tape):
        """Independently rerun every model forward pass against the recorded IDs."""
        report = replay(tape)
        if self.engine.encode(tape["prompt"]) != tape["prompt_ids"]:
            raise ValueError("prompt encoding mismatch")
        ids = tape["prompt_ids"][:]
        self.engine.start(ids[:])
        self._prompt = ids[:]
        for i, s in enumerate(tape["steps"]):
            frame = self._frame(ids, tape["seed"], i, tape["gamma"], tape["capacity"])
            if any(s[k] != v for k, v in frame.items()):
                raise ValueError(f"model replay mismatch at step {i}")
            ids.append(s["id"])
        if self.engine.decode([s["id"] for s in tape["steps"]]) != tape["text"]:
            raise ValueError("decoded text mismatch")
        return dict(report, model_frames=len(tape["steps"]))


def _evidence(step, policy=None):
    r = race(step["rows"], policy or Policy(**step["policy"]))
    tid = step["id"]
    green = next(v[2] for v in step["rows"] if v[0] == tid)
    return [tid, green, r["probs"].get(tid, 0.0), r["green_mass"], r["entropy"]]


def summarize(tape, start=0):
    """Compact display-only suffix. Probabilities on forced steps precede clamping."""
    return [_evidence(s) for s in tape["steps"][start:]]


def preset(tape, at, mode):
    s = _step(tape, at)
    old = Policy(**s["policy"])
    if mode in ("off", "pulse"):
        return replace(old, bias=0), mode == "pulse", None
    if mode == "strong":
        return replace(old, bias=3.6), False, None
    if mode == "cold":
        return replace(old, temperature=0.35), False, None
    if mode == "force":
        others = sorted(s["rows"], key=lambda r: (-(r[1] + old.bias * r[2]), r[0]))
        return old, True, next(r[0] for r in others if r[0] != s["id"])
    raise ValueError("unknown branch preset")


def build_atlas(
    machine, tape, *, horizon=32, modes=("off", "pulse", "strong", "cold", "force"), progress=None
):
    """Materialize paired suffixes at every step of a single-policy base run.

    If the two policies choose the same ID, their next prefixes coincide.
    Reuse only identical (prefix, subsequent schedule, absolute step) states.
    After a split every continuation requires fresh autoregressive inference.
    """
    replay(tape)
    if type(horizon) is not int or not 1 <= horizon <= 2048:
        raise ValueError("invalid horizon")
    if any(s["policy"] != tape["steps"][0]["policy"] or s["forced"] for s in tape["steps"]):
        raise ValueError("atlas needs a single unforced policy")
    n = len(tape["steps"])
    original = summarize(tape)
    branches = {m: [None] * n for m in modes}
    labels = {}
    for at in reversed(range(n)):
        count = min(horizon, n - at)
        s = tape["steps"][at]
        once_cache = {}
        for mode in modes:
            p, once, forced = preset(tape, at, mode)
            winner = forced if forced is not None else race(s["rows"], p)["winner"]
            if winner == s["id"]:
                first = _evidence(s, p)
                tail = (
                    [] if count == 1 else (original[at + 1 :] if once else branches[mode][at + 1])
                )
                out = [first] + tail[: count - 1]
            elif once and winner in once_cache:
                first = _evidence(dict(s, id=winner), p)
                out = [first] + once_cache[winner][1:]
            else:
                child = machine.fork(tape, at, policy=p, steps=count, once=once, force=forced)
                out = summarize(child, at)
                if once:
                    once_cache[winner] = out
                for token, *_ in out:
                    if str(token) not in tape["labels"]:
                        labels[str(token)] = child["labels"][str(token)]
            branches[mode][at] = out
        if progress:
            progress(n - at, n)
    return dict(tape, atlas=dict(branches=branches, labels=labels, horizon=horizon))
