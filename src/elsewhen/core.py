"""Paired interventions in deterministic, discrete-time environments.

The user's transition owns the dynamics. The experiment owns the checkpoints,
intervention window and a shared, addressable field of random draws.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Tuple

SCHEMA = "elsewhen.pair/1"
DRAW_SCHEME = "elsewhen.draw/1"


def _validate_json(x):
    # Avoid coercions such as {1: ...} -> {"1": ...}, or tuple -> list.
    if type(x) is dict:
        for k, v in x.items():
            if type(k) is not str:
                raise ValueError("expected string keys")
            _validate_json(v)
    elif type(x) is list:
        for v in x:
            _validate_json(v)
    elif x is not None and type(x) not in (str, bool, int, float):
        raise ValueError("expected a JSON value")


def _pack(x, name="value"):
    """An immutable snapshot, also used for type-sensitive equality and digests."""
    try:
        _validate_json(x)
        return json.dumps(
            x, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{name} must be finite, acyclic UTF-8 JSON with string keys") from exc


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _settings(seed, horizon):
    if type(seed) is not int or not 0 <= seed < 2**53:
        raise ValueError("seed must be a nonnegative integer below 2**53")
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("horizon must be a positive integer")


def _window(horizon, at, duration):
    if type(at) is not int or not 0 <= at < horizon:
        raise ValueError("at must be a zero-based index in the run")
    if type(duration) is not int or not 1 <= duration <= horizon - at:
        raise ValueError("duration must be a positive integer within the remaining horizon")


def _uniform(seed, index, label):
    if type(label) is not str or not label:
        raise ValueError("a draw needs a nonempty string label")
    key = _pack([DRAW_SCHEME, seed, index, label], "draw address")
    bits = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") >> 11
    return bits / 2**53


@dataclass(frozen=True)
class Draws:
    """One absolute step's common random numbers. Labels never advance a cursor."""

    seed: int
    index: int
    _used: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self):
        _settings(self.seed, 1)
        if type(self.index) is not int or self.index < 0:
            raise ValueError("draw index must be a nonnegative integer")

    def uniform(self, label: str) -> float:
        """Return a reproducible value in [0, 1) for this step and semantic label."""
        value = _uniform(self.seed, self.index, label)
        self._used[label] = value
        return value


Step = Callable[[Any, int, Draws, Any], Tuple[Any, Any]]


@dataclass(frozen=True)
class _Frame:
    state: bytes
    observation: bytes
    draws: bytes


@dataclass(frozen=True, init=False)
class Experiment:
    """A fixed-horizon system with transition (state, index, draws, intervention)."""

    step: Step
    seed: int
    horizon: int
    _start: bytes = field(repr=False)

    def __init__(self, start: Any, step: Step, seed: int, horizon: int):
        _settings(seed, horizon)
        if not callable(step):
            raise TypeError("step must be callable")
        object.__setattr__(self, "step", step)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "horizon", horizon)
        object.__setattr__(self, "_start", _pack(start, "start"))

    @property
    def start(self):
        return json.loads(self._start)

    def _rollout(self, prefix, intervention, duration):
        frames = list(prefix)
        state = frames[-1].state if frames else self._start
        for i in range(len(prefix), self.horizon):
            draws = Draws(self.seed, i)
            patch = json.loads(intervention) if i < len(prefix) + duration else None
            result = self.step(json.loads(state), i, draws, patch)
            if not isinstance(result, (tuple, list)) or len(result) != 2:
                raise ValueError(f"step {i} must return (next_state, observable)")
            state = _pack(result[0], f"state at step {i}")
            observation = _pack(result[1], f"observable at step {i}")
            frames.append(_Frame(state, observation, _pack(draws._used)))
        return tuple(frames)

    def run(self) -> Run:
        """Record an unmodified baseline and all of its checkpoints once."""
        return Run(self, self._rollout((), b"null", 0))


@dataclass(frozen=True)
class Run:
    """A reusable baseline. Every fork starts from the original checkpoint."""

    experiment: Experiment
    _frames: tuple = field(repr=False)

    @property
    def observations(self):
        return [json.loads(f.observation) for f in self._frames]

    def state_at(self, index: int):
        """Copy the state before index. The horizon indexes the final state."""
        if type(index) is not int or not 0 <= index <= len(self._frames):
            raise ValueError("checkpoint outside the run")
        return json.loads(self._frames[index - 1].state) if index else self.experiment.start

    def fork(self, at: int, intervention: Any, duration: int = 1) -> Pair:
        """Change B on [at, at + duration), then resume its own unmodified dynamics."""
        exp = self.experiment
        _window(exp.horizon, at, duration)
        patch = _pack(intervention, "intervention")
        branch = exp._rollout(self._frames[:at], patch, duration)
        steps = []
        for i, (a, b) in enumerate(zip(self._frames, branch)):
            steps.append(
                dict(
                    index=i,
                    exposed=at <= i < at + duration,
                    a=json.loads(a.observation),
                    b=json.loads(b.observation),
                    different=a.observation != b.observation,
                    draws_a=json.loads(a.draws),
                    draws_b=json.loads(b.draws),
                    state_a_sha256=_sha(a.state),
                    state_b_sha256=_sha(b.state),
                )
            )
        payload = dict(
            schema=SCHEMA,
            draw_scheme=DRAW_SCHEME,
            seed=exp.seed,
            horizon=exp.horizon,
            start=exp.start,
            at=at,
            intervention=json.loads(patch),
            duration=duration,
            steps=steps,
            summary=_summary(steps, at, duration),
        )
        payload["sha256"] = _sha(_pack(payload))
        return Pair(_pack(payload), self._frames[-1].state, branch[-1].state)


def _summary(steps, at, duration):
    changed = [s["index"] for s in steps if s["different"]]
    again = next((b for a, b in zip(changed, changed[1:]) if b > a + 1), None)
    return dict(
        paired=len(steps),
        exposed=duration,
        changed=len(changed),
        first=changed[0] if changed else None,
        last=changed[-1] if changed else None,
        last_lag=changed[-1] - at if changed else None,
        reappeared=again is not None,
        first_reappearance=again,
        post_exposure_changed=sum(i >= at + duration for i in changed),
    )


@dataclass(frozen=True)
class Pair:
    """A portable record. Accessors return independent copies, including nested values."""

    _data: bytes = field(repr=False)
    _end_a: bytes = field(repr=False)
    _end_b: bytes = field(repr=False)

    def to_dict(self) -> dict:
        return json.loads(self._data)

    @property
    def a(self) -> list:
        return [step["a"] for step in self.to_dict()["steps"]]

    @property
    def b(self) -> list:
        return [step["b"] for step in self.to_dict()["steps"]]

    @property
    def final_states(self) -> Tuple[Any, Any]:
        """A and B endpoint states. Only their digests are exported in the record."""
        return json.loads(self._end_a), json.loads(self._end_b)

    @property
    def summary(self) -> dict:
        return self.to_dict()["summary"]

    @property
    def sha256(self) -> str:
        return self.to_dict()["sha256"]


def verify_pair(record: dict, step: Step = None) -> dict:
    """Check digest, addresses, schedule and measurements. Supply a trusted step to replay."""
    if type(record) is not dict:
        raise ValueError("expected a pair record")
    full = _pack(record, "pair record")
    data = json.loads(full)
    digest = data.pop("sha256", None)
    if _sha(_pack(data)) != digest:
        raise ValueError("pair digest mismatch")
    if data.get("schema") != SCHEMA or data.get("draw_scheme") != DRAW_SCHEME:
        raise ValueError("unsupported pair schema or draw scheme")
    if set(data) != {
        "schema",
        "draw_scheme",
        "start",
        "seed",
        "horizon",
        "at",
        "duration",
        "intervention",
        "steps",
        "summary",
    }:
        raise ValueError("unexpected pair fields")
    seed, horizon, at, duration = (data[k] for k in ("seed", "horizon", "at", "duration"))
    _settings(seed, horizon)
    _window(horizon, at, duration)
    rows = data["steps"]
    if type(rows) is not list or len(rows) != horizon:
        raise ValueError("incomplete pair")
    same_state = True
    for i, row in enumerate(rows):
        if type(row) is not dict or set(row) != {
            "index",
            "exposed",
            "different",
            "a",
            "b",
            "draws_a",
            "draws_b",
            "state_a_sha256",
            "state_b_sha256",
        }:
            raise ValueError(f"unexpected fields at step {i}")
        exposed = at <= i < at + duration
        if type(row["index"]) is not int or row["index"] != i or row["exposed"] is not exposed:
            raise ValueError(f"schedule mismatch at step {i}")
        different = _pack(row["a"]) != _pack(row["b"])
        if row["different"] is not different:
            raise ValueError(f"observation mismatch at step {i}")
        for lane in ("a", "b"):
            state = row[f"state_{lane}_sha256"]
            if type(state) is not str or not re.fullmatch("[0-9a-f]{64}", state):
                raise ValueError(f"invalid state digest at step {i}")
            draws = row["draws_" + lane]
            if type(draws) is not dict or any(
                type(v) is not float or v != _uniform(seed, i, k) for k, v in draws.items()
            ):
                raise ValueError(f"draw mismatch at step {i}")
        states_match = row["state_a_sha256"] == row["state_b_sha256"]
        if same_state and (not exposed or data["intervention"] is None):
            if different or not states_match or row["draws_a"] != row["draws_b"]:
                raise ValueError(f"identical inputs produced different results at step {i}")
        same_state = states_match
    if _pack(data["summary"]) != _pack(_summary(rows, at, duration)):
        raise ValueError("summary mismatch")
    if step is not None:
        run = Experiment(data["start"], step, seed, horizon).run()
        if run.fork(at, data["intervention"], duration)._data != full:
            raise ValueError("replay mismatch")
    return dict(verified=True, sha256=digest, replayed=step is not None)


def routing_step(state, index, draws, intervention):
    """Route a courier one block. State tracks blocks remaining in each direction."""
    if intervention not in (None, "detour"):
        raise ValueError("the routing example accepts 'detour' or None")
    prefer_east = draws.uniform("east") < draws.uniform("north")
    if intervention == "detour":
        prefer_east = not prefer_east
    direction = "east" if prefer_east else "north"
    if not state[direction]:
        direction = "north" if direction == "east" else "east"
    state[direction] -= 1
    return state, direction


def routing_example(seed: int = 42, horizon: int = 12) -> Run:
    """Deterministic grid courier with shared random traffic delays."""
    _settings(seed, horizon)
    start = {"east": (horizon + 1) // 2, "north": horizon // 2}
    return Experiment(start, routing_step, seed, horizon).run()
