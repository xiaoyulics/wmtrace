"""Stateless CPU watermark transforms. Torch is needed only at inference time."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import inspect
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
import sys


def _generator(key, domain, data):
    import torch

    h = hashlib.blake2s(digest_size=8, person=domain)
    h.update(key.to_bytes(8, "little"))
    h.update(data)
    seed = int.from_bytes(h.digest(), "little")
    return torch.Generator(device="cpu").manual_seed(seed)


@dataclass(frozen=True)
class Step:
    """Input to a watermark, before sampling the next generated token."""

    index: int
    prompt_ids: tuple[int, ...]
    generated_ids: tuple[int, ...]
    key: int
    model: str

    def __post_init__(self):
        if type(self.key) is not int or not 0 <= self.key < 2**64:
            raise ValueError("watermark key must be an unsigned 64-bit integer")
        if type(self.index) is not int or not 0 <= self.index < 2**64:
            raise ValueError("expected a nonnegative step index below 2**64")
        for field in ("prompt_ids", "generated_ids"):
            ids = tuple(getattr(self, field))
            if any(type(i) is not int or not 0 <= i < 2**64 for i in ids):
                raise ValueError("expected unsigned token IDs")
            object.__setattr__(self, field, ids)

    @property
    def prefix_ids(self) -> tuple[int, ...]:
        return self.prompt_ids + self.generated_ids

    def generator(self, stream: str):
        """Return a fresh CPU generator keyed by position, key and stream label."""
        if not isinstance(stream, str) or not stream:
            raise ValueError("provide a nonempty stream label")
        return _generator(
            self.key, b"wmstep01", self.index.to_bytes(8, "little") + stream.encode("utf-8")
        )


@dataclass(frozen=True)
class Plain:
    """Identity control."""

    def __call__(self, step, logits):
        return logits


@dataclass(frozen=True)
class _Greenlist:
    gamma: float = 0.25
    delta: float = 2.0

    def __post_init__(self):
        if type(self.gamma) not in (int, float) or not 0 < self.gamma < 1:
            raise ValueError("gamma must be strictly between 0 and 1")
        if type(self.delta) not in (int, float) or not math.isfinite(self.delta) or self.delta < 0:
            raise ValueError("delta must be a finite nonnegative number")

    def count(self, size):
        n = int(self.gamma * size)
        if not n:
            raise ValueError("greenlist would be empty for this vocabulary and gamma")
        return n


class KGW(_Greenlist):
    """Contextual greenlist using Transformers' one-token CPU lefthash convention."""

    def __call__(self, step, logits):
        import torch

        if not step.prefix_ids:
            raise ValueError("KGW needs at least one preceding token")
        seed = (step.key * step.prefix_ids[-1]) % (2**64 - 1)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        order = torch.randperm(len(logits), generator=gen, device="cpu")
        logits[order[: self.count(len(logits))]] += self.delta
        return logits


class Unigram(_Greenlist):
    """Fixed grouping following Zhao et al., with explicit little-endian key bytes."""

    def __call__(self, step, logits):
        import numpy as np
        import torch

        digest = hashlib.sha256(step.key.to_bytes(8, "little")).digest()
        seed = int.from_bytes(digest[:4], "little")
        mask = np.arange(len(logits)) < self.count(len(logits))
        np.random.default_rng(seed).shuffle(mask)
        logits[torch.from_numpy(mask)] += self.delta
        return logits


def _gamma_reweight(logits, order):
    """Map the shuffled CDF F to max(0, 2F - 1) without differencing its tail."""
    import torch

    # Only the first atom crossing the midpoint can be partially retained.
    # Use log offsets on the right to preserve small masses that a difference
    # of two rounded CDF values would otherwise set to zero.
    mass = (logits[order] - logits.max()).exp()
    cdf = mass.cumsum(0)
    half = cdf[-1] / 2
    i = int(torch.searchsorted(cdf, half, right=True))
    gain = (2 * (cdf[i] - half) / mass[i]).clamp(max=2.0)
    out = logits + math.log(2.0)
    out[order[:i]] = -math.inf
    out[order[i]] = logits[order[i]] + gain.log()
    return out


@dataclass(frozen=True)
class Gamma:
    """Hu et al. gamma reweight with per-trajectory context history."""

    context_width: int = 5

    def __post_init__(self):
        if type(self.context_width) is not int or self.context_width < 1:
            raise ValueError("context_width must be a positive integer")

    def __call__(self, step, logits):
        import torch

        ids, width = step.prefix_ids, self.context_width
        context = ids[-width:]
        # Derive seen contexts from this path, independent of other lanes or
        # of the order in which the debugger asks for counterfactuals.
        for end in range(len(step.prompt_ids), len(ids)):
            if ids[max(0, end - width) : end] == context:
                return logits
        payload = b"".join(i.to_bytes(8, "little") for i in context)
        gen = _generator(step.key, b"wmgamma1", payload)
        order = torch.randperm(len(logits), generator=gen, device="cpu")
        return _gamma_reweight(logits, order)


_BUILTINS = {"plain": Plain, "kgw": KGW, "unigram": Unigram, "gamma": Gamma}


def builtins():
    """Construct a fresh set of default algorithm instances."""
    return {name: cls() for name, cls in _BUILTINS.items()}


def _validate(logits):
    import torch

    if (
        not isinstance(logits, torch.Tensor)
        or logits.device.type != "cpu"
        or logits.layout != torch.strided
        or logits.ndim != 1
        or not logits.is_floating_point()
    ):
        raise ValueError("expected a 1D CPU floating-point tensor of logits")
    if (
        torch.isnan(logits).any()
        or torch.isposinf(logits).any()
        or not torch.isfinite(logits).any()
    ):
        raise ValueError("expected finite or masked logits with at least one finite entry")


def transform(algorithm, step: Step, logits):
    """Apply one transform to an isolated copy of the complete model scores."""
    import torch

    _validate(logits)
    work = logits.detach().to(dtype=torch.float64, copy=True)
    state = torch.get_rng_state()
    try:
        result = algorithm(step, work)
    finally:
        changed = not torch.equal(state, torch.get_rng_state())
        if changed:
            torch.set_rng_state(state)
    if changed:
        raise ValueError("plugin changed the global Torch CPU RNG. Use step.generator(stream)")
    _validate(result)
    if result.shape != logits.shape:
        raise ValueError("watermark must preserve the vocabulary shape")
    if (torch.isneginf(logits) & torch.isfinite(result)).any():
        raise ValueError("watermark unmasked an excluded token")
    return result.detach().to(dtype=torch.float64, copy=True)


def load_plugin(spec: str):
    """Import a trusted module:object or file.py:object explicitly requested locally."""
    if not isinstance(spec, str):
        raise ValueError("expected module:object or file.py:object")
    source, _, attr = spec.rpartition(":")
    if not source or not attr.isidentifier():
        raise ValueError("expected module:object or file.py:object")
    if source.endswith(".py"):
        path = Path(source).expanduser().resolve(strict=True)
        code = path.read_bytes()
        name = "_wmtrace_plugin_" + hashlib.sha256(code).hexdigest()
        definition = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(definition)
        sys.modules[name] = module
        try:
            # Execute the exact bytes above, even after a rapid same-size edit.
            exec(compile(code, str(path), "exec"), module.__dict__)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    else:
        module = importlib.import_module(source)
    plugin = getattr(module, attr, None)
    if not callable(plugin) or inspect.isclass(plugin):
        raise ValueError("plugin must name a function or callable instance")
    return plugin


def describe(algorithm):
    """Return public metadata. Never inspect closure values or instance state."""
    if not callable(algorithm) or inspect.isclass(algorithm):
        raise ValueError("expected a function or callable instance")
    obj = algorithm if inspect.isroutine(algorithm) else type(algorithm)
    name = getattr(obj, "__name__", "plugin")
    params = getattr(algorithm, "wmtrace_params", {})
    for slug, cls in _BUILTINS.items():
        if type(algorithm) is cls:
            name = slug
            params = asdict(algorithm)
            break
    if not isinstance(params, dict):
        raise ValueError("wmtrace_params must be a JSON object")

    def public_only(value):
        if isinstance(value, dict):
            for k, v in value.items():
                if not isinstance(k, str) or "key" in k.lower():
                    raise ValueError("wmtrace_params requires public string labels without keys")
                public_only(v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                public_only(v)

    public_only(params)
    try:
        path = inspect.getsourcefile(obj)
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None
    except (OSError, TypeError):
        digest = None
    return {
        "name": name,
        "params": json.loads(json.dumps(params, allow_nan=False)),
        "source_sha256": digest,
    }
