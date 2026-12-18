"""Reproducible, shared-noise sampling for one fixed language-model prefix.

Only capture (compress and make_noise) imports PyTorch. A portable candidate
row stores [token ID, raw model logit, green flag, standard Gumbel draw].
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from hashlib import blake2s


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


@dataclass(frozen=True)
class Policy:
    """Apply green bias, temperature, exact top-k, then inclusive-prefix top-p."""

    bias: float = 2.0
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.95

    def __post_init__(self):
        if not _finite(self.bias) or not 0 <= self.bias <= 8:
            raise ValueError("bias must be in [0, 8]")
        if not _finite(self.temperature) or not 0.1 <= self.temperature <= 3:
            raise ValueError("temperature must be in [0.1, 3]")
        if type(self.top_k) is not int or not 1 <= self.top_k <= 256:
            raise ValueError("top_k must be an integer in [1, 256]")
        if not _finite(self.top_p) or not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")


def make_noise(size: int, seed: int, step: int):
    """Draw CPU float64 Gumbels indexed by absolute generation step and token.

    Each step initializes its own CPU generator. CPU random streams may use
    only 32 seed bits. An odd stride assigns distinct seeds across a run.
    Reuse the same seed, step and vocabulary across all paired continuations.
    """
    if type(size) is not int or size <= 0:
        raise ValueError("size must be a positive integer")
    if type(seed) is not int or type(step) is not int or not 0 <= step < 2**32:
        raise ValueError("expected an integer seed and a step in [0, 2**32)")
    import torch

    base = int.from_bytes(blake2s(str(seed).encode("ascii"), digest_size=4).digest(), "little")
    rng = torch.Generator(device="cpu").manual_seed((base + 0x9E3779B9 * step) % (2**32))
    u = torch.rand(size, generator=rng, device="cpu", dtype=torch.float64)
    # torch.rand uses [0, 1). Replace an exact 0 by a half-bin to keep draws finite.
    return u.clamp_min_(2.0**-54).log_().neg_().log_().neg_()


def compress(logits, green, noise, capacity: int) -> list:
    """Keep up to capacity finite logits per color, resolving ties by token ID.

    Within each color every policy adds a constant bias and divides by a
    positive scalar. Hence no token ranked below capacity in its own color
    can enter the global top-k for k <= capacity. Omit masked (-inf) tokens.
    """
    import torch

    if type(capacity) is not int or not 1 <= capacity <= 256:
        raise ValueError("capacity must be an integer in [1, 256]")
    for name, x, dtype in (
        ("logits", logits, torch.float32),
        ("green", green, torch.bool),
        ("noise", noise, torch.float64),
    ):
        if (
            not isinstance(x, torch.Tensor)
            or x.device.type != "cpu"
            or x.ndim != 1
            or x.dtype != dtype
            or x.numel() == 0
            or x.shape != logits.shape
        ):
            raise ValueError(f"{name} must be a matching nonempty 1-D CPU {dtype} tensor")
    logits = logits.detach()
    if not torch.isfinite(noise).all() or torch.isnan(logits).any() or torch.isposinf(logits).any():
        raise ValueError("expected finite noise and finite or masked logits")

    rows = []
    for color, excluded in ((1, ~green), (0, green)):
        masked = logits.masked_fill(excluded, -math.inf)
        # Torch topk has no tie-order guarantee. Check one more value to
        # detect a split tie and repair the boundary before small-list sorting.
        values, indexes = masked.topk(min(capacity + 1, logits.numel()))
        if len(values) > capacity and values[capacity] == values[capacity - 1] > -math.inf:
            cutoff = values[capacity]
            strict = indexes[values > cutoff]
            tied = (masked == cutoff).nonzero(as_tuple=True)[0]
            indexes = torch.cat((strict, tied[: capacity - len(strict)]))
        else:
            indexes = indexes[:capacity][values[:capacity] > -math.inf]
        rows.extend(
            [i, v, color, g]
            for i, v, g in zip(indexes.tolist(), logits[indexes].tolist(), noise[indexes].tolist())
        )
    if not rows:
        raise ValueError("all logits are masked")
    rows.sort(key=lambda row: (-row[1], row[0]))
    return rows


def race(rows, policy: Policy) -> dict:
    """Replay one categorical draw. The caller must ensure k <= recorded capacity.

    Scores and the chosen log probability use natural logs. Entropy uses bits.
    The random draw for each token stays attached to its ID as ranks change.
    """
    candidates = []
    seen = set()
    for token, raw, green, gumbel in rows:
        if type(token) is not int or token < 0 or token in seen:
            raise ValueError("expected distinct nonnegative integer token IDs")
        if not _finite(raw) or not _finite(gumbel) or type(green) is not int or green not in (0, 1):
            raise ValueError("expected finite logits and noise, and green flags 0 or 1")
        seen.add(token)
        scaled = (raw + policy.bias * green) / policy.temperature
        if not math.isfinite(scaled):
            raise ValueError("scaled logit overflow")
        candidates.append((scaled, token, green, gumbel))
    if not candidates:
        raise ValueError("expected at least one candidate")
    candidates.sort(key=lambda x: (-x[0], x[1]))
    candidates = candidates[: policy.top_k]
    peak = candidates[0][0]
    weights = [math.exp(x[0] - peak) for x in candidates]
    # Explicit sequential sums match browser arithmetic on a top-p boundary.
    total = 0.0
    for weight in weights:
        total += weight
    if policy.top_p < 1:
        cumulative = 0.0
        for j, weight in enumerate(weights, start=1):
            cumulative += weight / total
            if cumulative >= policy.top_p:
                candidates = candidates[:j]
                weights = weights[:j]
                break
        total = 0.0
        for weight in weights:
            total += weight

    probs = {}
    entropy = green_mass = 0.0
    best = None
    for (scaled, token, green, gumbel), weight in zip(candidates, weights):
        p = weight / total
        probs[token] = p
        green_mass += p * green
        if p:
            entropy -= p * math.log2(p)
        rank = (scaled + gumbel, -token)
        if best is None or rank > best:
            best = rank
            winner = token
            logprob = (scaled - peak) - math.log(total)
    return dict(winner=winner, probs=probs, entropy=entropy, green_mass=green_mass, logprob=logprob)
