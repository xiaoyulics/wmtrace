"""Additional CPU watermark generators. Importing this module requires no model stack."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math


def _positive(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _context_generator(step, width, domain):
    """Reconstruct first use along this branch, including its initial prompt suffix."""
    from .algorithms import _generator

    ids = step.prefix_ids
    context = ids[-width:]
    for end in range(len(step.prompt_ids), len(ids)):
        if ids[max(0, end - width) : end] == context:
            return None
    payload = b"".join(i.to_bytes(8, "little") for i in context)
    return _generator(step.key, domain, payload)


@dataclass(frozen=True)
class SWEET:
    """Apply the existing lefthash greenlist above a raw entropy threshold in nats."""

    gamma: float = 0.25
    delta: float = 2.0
    threshold: float = 1.0

    def __post_init__(self):
        from .algorithms import KGW

        KGW(gamma=self.gamma, delta=self.delta)
        t = self.threshold
        if type(t) not in (int, float) or not math.isfinite(t) or t < 0:
            raise ValueError("threshold must be finite and nonnegative")

    def __call__(self, step, logits):
        import torch

        from .algorithms import KGW

        if not step.prefix_ids:
            return logits
        entropy = torch.special.entr(logits.softmax(0)).sum()
        if entropy <= self.threshold:
            return logits
        return KGW(gamma=self.gamma, delta=self.delta)(step, logits)


def _delta_reweight(logits, uniform):
    """Inverse CDF with left-closed, right-open intervals in token-ID order."""
    import torch

    mass = (logits - logits.max()).exp()
    cdf = mass.cumsum(0)
    winner = torch.searchsorted(cdf / cdf[-1], uniform, right=True)
    result = torch.full_like(logits, -math.inf)
    result[winner] = 0
    return result


@dataclass(frozen=True)
class Delta:
    """Hu et al. delta reweight using a single context-keyed uniform variate."""

    context_width: int = 5

    def __post_init__(self):
        _positive("context_width", self.context_width)

    def __call__(self, step, logits):
        import torch

        gen = _context_generator(step, self.context_width, b"wmdelta1")
        if gen is None:
            return logits
        code = torch.rand((), dtype=torch.float64, device="cpu", generator=gen)
        return _delta_reweight(logits, code)


def _dip_reweight(logits, order, alpha):
    """CDF map (F-alpha)_+ + (F-1+alpha)_+, with partial mass at both cuts."""
    import torch

    if alpha == 0:
        return logits
    ordered = logits[order]
    mass = (ordered - ordered.max()).exp()
    cdf = mass.cumsum(0)
    # Each cut retains a suffix plus part of its crossing atom. Working in gains
    # preserves finite logits in tails where neighboring CDF entries round equal.
    gain = torch.zeros_like(mass)
    for cut in (alpha, 1 - alpha):
        threshold = cdf[-1] * cut
        i = int(torch.searchsorted(cdf, threshold, right=True))
        if i < len(cdf):
            gain[i] += ((cdf[i] - threshold) / mass[i]).clamp(0, 1)
            gain[i + 1 :] += 1
    result = torch.empty_like(logits)
    result[order] = ordered + gain.log()
    return result


@dataclass(frozen=True)
class DiPmark:
    """DiP reweight using the same keyed permutations as Gamma for paired comparisons."""

    context_width: int = 5
    alpha: float = 0.25

    def __post_init__(self):
        _positive("context_width", self.context_width)
        if type(self.alpha) not in (int, float) or not 0 <= self.alpha <= 0.5:
            raise ValueError("alpha must be in [0, 0.5]")

    def __call__(self, step, logits):
        import torch

        gen = _context_generator(step, self.context_width, b"wmgamma1")
        if gen is None or self.alpha == 0:
            return logits
        order = torch.randperm(len(logits), generator=gen, device="cpu")
        return _dip_reweight(logits, order, self.alpha)


_MULTIPLIER = 6364136223846793005


def _synthid_keys(key, depth):
    """Expand the experiment key into nonnegative int64 tournament layer keys."""
    root = key.to_bytes(8, "little")
    keys = []
    for layer in range(depth):
        message = root + layer.to_bytes(8, "little")
        digest = hashlib.blake2s(message, person=b"wmsynth1", digest_size=8).digest()
        keys.append(int.from_bytes(digest, "little") % 2**63)
    return keys


def _context_hash(generated, end, width):
    """HF starts with zero context, then appends generated tokens only."""
    h = 1
    for i in range(end - width, end):
        token = generated[i] if i >= 0 else 0
        h = ((h + token) * _MULTIPLIER + 1) % 2**64
    return h if h < 2**63 else h - 2**64


@dataclass(frozen=True)
class SynthID:
    """Stateless single-sequence SynthID-Text processor for CPU tournament sampling."""

    ngram_len: int = 5
    depth: int = 30
    context_history_size: int = 1024
    sampling_table_size: int = 65536
    sampling_table_seed: int = 0
    skip_first_ngram_calls: bool = False

    def __post_init__(self):
        if type(self.ngram_len) is not int or self.ngram_len < 2:
            raise ValueError("ngram_len must be an integer of at least 2")
        _positive("depth", self.depth)
        _positive("context_history_size", self.context_history_size)
        _positive("sampling_table_size", self.sampling_table_size)
        if self.sampling_table_size > 2**24:
            raise ValueError("sampling_table_size must be at most 2**24")
        if type(self.sampling_table_seed) is not int or not 0 <= self.sampling_table_seed < 2**64:
            raise ValueError("sampling_table_seed must be an unsigned 64-bit integer")
        if type(self.skip_first_ngram_calls) is not bool:
            raise ValueError("skip_first_ngram_calls must be a boolean")

    def __call__(self, step, logits):
        import torch

        ids = step.generated_ids
        n, width = len(ids), self.ngram_len - 1
        start = width if self.skip_first_ngram_calls else 0
        if n < start:
            return logits
        h = _context_hash(ids, n, width)
        # Reconstruct the reference's rolling hash history, including unfilled zeros.
        if h == 0 and n - start < self.context_history_size:
            return logits
        for end in range(max(start, n - self.context_history_size), n):
            if h == _context_hash(ids, end, width):
                return logits

        gen = torch.Generator(device="cpu").manual_seed(self.sampling_table_seed)
        table = torch.randint(0, 2, (self.sampling_table_size,), device="cpu", generator=gen)
        candidates = torch.arange(len(logits), device="cpu", dtype=torch.int64)
        hashes = (candidates + h) * _MULTIPLIER + 1
        probs = logits.softmax(0)
        for layer in _synthid_keys(step.key, self.depth):
            indices = ((hashes + layer) * _MULTIPLIER + 1) % self.sampling_table_size
            bits = table.index_select(0, indices)
            probs = probs * (1 + bits - (bits * probs).sum())
        # HF uses the finite dtype floor for log(0). A hard mask must remain a
        # hard mask in this toolkit, including at the downstream top-k boundary.
        return probs.log().masked_fill(probs <= 0, -math.inf)


def registry():
    """Fresh, immutable default policies. Experiment keys live only on each Step."""
    return {"sweet": SWEET(), "delta": Delta(), "dipmark": DiPmark(), "synthid": SynthID()}
