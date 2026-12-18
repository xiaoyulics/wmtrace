"""ZK-Bind token sampler and private scoring, arXiv:2612.28856, Algorithms 1 & 3.

The diagnostic return value is sensitive. Only a one-bit decision belongs in
a public dispute alongside a proof. See docs/zkbind.md for protocol choices.
"""

from __future__ import annotations

import math
import secrets
from collections import Counter, deque
from functools import lru_cache
from statistics import NormalDist

from .poseidon import P, permute

_MASK = (1 << 64) - 1
_NORMAL = NormalDist()
_TOKEN_LIMIT = 1 << 31


def _check_int(x, limit, name):
    if type(x) is not int or not 0 <= x < limit:
        raise ValueError(f"{name} must be an integer in [0, {limit})")
    return x


def _size(kappa):
    return 1 << _check_int(kappa, 8, "kappa")


def new_request(kappa=6):
    """Draw a fresh (slot, nonce) once per response, including its first token."""
    return secrets.randbelow(_size(kappa)), secrets.randbits(64)


def windows(tokens):
    """Consecutive token bigrams in order of first appearance in the response."""
    ids = [_check_int(v, _TOKEN_LIMIT, "token") for v in tokens]
    return tuple(dict.fromkeys(zip(ids, ids[1:])))


def _digest(pairs):
    state = len(pairs)
    for h, v in pairs:
        state = permute(state, h, v)[0]
    return state


def document_hash(tokens):
    """Public digest of the ordered unique bigrams used in a dispute."""
    return _digest(windows(tokens))


def _uniform(h, v, nonce, stream):
    # Algorithm 3 leaves seed1 and seed2 unspecified. The 31/31/2 packing
    # keeps each candidate and stream at a distinct address within a request.
    x = ((nonce ^ ((h << 33) | (v << 2) | stream)) + 0x9E3779B97F4A7C15) & _MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK
    return (((x ^ (x >> 31)) >> 12) + 0.5) * 2**-52


def _z(u):
    return _NORMAL.inv_cdf(min(1 - 5e-7, max(5e-7, u)))


def _gumbel(b, neg, h, v, nonce, rho):
    u = (b + _uniform(h, v, nonce, 1)) / 256
    z = _z(1 - u if neg else u)
    e = _z(_uniform(h, v, nonce, 2))
    smooth = _NORMAL.cdf(rho * z + math.sqrt(1 - rho**2) * e)
    return -math.log(-math.log(min(1 - 1e-7, max(1e-7, smooth))))


def sample(token_ids, logits, previous, sk, slot, nonce, *, rho=0.992, kappa=6, top_k=128):
    """Sample one token from aligned token IDs and temperature-scaled logits.

    Shortlist first on the model device for faster evaluation. Ties break by
    lower token ID. The softmax normalizer cancels in the Gumbel race.
    """
    _check_int(sk, P, "sk")
    _check_int(previous, _TOKEN_LIMIT, "previous")
    _check_int(nonce, 1 << 64, "nonce")
    size = _size(kappa)
    _check_int(slot, size, "slot")
    if type(rho) not in (int, float) or not 0 < rho <= 1:
        raise ValueError("rho must lie in (0, 1]")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    ids = [_check_int(v, _TOKEN_LIMIT, "token") for v in token_ids]
    values = list(map(float, logits))
    if len(set(ids)) != len(ids) or len(values) != len(ids):
        raise ValueError("expected one logit per distinct token ID")
    if (
        any(math.isnan(x) or x == math.inf for x in values)
        or max(values, default=-math.inf) == -math.inf
    ):
        raise ValueError("expected finite logits with optional -inf masks and nonempty support")

    half = max(1, size // 2)
    m = slot % half
    block, limb, shift = 1 + m // 32, (m % 32) // 16, 8 * (m % 16)
    candidates = sorted(zip(values, ids), key=lambda row: (-row[0], row[1]))[:top_k]

    def race(candidate):
        logit, v = candidate
        state = permute(sk, previous, v, block)
        b = (state[limb] >> shift) & 255
        return logit - candidates[0][0] + _gumbel(b, slot >= half, previous, v, nonce, rho), -v

    return max((row for row in candidates if row[0] != -math.inf), key=race)[1]


def score_lut(cap=3.2):
    """Definition B.4, scale 64, ties rounded to even."""
    if type(cap) not in (int, float) or not cap > 0:
        raise ValueError("cap must be positive")
    return tuple(round(64 * min(-math.log1p(-(b + 0.5) / 256), cap)) for b in range(256))


def threshold(n, kappa=6, cap=3.2, alpha=1e-4):
    """Smallest integer t with 2**kappa * P(single-slot sum >= t) <= alpha.

    This is a conservative marginal calibration under ideal uniform bytes.
    Integer convolution avoids both Monte Carlo error and FFT roundoff.
    """
    size = _size(kappa)
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive number of unique bigrams")
    if type(alpha) not in (float, int) or not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    return _cutoff(n, size, score_lut(cap), alpha)


@lru_cache(maxsize=512)
def _cutoff(n, size, lut, alpha):
    # F(x) counts the bytes per score. For G = F^n, F G' = n F' G
    # gives g[j] directly from the previous max(lut) coefficients.
    counts = Counter(lut)
    constant = counts.pop(0)
    terms = [(i, (n + 1) * i, count) for i, count in counts.items()]
    history = deque([constant**n], maxlen=max(lut) or 1)
    total = 1 << (8 * n)
    num, den = alpha.as_integer_ratio()
    allowed = total * num // (den * size)
    remaining = total - history[-1]
    j = 1
    while remaining > allowed:
        value = sum((offset - j) * count * history[-i] for i, offset, count in terms if i <= j)
        value //= j * constant
        remaining -= value
        history.append(value)
        j += 1
    return j


def _bytes(sk, h, v, size):
    half = max(1, size // 2)
    base = []
    for block in range(1, (half + 31) // 32 + 1):
        for limb in permute(sk, h, v, block)[:2]:
            base.extend((limb >> shift) & 255 for shift in range(0, 128, 8))
    base = base[:half]
    return base + [255 - b for b in base] if size > 1 else base


def _decision(score, tau_base, sigma, vrf):
    delta256 = 256 * (score - tau_base) - round(64 * sigma) * vrf
    bit = int(delta256 >= 0)
    _check_int((2 * bit - 1) * delta256 - (1 - bit), 1 << 28, "signed witness")
    return bit, delta256


def detect(tokens, sk, *, kappa=6, cap=3.2, sigma=2.5, alpha=1e-4, tau_base=None):
    """Compute the private witness diagnostics and one-bit decision for token IDs.

    Detection receives neither the request nonce nor the selected slot. A caller
    supplying tau_base assumes responsibility for checking that public threshold.
    """
    _check_int(sk, P, "sk")
    size = _size(kappa)
    lut = score_lut(cap)
    if type(sigma) not in (int, float) or not 0 <= sigma < 1 << 22:
        raise ValueError("expected nonnegative, bounded sigma")
    pairs = windows(tokens)
    n = len(pairs)
    if not n:
        raise ValueError("need at least two tokens for bigram detection")
    if size * (n * max(lut) + 1) > 1 << 24:
        raise ValueError("transcript too long for a 24-bit lexicographic comparison")
    if tau_base is None:
        tau_base = threshold(n, kappa, cap, alpha)
    _check_int(tau_base, 1 << 28, "tau_base")
    scores = [0] * size
    h_doc = _digest(pairs)
    for h, v in pairs:
        for m, b in enumerate(_bytes(sk, h, v, size)):
            scores[m] += lut[b]
    # The first maximum is the maximizer of size * score + size - 1 - m.
    score = max(scores)
    slot = scores.index(score)
    vrf = permute(sk, h_doc, 1)[0] & 255
    bit, delta256 = _decision(score, tau_base, sigma, vrf)
    return dict(
        scores=scores,
        slot=slot,
        score=score,
        h_doc=h_doc,
        vrf=vrf,
        tau_base=tau_base,
        delta256=delta256,
        verdict=bit,
        unique_windows=n,
    )


def verdict(tokens, sk, **policy):
    """Return the decision bit alone. A separate proof is required to verify it."""
    return detect(tokens, sk, **policy)["verdict"]


def explain_edit(before, after, sk, *, kappa=6, cap=3.2, sigma=2.5, alpha=1e-4):
    """Private paired audit of two fixed transcripts in integer margin units.

    First value the changed windows at the original winning slot. The remaining
    score change is exactly the gain from selecting the new maximum.
    """
    before, after = tuple(before), tuple(after)
    policy = dict(kappa=kappa, cap=cap, sigma=sigma, alpha=alpha)
    a, b = detect(before, sk, **policy), detect(after, sk, **policy)
    left, right = dict.fromkeys(windows(before)), dict.fromkeys(windows(after))
    lut = score_lut(cap)
    slot = a["slot"]
    changes = []
    for pairs, other, sign in ((left, right, -1), (right, left, 1)):
        for h, v in pairs:
            if (h, v) not in other:
                byte = _bytes(sk, h, v, 1 << kappa)[slot]
                changes.append(
                    dict(previous=h, token=v, added=sign > 0, delta256=sign * 256 * lut[byte])
                )
    components = dict(
        windows=sum(row["delta256"] for row in changes),
        slot_switch=256 * (b["score"] - b["scores"][slot]),
        threshold=256 * (a["tau_base"] - b["tau_base"]),
        dither=round(64 * sigma) * (a["vrf"] - b["vrf"]),
    )
    return dict(
        before=a,
        after=b,
        changes=changes,
        components256=components,
        change256=b["delta256"] - a["delta256"],
    )
