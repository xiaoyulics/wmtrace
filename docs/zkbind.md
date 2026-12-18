# ZK-Bind · A decision you can replay in private

Two short responses can have almost the same strongest slot score and land on opposite sides of the detector. Was evidence lost, did another slot take the lead, or did the threshold move? Inspect the exact margin locally and send a verifier only the [proof bundle](dispute.md).

This Python implementation follows [Li et al., ZK-Bind, Algorithm 1](https://arxiv.org/pdf/2612.28856#page=15), [Definition B.4](https://arxiv.org/pdf/2612.28856#page=32) and [Algorithm 3](https://arxiv.org/pdf/2612.28856#page=39). It uses standard-library math and the repository's BN254 Poseidon2 parameters. These examples use a **public test key**. Never publish private scores, request slots, nonces or keys from an actual study.

## Reproduce one trajectory

Start with a deterministic fixture of equal logits over sixteen new candidates per step. Token 7 is already in the response. The demonstration intentionally fixes the slot and nonce.

```python
from wmtrace import zkbind

tokens = [7]
for i in range(12):
    candidates = range(16 * i + 32, 16 * i + 48)
    token = zkbind.sample(candidates, [0.0] * 16, tokens[-1], sk=13, slot=45, nonce=9003)
    tokens.append(token)

assert tokens == [7, 46, 56, 76, 88, 103, 113, 142, 149, 166, 191, 197, 222]
report = zkbind.detect(tokens, sk=13)
assert report["slot"] == 45 and report["score"] == 2181
assert report["tau_base"] == 1767 and report["vrf"] == 152
assert report["delta256"] == 81664 and report["verdict"] == 1
assert zkbind.verdict(tokens[:7], sk=13) == 0
```

Detection searches all slots without receiving either request parameter. The winning slot estimates the strongest signal and can differ from the sampled slot. A short marked prefix may still receive a negative decision. Fix the sample length before evaluating a false-positive target. Looking for the first positive prefix changes the test.

## Connect a language model

Draw a secret key once per epoch with `secrets.randbelow(wmtrace.poseidon.P)`. Call `slot, nonce = zkbind.new_request()` once per response. For each token, pass aligned Python sequences of distinct token IDs and temperature-scaled logits, with any excluded candidates masked to negative infinity. The token IDs and the previous token must be nonnegative Python integers below 2³¹. Move only the current shortlist from the model device. A stable descending sort over logits in token-ID order preserves the tie rule at the cutoff.

```python
def choose(logits, previous, sk, request):
    # logits is a one-dimensional PyTorch tensor after any masking and temperature.
    ids = logits.argsort(descending=True, stable=True)[:128]
    return zkbind.sample(ids.tolist(), logits[ids].tolist(), previous, sk, *request)
```

Feed the chosen token back to the model. Initialize `previous` to the last prompt token and update it after every step. Score the **response IDs only**. Its first token supplies the first context and the prompt boundary receives no score. The [Qwen experiment](../examples/qwen/provenance.py) implements this loop for both marked and plain continuations. For external text, agree on the tokenizer revision, normalization and special-token policy in advance. Decoding and re-encoding can change the IDs.

### What stays fixed

| Parameter | Default | Interpretation |
| --- | --- | --- |
| `kappa` | 6 | One slot per response from 2ᵏ slots. Python accepts 0 through 7. |
| `top_k` | 128 | Active shortlist, with lower IDs winning exact ties. |
| `rho` | 0.992 | Correlation in the Gaussian copula. |
| `cap` | 3.2 | Maximum per-window score in nats before quantization. |
| `sigma` | 2.5 | Dither amplitude in nats, yielding an integer step of 160. |
| `alpha` | 0.0001 | Per-response target under the ideal null. |

For each candidate, the implementation selects the slot byte from the low 16 bytes of each of the first two canonical field elements, in little-endian order. Each 32 base slots use one width-four permutation on the key, previous token, candidate and one-based block index. Paired slots use the reflected **continuous** uniform during sampling and the reflected byte during scoring.

The paper leaves the two SplitMix64 seed functions open. wmtrace packs the previous token, candidate and stream number into 31, 31 and 2 bits from high to low, XORs that address with the unsigned 64-bit request nonce, and takes one SplitMix64 step. Stream 1 supplies sub-bin jitter and stream 2 supplies the independent-noise input. The high 52 bits select a bin midpoint in the open unit interval. Repeated addresses in one request reuse those draws. Gaussian input probabilities are clipped to [5×10⁻⁷, 1−5×10⁻⁷] and output probabilities to [10⁻⁷, 1−10⁻⁷] as in Algorithm 3. Sampling maximizes the logit plus the resulting Gumbel value, since the normalization term is common to all candidates.

The seed schedule, token serialization and gnark parameters define this implementation. Cross-implementation replay with the authors' scripts has not been established. Repeated contexts, finite-precision clipping and a finite pseudorandom generator matter when interpreting ideal distributional claims. This is a scalar reference path with no GPU throughput claim.

## Account for an edit

```python
from wmtrace import zkbind

audit = zkbind.explain_edit([1, 2, 1], [1, 4, 1, 2, 5], sk=13)
assert sum(audit["components256"].values()) == audit["change256"]
print(audit["components256"])
print(audit["changes"])  # one row per added or removed unique bigram
```

| Source | Change in integer margin | How it is measured |
| --- | ---: | --- |
| Unique windows | −12,288 | Score the additions and removals at the original winning slot. |
| Slot switch | +65,792 | Recompute the maximum on the edited response. This term is always nonnegative. |
| Threshold | −104,960 | Recalibrate for the new number of distinct bigrams. |
| Dither | −3,200 | Recompute the document-dependent byte. |
| **Total** | **−54,656** | Subtract the original margin from the edited margin. |

Divide by 16,384 to report a margin in nats. The decomposition is directional because it holds the original winner fixed first. Reordering `[1, 2, 1]` to `[2, 1, 2]` leaves the two unique bigrams and every slot score intact. In that example only the dither changes.

## Decision and calibration

1. `windows(tokens)` preserves the order of first occurrence of each adjacent pair. Repeats do not increase the sample size. At least one bigram is required.
2. The table maps byte b to `round(64 * min(-log(1 - (b + 0.5)/256), cap))`, with ties to even. Sum the entries per slot. The earliest maximum wins.
3. `threshold(n)` finds the smallest integer t for which the single-slot upper tail at t, multiplied by the number of slots, is at most alpha. Under independent ideal uniform bytes across distinct bigrams this union bound also covers dependent twins. It does not calibrate an adaptive search across keys, texts or policies.
4. Compute the document digest by folding the ordered unique bigrams with width-three Poseidon2 starting at n. Take the low byte of the first permutation output on the key, digest and one. The margin is `256 * (score - tau_base) - round(64 * sigma) * vrf`. A nonnegative margin yields 1, including exact ties. The nonnegative dither can only raise the threshold.

The single-slot tail is computed with exact integer counts. If F counts how many bytes map to each score, the coefficients of G = Fⁿ count all n-byte sequences by score. The identity F G′ = n F′ G lets us generate each coefficient from a short history. The multislot union bound is conservative. This differs from the empirical maximum calibration in [Proposition C.1](https://arxiv.org/pdf/2612.28856#page=37). For 28 distinct pairs, wmtrace obtains 3,243. The [worked example in Appendix A.3](https://arxiv.org/pdf/2612.28856#page=31) gives 3,246. For private arithmetic replay, `detect(..., tau_base=3246)` overrides calibration. Public verification recomputes the fixed profile and rejects an override that changes the threshold.

The digest commits to the ordered distinct bigrams. Repeating a cycle can leave the digest unchanged. Preserve a separate authenticated transcript if exact token order and multiplicity matter. A valid [Groth16 proof](dispute.md) establishes the detector decision under its committed key. A statistical decision alone cannot establish historical generation or authorship.
