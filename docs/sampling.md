# Sampling Lab

## Can one hotter draw change a story?

At sunrise, a model begins **“As the sun”**. A temperature of 0.9 gives **“rises”**. Raise it to 1.5 for exactly that draw and the same random numbers give **“rose”**. Restore 0.9 immediately.

| Offset | Original | Intervention |
|---|---|---|
| +0 | rises | rose |
| +1 to +11 | over the bakery, the aroma of freshly baked bread and | over the bakery, the aroma of freshly baked bread and |
| +12 | pastries | roasting |
| +13 | fills | vegetables |

All eleven matching tokens still follow different histories. At +12 the choices split again. In [Watermark Lab](pulse.md), a one-step Gamma intervention on the same input also selects **“rose”**. With the original decoder restored, both experiments then have identical input IDs, policies and random fields in their respective branches. Their full 24-token windows match across experiments.

~~~python
from elsewhen import compare

match = compare("bakery", "sampling-bakery-warm")
assert match["matched_baseline"] and match["identical_observed_ids"]
~~~

## Replay the eight pairs offline

From an installed copy, run this with Python alone.

~~~python
from elsewhen import sampling

for case in sampling.cases():
    print(case["id"], case["intervention"])
    for arm in ("a", "b"):
        print(arm, case["prefix"] + "".join(case[arm]))
~~~

Each view uses `lab="Sampling Lab"` and `unit="token"`. The shared generated `prefix` covers the first three tokens. Both token lists start at the fourth token, `at=3` in zero-based indexing. Compare `a_ids` with `b_ids` at equal offsets. These are fixed-position differences and can include shifts in wording or punctuation.

The two contexts were selected from the Watermark Lab panel after inspecting candidate choices. They illustrate particular mechanisms. Frequencies below describe only these recorded paths. Each cell reports the first winning token in B and the count of different token IDs in 24 positions, including the intervention.

| Context | Baseline A | T = 1.5 | T = 0.4 | Top-p = 0.6 | Top-k = 1 |
|---|---|---|---|---|---|
| Bakery · SmolLM2-135M-Instruct · seed 8149478 | rises | rose · 13 | rises · 0 | rises · 0 | rises · 0 |
| Signal · SmolLM2-360M-Instruct · seed 3936764 | stood | turned · 23 | stood · 0 | comma · 23 | ’s · 22 |

Both baselines use temperature 0.9, top-k 20 and top-p 0.95, with zero watermark bias. Each branch changes one parameter once. The model then continues from its own history with the original policy. No token is forced.

## Inspect the decision

Temperature changes which tokens survive nucleus truncation. After “The radio astronomer”, the baseline shortlist has eight tokens. A hotter draw admits sixteen. One of the newcomers is **“turned”**, with a 1.94% chance under the new policy. It wins this draw.

~~~python
from elsewhen import sampling

report = sampling.verify()
signal = next(p for p in report["probes"] if p["id"] == "sampling-signal-warm")
print(signal["support_size"])          # {'a': 8, 'b': 16}
print(signal["b_winner_probability"])  # {'a': 0.0, 'b': 0.019379...}
print(signal["switch_probability"])    # 0.264998...
print(signal["differing_offsets"])     # all offsets except +2
~~~

The **switch probability** integrates over ideal shared independent Gumbel draws at this fixed prefix. It is the chance of unequal winners at +0. The offset list comes from one realized continuation. For the bakery, cooling has a 44.87% switch probability and leaves the entire observed path unchanged.

For a different local question, replay the same logits at any temperature in the supported range. This calculation stops at the selected decision. A new continuation requires model inference.

~~~python
from dataclasses import replace
from elsewhen import sampling
from wmtrace.time import inspect_step

pair = sampling.provenance("sampling-signal-warm")
tape = pair["a"]
for temperature in (0.4, 0.9, 1.1, 1.3, 1.5):
    policy = replace(sampling.BASE, temperature=temperature)
    decision = inspect_step(tape, pair["at"], policy)
    winner = decision["alternative"]["winner"]
    print(temperature, tape["labels"][str(winner)], decision["switch_probability"])
~~~

## Audit and reproduce

`sampling.provenance(case_id)` returns two complete `wmtrace.time/1` tapes, including the prompt, model revision, prefix decisions, per-step policies and retained candidate logits and draws. The zero-based panel index `trial` is 106 for the bakery and 388 for the radio astronomer. Each `noise_sha256` entry hashes the full vocabulary's little-endian float64 Gumbels. Entry zero covers the intervention.

- `sampling.verify()` checks the pinned recording digest, replays all 270 stored decisions across ten tapes, verifies restoration of the baseline and compares draws at every shared candidate address. Some decisions repeat because each tape stores its prefix. This offline pass trusts the recorded model logits.
- `sampling.verify(check_noise=True)` also regenerates all random fields using PyTorch and checks the full-field hashes for the 24-step windows.
- For an independent model pass, install the inference dependencies, [download the two pinned snapshots](models.md#get-the-example-checkpoints) and run the following from a source checkout.

~~~sh
python -m pip install '.[hf]'
python examples/record_sampling.py --smol-135m ./smol-135m --smol-360m ./smol-360m --check
~~~

The script regenerates every path, recomputes each model frame, checks both plain paths against the original Watermark Lab panel, then compares all eight pairs to the bundle. Replace `--check` with `--output my-sampling.json.gz` to write a separate capture. The original run used CPU float32, eager attention, two threads, PyTorch 2.13.0 and Transformers 5.14.1. Exact logits can differ across platforms and library versions even if all token IDs agree.
