# Replay a public ZK-Bind request in Arena

For one fixed request, which word does the copula sampler choose? Change a single decision, then let the original policy take over. This plugin lets you inspect the resulting paths with the [Arena](arena.md) and [One-step Fork](pulse.md) tools.

**Public demonstrations only.** The request slot and nonce are recorded in the report and reused for every prefix. The processor interprets `Step.key` as a public research value. Use the default Arena key of 15,485,863 or another openly shareable test value. For private studies with fresh per-response requests and proof verification, use the [ZK-Bind sampler](zkbind.md) and [dispute workflow](dispute.md).

## Follow the first different word

From a checkout with `python -m pip install '.[hf]'`, use the [pinned 135M snapshot](models.md). The plugin is opt-in.

~~~sh
wmtrace compare --snapshot ./smol-135m \
  --prompt 'Describe the first radio signal from Europa.' \
  --plugin bind=wmtrace.bind_demo:demo --algorithms plain bind \
  --steps 8 --seed 2026 --temperature 1 --top-k 128 --top-p 1 \
  -o request.arena.json --html request.html
wmtrace verify-arena request.arena.json --noise
~~~

On our local SmolLM2-135M run, both paths began with “The first radio signal from Europa was”. At step 8 the plain path chose “reported” and the fixed request chose “detected”. The paths are examples of model behavior. For a one-step intervention at that position, load the original report with the same model and plugin.

~~~python
from wmtrace import Arena, load_arena, verify_pulse
from wmtrace.bind_demo import demo
from wmtrace.engine import Engine

lab = Arena({"smol-135m": lambda: Engine("./smol-135m")})
lab.register("bind", demo)
parent = load_arena("request.arena.json")
fork = lab.intervene(parent, source="plain", target="bind", at=7, horizon=6)
verify_pulse(fork, check_noise=True)
print(fork["prefix_text"], fork["a_text"], fork["b_text"])
~~~

The first alternative decision uses the fixed request. For the next five steps both continuations use plain sampling with the same outer Gumbel field. Reverse `source` and `target` to restore the fixed request on both continuations after one plain draw.

## Read the conditional probabilities

The processor runs [ZK-Bind's own sampler](zkbind.md) on the raw model logits using temperature 1, top 128, slot 45, nonce 9003 and correlation 0.992. It returns logit zero on the selected token and negative infinity everywhere else. Arena sees a one-token distribution. The displayed probability of 1 means **the request has already selected its token**. It says nothing about the model's confidence or the token's frequency over fresh requests.

The plugin receives the prefix and the watermark key. Arena applies its seed, temperature, top-k and top-p after the processor returns. Those outer settings cannot change a singleton winner at a fixed prefix. In particular, **the two samplers do not share their internal randomness**. Varying only the Arena seed leaves the fixed request unchanged on its own path. Counting that path repeatedly as independent samples would misstate uncertainty.

For matched shortlist settings use the headless command above. The live browser caps the outer top-k at 64. You can register a second request in Python with `lab.register("bind64", PublicZKBind(slot=9, nonce=1001, temperature=0.8, top_k=64))` after importing `PublicZKBind` from `wmtrace.bind_demo`. All request parameters are public, and the nonce is recorded as a decimal string to preserve 64-bit precision.

The offline report verifies the retained singleton and the outer random field. Recomputing the internal race requires the model's raw shortlist, the plugin and the same public request settings. The report provides no cryptographic proof.
