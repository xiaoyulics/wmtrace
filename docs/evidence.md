# From a token to a watermark hypothesis

[Open the recorded example](https://xiaoyulics.com/wmtrace/evidence.html#case=qwen-1-4-1-synthid&mode=methods&lag=0) · [Switch to public keys](https://xiaoyulics.com/wmtrace/evidence.html#case=qwen-1-4-1-synthid&mode=keys&lag=0) · [Inspect the entropy frontier](https://xiaoyulics.com/wmtrace/evidence.html#case=qwen-1-4-1-synthid&mode=frontier&budget=0.10)

In one Qwen3-1.7B-Base replay, the villagers decide to **move**. The unmarked continuation begins with **make**. The two paths disagree at all 48 recorded positions. How much evidence about the generator is in those 48 differences?

A reader of the marked text sees one sequence. The unmarked twin, random field, seed and true label are hidden from the inference calculation. The viewer reveals them separately for audit. At a known prefix, a single intervention changes the law of the first token. If both branches then use the same conditional decoder with independent fresh future noise, all additional tokens together contribute **zero extra information once the first token is known**. The paths can keep diverging because their histories are different. A reader of a cropped suffix has a different observation problem.

## Three papers, three computations

| Original work | Computation in wmtrace | Scope |
| --- | --- | --- |
| [Li, Gao et al., Watermark Forensics for Generative Models, Section 2.1](https://arxiv.org/pdf/2607.13003#page=7) | [Information profile, posterior, optimal single and list guesses](forensics.md) | The hidden label is a generation method or public candidate key. No human identity claims. |
| [Gao, Li et al., Watermarking Post-Trained Language Models on the Entropy Frontier, Section 3](https://arxiv.org/pdf/2612.22262#page=7) | [Joint entropy optimizer, optional reward constraint, paired-logit helper](frontier.md) | The viewer fixes the retained unmarked support and has no utility labels. Both Qwen checkpoints are base models. |
| [Gao, Li et al., TRACE, Section 4.1, equations (3)–(4)](https://arxiv.org/pdf/2607.08400#page=9) | [Single exponential race and winner score](../src/wmtrace/evidence.py) | Adapted to one token selection. The trajectory encoding, second tally channel and multi-group detector are outside this calculation. |

These are independent implementations of specified components. The results below come from wmtrace's own recordings. [TrajMark](https://arxiv.org/abs/2609.10416) studies actions and tampered segments of coding-agent trajectories. [ZK-Bind](https://arxiv.org/abs/2612.28856) includes a cryptographic verification protocol. The bundled token data and public keys supply neither kind of evidence.

## Change the question, keep the token

On the frozen river prompt, seed 1 yields ID 3271 under SynthID-Text. This is a selected example. Each inference problem starts with its own uniform prior.

| Observer is told | Candidates | Posterior after observing `move` |
| --- | --- | --- |
| Public key, model and prompt | Seven methods | SynthID-Text 90.10%, KGW 4.95%, SWEET 4.95% |
| SynthID-Text, model and prompt | Sixteen public key slots | Slot 11 leads at 51.17%. The recorded source, slot 00, gets 40.29%. |

An alternative [code prompt](https://xiaoyulics.com/wmtrace/evidence.html#case=qwen-1-12-1-synthid&mode=methods) yields only newline ID 198 under the original key and all seven methods. The method posterior equals the prior. With SynthID-Text fixed, 14 of 16 keys yield a newline with probability one and two yield ID 671. The key posterior after a newline is uniform over the remaining 14. The unmarked support here has only one token. A watermark applied **before** truncation can introduce an ID that a fixed-support calculation excludes.

The page expresses information in bits and the entropy frontier in nats. Machine-readable values use nats. One bit equals $\log 2$ nats. A draw's gain is $D_{\mathrm{KL}}(\text{posterior}\Vert\text{prior})$. Average this over the token mixture to obtain mutual information. A one-guess success probability is an expectation over that same mixture. It need not equal the largest posterior on any particular draw.

## What ran on Katana

We rescored the first completion step on the two pinned [Qwen checkpoints](qwen.md), each with the same 24 prompts as the original panel. For each prompt, the [capture program](../examples/qwen/keys.py) computes raw logits once, checks the prompt IDs, masks unavailable tokens and applies each of the seven processors under 16 public experiment keys. The runtime configuration follows the original CUDA bfloat16 run. The masked vocabulary, candidate IDs, raw and transformed scores are recorded for replay, with at most 20 retained candidates per distribution. The sampler then applies temperature 0.9 and top-p 0.95 within that ranked set.

Slot 00 is the existing public key 15485863. The remaining 15 keys are fixed 32-bit labels derived from SHA-256 of `wmtrace.public.slot.N` for decimal N from 1 through 15. The [0.5B](../src/wmtrace/keys-05b.json.gz) and [1.7B](../src/wmtrace/keys-17b.json.gz) bundles include the keys, processor parameters and source hashes. Each model's uncompressed file digest is pinned in [evidence.py](../src/wmtrace/evidence.py).

Across 48 contexts the new run produced **5,376 marked first-step distributions** plus 48 plain distributions. The 384 overlapping sets of retained candidates, including plain, matched the earlier recording exactly. All displayed continuations still come from slot 00. The other slots supply alternative conditional distributions only. Predicted assignment rates integrate over all hypothetical labels and winners with equal label probabilities. Counting how often the displayed answer is slot 00 would evaluate a different problem.

| Model | Seven methods, expected bits | Best method guess | 16 SynthID-Text keys, expected bits | Best key guess |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | 0.968 | 44.06% | 2.316 | 49.66% |
| Qwen3-1.7B-Base | 0.737 | 37.44% | 1.880 | 38.88% |

Numbers are equal-weight means of 24 known-prompt calculations. Guessing uniformly gives 14.29% and 6.25% respectively. The fixed key list is public, finite and selected by design. These are model-based quantities conditional on that registry and sampler. They do not estimate population accuracy, private-key security or real-world authorship. The total variation column in [the summary](evidence.json) measures drift of the candidate mixture from plain. A finite average over keys need not recover the unmarked law.

## A single selection under a counterfactual policy

The frontier slider changes the unmarked probability vector on each prompt's retained support. It maximizes mean entropy under one shared mean KL constraint. See [the solver](frontier.md) for the reward-constrained version.

For each positive-probability token $i$ with mass $p_i$, let $U_i$ be an independent uniform on $(0,1)$. Select the smallest clock $-\log U_i/p_i$. Use the score $-\log(1-U_i)$ of the selected token. Under a null choice independent of the uniforms, flagging when $U_i>1-\alpha$ has probability $\alpha$.

Under the race, the minimum clock has a unit exponential law and is independent of the winner. Given that $i$ wins, its uniform has CDF $u^{1/p_i}$. The resulting single-draw power at false-positive probability $\alpha$ is

$$
\sum_i p_i\left[1-(1-\alpha)^{1/p_i}\right].
$$

~~~python
from wmtrace import selection_race, selection_power

p = {10: 0.75, 20: 0.25}
draw = selection_race(p, {10: 0.5, 20: 0.9})  # illustrated with fixed numbers
assert draw["winner"] == 20
print(selection_power(p, alpha=0.01))
~~~

A fresh secret field is essential for this interpretation. The Qwen replay field is public and shared by the controls. The displayed power is a separate hypothetical calculation. For Qwen3, increasing the mean KL budget from 0 to 0.10 nats moves the maximum mean entropy from 1.302 to 1.625 nats. Single-race power moves from 7.46% to 8.04% at 1% false positives. These values do not establish a gain in text quality or detection power for any of the seven processors.

## Reproduce

~~~sh
wmtrace evidence --html evidence.html --csv evidence.csv > report.json
wmtrace qwen --html qwen.html
wmtrace evidence --case qwen-1-4-1-synthid --mode keys
wmtrace agent --jsonl < examples/qwen/evidence.jsonl
wmtrace frontier examples/qwen/rewards.json --budget 0.15 --floor 0.5
~~~

Place both pages in the same directory for links in both directions. Offline computation uses the Python standard library. For fresh model inference, install the HF extra, use the [pinned snapshots](qwen.md#reproduce-on-local-checkpoints) and run the following from a checkout. Use new output paths.

~~~sh
for model in Qwen2.5-0.5B Qwen3-1.7B-Base
do
  python examples/qwen/keys.py --snapshot "models/$model" --model "$model" \
    --output "$model.keys.json.gz"
done
~~~

The [PBS example](../examples/qwen/keys.pbs) accepts `VENV`, `HUB` and `MODEL` from the operator. A change in backend, precision or checkpoint can break exact agreement. The capture stops if the original reference scores differ. Offline checks validate recorded evidence and file identities. They do not rerun the models.
