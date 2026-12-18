# How much can one marked token reveal?

**A watermark can change more tokens and still be harder to detect at a low false-positive rate.** On both models in the [Qwen panel](qwen-limits.json), Gamma has a higher probability of changing the winner than KGW. Yet KGW has higher optimal power at a 1% false-positive budget.

| Model | Method | Shared-draw switch | Marked-only mass | Power at 1% |
|---|---|---:|---:|---:|
| Qwen2.5-0.5B | KGW | 36.70% | 8.25% | 11.12% |
| Qwen2.5-0.5B | Gamma | 42.93% | 5.92% | 7.84% |
| Qwen3-1.7B-Base | KGW | 29.23% | 8.37% | 12.47% |
| Qwen3-1.7B-Base | Gamma | 33.65% | 3.41% | 5.17% |

These are conditional calculations averaged equally over 24 prompts per model. Each prompt gets its own 1% constraint. The laws include the experiment's masks, temperature 0.9, top-k 20 and top-p 0.95. Truncation can make a token impossible under the plain arm. Changing the sampler can change that conclusion.

## The observation and the test

Assume the observer knows the model, key, prefix, watermark method, sampler and intervention position. They see **one** generated token ID at that position. They do not see the random field, generation seed or counterfactual winner. Let $p$ and $q$ be the final categorical laws under plain and marked generation.

~~~python
from wmtrace import detection_limit

p = {0: 0.5, 1: 0.5}
q = {1: 0.5, 2: 0.5}
result = detection_limit(p, q, alpha=0.01, include_rule=True)
assert result["reject_probability"] == {2: 1.0, 1: 0.02}
assert result["power"] == 0.51
~~~

A randomized rule flags token $i$ with probability $r_i$. Its maximum power is

$$
\max_{0\le r_i\le 1}\sum_i q_i r_i
\quad\text{subject to}\quad
\sum_i p_i r_i \le \alpha.
$$

First flag every token with $q_i>0$ and $p_i=0$. Their total `marked_only_mass` is the power possible even at zero false positives. Next spend the remaining budget in descending order of $q_i/p_i$. Moving a unit of false-positive budget from a lower ratio to a higher one increases power, which proves optimality. A partially affordable tie group receives the same rejection probability throughout. Omitted IDs have probability zero of rejection. `fpr` can be below `alpha` when power reaches one.

## Three different comparisons

- **Balanced accuracy** maximizes average binary classification accuracy with equal priors. Choosing the larger likelihood at each ID gives $(1+\mathrm{TV})/2$, where $\mathrm{TV}=\frac12\sum_i |q_i-p_i|$. This decision may spend more than 1% on false positives.
- **Shared switch** compares two winners under the [same ideal Gumbel field](coupling.md). In the example, only ID 1 can win both races. Its Gumbel must beat two others, giving a switch probability of $2/3$ even though $\mathrm{TV}=1/2$.
- **Attribution** guesses which of $M$ equally likely methods generated the token. Picking the largest likelihood gives accuracy $\frac1M\sum_i\max_m q_{mi}$. The panel compares seven marked arms, excluding plain. Its prompt-averaged accuracy is 44.06% and 37.44% in table order, against 14.29% chance.

## Why the suffix may diverge without adding evidence

If both arms restore the same transition after the switch and future draws are fresh and independent of the switch, the joint laws for token $i$ and suffix $y$ are $p_i K(y\mid i)$ and $q_i K(y\mid i)$. The suffix factor cancels in the likelihood ratio. Even a long divergence between paired paths adds no information once the first winner is observed.

The panel reuses fixed seeds for replay. The limits integrate fresh ideal draws under the stored conditional laws, which are the same across the 64 seeds. They give no empirical false-positive guarantee on natural text. An unknown key or position, repeated marking, correlated future noise or an observer who knows the seed changes the decision problem.

~~~sh
wmtrace qwen --limits limits.json
wmtrace agent qwen_power '{"model":0,"prompt_index":0}'
~~~

[Implementation](../src/wmtrace/detection.py) · [Exhaustive small-law checks](../tests/test_detection.py)
