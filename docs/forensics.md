# What did a single token reveal?

In the [Qwen study](qwen.md), a watermark acts once. Two replies may still disagree dozens of tokens later. How much **new evidence** about the original watermark does each later token give someone who already read the first one?

Under the study’s ideal sampling model, the answer is **zero**. The answer can change if the reader misses the first token, the watermark remains active or the noise in later draws depends on the first draw.

## A finite version of the information profile

Li, Gao et al. define the information profile in [*Watermark Forensics for Generative Models*, §2.1, Proposition 2.6](https://arxiv.org/pdf/2607.13003#page=7). The contribution of position $t$ is $\nu(t)=I(S;X_t\mid X_{<t})$. Its sum equals the mutual information between the hidden variable $S$ and the entire sequence. The paper separates the task of detecting a mark from identifying which secret produced it, and discusses [recovery from a known user registry](https://arxiv.org/pdf/2607.13003#page=9).

Choose what $S$ represents **before** interpreting a result.

- In the Qwen panel, $S$ selects one of seven generation **methods** with equal probability. The model, prompt, public key, switch position and sampling rules are known. The observer sees the sampled token ID. The seed, shared random field and other branches are hidden.
- A registry of **keys** instead requires one candidate distribution per key for a specified method and context. Keys are experimental labels. A posterior over them does not authenticate a person or prove authorship.

At a fixed prefix $h$, supply the prior $\pi_s$ and each candidate’s distribution $q_s(x)$ after all filtering. The predictive distribution is $m(x)=\sum_s\pi_s q_s(x)$. An observed token $x$ updates the registry to $\rho_s(x)=\pi_s q_s(x)/m(x)$. wmtrace reports **nats** using natural logarithms.

| Field | Meaning |
| --- | --- |
| `information` | $\sum_x m(x)D_{\mathrm{KL}}(\rho(x)\Vert\pi)$, the expected information gain at this prefix. |
| `entropy` and `conditional_entropy` | $H(m)$ and $\sum_s\pi_s H(q_s)$. Their difference equals `information`. |
| `prior_entropy` | $H(\pi)$, the maximum possible information gain in expectation. |
| `map_accuracy` | $\sum_x \max_s \pi_s q_s(x)$, optimal probability of identifying the registry entry in one guess. |
| `list_accuracy` | For each $x$, sum the `top_k` largest joint masses $\pi_s q_s(x)$, then sum over $x$. The list size is capped at registry size. |
| `posterior` and `observation_prob` | $\rho(x)$ in registry order and $m(x)$ for a supplied token. An impossible observation raises an error. |
| `surprise` | $D_{\mathrm{KL}}(\rho(x)\Vert\pi)$ for that observation. A rare token can have zero surprise if every candidate assigns it the same probability. |
| `drift_tv` and `mixture_power` | Total variation and [optimal randomized detection power](detection-limits.md) for testing the plain law against $m$ at the given false-positive budget. Both are `None` without `plain`. |

The unmarked reference stays outside the registry. A method-blind test uses the **mixture**. Averaging the powers of seven different tests would instead tell the examiner which method to look for.

## Two small checks

~~~python
from wmtrace.forensics import information_profile, update_registry

a, b = {0: 1}, {1: 1}
r = information_profile([a, b], 0, plain={0: .5, 1: .5}, include_observations=True)
assert r["map_accuracy"] == 1
assert r["observations"]["0"]["posterior"] == [1.0, 0.0]
assert r["mixture_power"] == .01

r = information_profile([a, a], 0, plain=b)
assert r["map_accuracy"] == .5
assert r["mixture_power"] == 1
~~~

In the first experiment, either token identifies its source perfectly, yet the mixture looks exactly like plain text. In the second, the observed token guarantees a mark, but both candidates always emit it.

## Try two real prefixes

~~~python
from wmtrace.qwen import evidence

def inspect(prompt_index):
    # All 64 seeds have identical first-token laws at this prefix.
    event = evidence(f"qwen-1-{prompt_index}-1-kgw")
    laws = {
        method: {int(i): p for i, p in decision["probs"].items()}
        for method, decision in event["decisions"].items()
    }
    plain = laws.pop("plain")
    return information_profile(list(laws.values()), plain=plain)

print(inspect(12)["information"])  # 0
print(inspect(4)["information"])   # about 1.0593 nats
~~~

For Qwen3-1.7B-Base, the [Python function prefix](https://xiaoyulics.com/wmtrace/qwen.html#case=qwen-1-12-1-kgw&lag=0) leaves only token 198 under every method and the plain sampler. The best guess succeeds with probability $1/7$. The [frozen river prefix](https://xiaoyulics.com/wmtrace/qwen.html#case=qwen-1-4-1-kgw&lag=0) raises the optimal one-guess accuracy to 58.69%.

| Mean across 24 known prompts | Information (nats) | One guess | Three guesses | Mixture power at 1% |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | 0.6707 | 44.06% | 80.35% | 16.15% |
| Qwen3-1.7B-Base | 0.5108 | 37.44% | 72.59% | 12.70% |

Each row averages the conditional calculations across prompts with an independent 1% budget per prompt. The 64 replay seeds are not additional candidate secrets. These numbers describe the stored probability laws under ideal fresh draws.

## Follow a fixed secret across a sequence

At each step, score **every** registry entry on the same observed prefix. The posterior becomes the next prior. Here the first token is a fair bit and the second is its XOR with the secret bit.

~~~python
fair = {0: .5, 1: .5}
out = update_registry([
    ([fair, fair], 1),
    ([{1: 1}, {0: 1}], 0),
])
assert out["steps"][0]["information"] == 0
assert out["posterior"] == [0.0, 1.0]
~~~

Each reported gain is conditional on the prefix actually visited. Computing $\nu(t)$ in general requires averaging these gains over **all** possible prefixes with their correct probabilities. The Qwen one-step design has a shortcut. At every later observed prefix the decoder uses the same unmarked kernel across candidates. The posterior therefore stays unchanged for any continuation of positive probability. This says nothing about what a reader could infer from a cropped suffix alone.

Top-k and top-p truncation can leave a marked token with zero plain probability. KL divergence to the plain law is then infinite, even with finite mutual information about the registry. This finite calculation assumes neither a distortion-free scheme nor a stationary source. It does not establish the paper’s asymptotic sample-complexity or edit-localization guarantees.

[Implementation](../src/wmtrace/forensics.py) · [Finite checks](../tests/test_forensics.py) · [Paper](https://arxiv.org/abs/2607.13003)
