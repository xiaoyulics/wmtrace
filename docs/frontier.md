# How much token entropy could this policy recover?

A model that puts 90% of its probability on one of two tokens has entropy 0.325 nats. Allow 0.1 nats of divergence from that reference. How much room is there for a watermark that preserves the new policy on average over keys?

~~~python
from wmtrace.frontier import solve_frontier

front = solve_frontier([{"p": [0.9, 0.1]}], budget=0.1)
print(front["policies"][0], front["entropy"], front["kl"])
~~~

The optimizer assigns the rarer token 25.69% and raises entropy to 0.570 nats. The answer is conditional on the **two supplied choices**. Masked or omitted tokens cannot enter. The same rule applies to the [Qwen recordings](qwen.md). Their unmarked first-step law already includes temperature, top-k and top-p. A calculation on those surviving tokens describes that fixed support.

## What is optimized

This is an independent finite-support implementation of [Gao, Li et al., *Watermarking Post-Trained Language Models on the Entropy Frontier*, §3.1, equations 3–5](https://arxiv.org/html/2612.22262v1#S3.SS1). For each context $x$, supply a strictly positive reference law $p_x$, one reward per supported token and a positive weight. The weights are normalized into $w_x$. Entropy and KL use natural logs.

$$
\max_{q_x}\sum_x w_x H(q_x)
\quad\text{subject to}\quad
\sum_x w_x D_{\rm KL}(q_x\Vert p_x)\le B,\qquad
\sum_x w_x \mathbb{E}_{q_x}[r_x]\ge R .
$$

Both constraints apply to the weighted mean. A single context may spend more than $B$. Omitting the reward floor removes that constraint. Omitting a reward vector assigns zero to all its tokens.

~~~python
contexts = [
    {"p": [0.7, 0.2, 0.1], "reward": [-1, 1, 2], "weight": 3},
    {"p": [0.65, 0.35], "reward": [2, 0], "weight": 1},
]
front = solve_frontier(contexts, budget=0.3, floor=0.9)
print(front["status"], front["reward"], front["min_kl"])
~~~

Rewards above are illustrative inputs. A quality-preservation claim requires a justified reward model or task metric.

## Reading the solution

For an interior solution the optimal policy has the form

$$
q_x(i)\propto p_x(i)^\theta \exp(\mu r_x(i)).
$$

The two coefficients are shared across contexts. At a fixed $\theta$ the mean reward is nondecreasing in $\mu$ because its derivative is the mean within-context variance of reward. The [solver](../src/wmtrace/frontier.py) uses the smallest nonnegative multiplier meeting the floor. For $\theta<1$ this gives the maximizer of mean entropy minus $\theta/(1-\theta)$ times mean KL over the reward-feasible set. Comparing optimality at two penalty values shows that the optimized KL is nonincreasing in the penalty. A second bisection selects the smallest feasible $\theta$.

| Status | Interpretation |
| --- | --- |
| `minimum_kl` | At $\theta=1$ the projection costs `min_kl`. Lower budgets are infeasible. |
| `interior` | The KL budget binds between the two endpoints. |
| `saturated` | At $\theta=0$ the maximum-entropy law already fits. Spending more than `saturation_kl` cannot help. |

The reward multiplier can be zero. At the largest possible reward, only maximizing tokens remain in each context. In that case `mu=None` denotes the limiting tilt when the reward varies. If the two endpoints coincide, the solution is already saturated. The solver uses floating-point arithmetic and allows roundoff at the minimum KL boundary. It raises `ValueError` on invalid inputs and infeasible constraints. [Tests](../tests/test_frontier.py) include a constructed two-context optimum and tied maxima.

## Paired reference and aligned logits

[Definition 3.2 in §3.2](https://arxiv.org/html/2612.22262v1#S3.SS2) uses the difference in aligned and reference log probabilities as an implicit token advantage. Supply nested lists of finite logits at identical histories, with identical token identities and order in each pair.

~~~python
from wmtrace.frontier import bellman_frontier

reference = [[1.1, -3.2, 0.8], [0.0, 0.0]]
aligned = [[3.0, 0.7, 0.0], [0.2, -0.2]]
front = bellman_frontier(reference, aligned, extra_budget=0.03, weights=[1, 3])
~~~

For aligned law $a$, set $r=\log(a/p)$ and choose the floor as the aligned mean reward. The identity $D(q\Vert p)=D(q\Vert a)+\mathbb{E}_q[r]$ makes $a$ the minimum-KL solution at that floor. The helper adds the requested slack to this cost. It analyzes fixed contexts under one shared budget. It does not implement GPU serving or train an aligned checkpoint. Both bundled Qwen models are base models. They do not supply this aligned/reference pair.

## Scope of the watermark interpretation

For a random key $K$ and emitted token $Y$ with marginal law $q$ at a fixed context, the mutual information $I(K;Y)$ cannot exceed $H(q)$. Applying this ceiling to a distortion-free scheme requires that averaging over its key randomness reproduce the policy used in the calculation. A single public key does not establish that property. The frontier quantifies entropy headroom. To study known-key power at a specified false-positive rate, use the [separate detection calculation](detection-limits.md).
