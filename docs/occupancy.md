# How many different winners does one draw produce?

Suppose four interventions choose token IDs 12, 12, 8 and 4, and the baseline chooses 4. One alternative ID appears once (8) and another appears twice (12). The observed counts are $[1,1,0,0]$. Three interventions changed the winner, producing two distinct alternatives.

`occupancy` computes the **expected counts** for a fresh draw at one fixed prefix. Entry `k - 1` is the expected number of distinct IDs chosen by exactly $k$ interventions and absent from the baseline winner. Entries can exceed one.

~~~python
from elsewhen.occupancy import occupancy

rows = [
    {0: 0.50, 1: 0.50},  # baseline
    {0: 0.25, 1: 0.75},  # favors token 1
    {0: 0.75, 1: 0.25},  # favors token 0
]
assert occupancy(rows) == [0.5, 0.0]
assert occupancy(rows, mode="independent") == [0.625, 0.1875]
~~~

With shared noise the two interventions move the binary threshold in opposite directions. They cannot both switch away from the baseline on the same draw. With independent noise both can switch, even when the probabilities are unchanged.

Pass one baseline followed by $J$ treatment distributions, $1 \le J \le 7$. Use the same token vocabulary and probabilities **after** filtering and renormalization. Keys are nonnegative integer IDs. Missing entries have zero mass. Each arm must sum to one within $10^{-12}$ and is normalized by its actual sum.

## Shared Gumbels

Let $W_i$ be the winner in arm $i$, with $i=0$ denoting the baseline. For any nonempty subset $S$ of arms, define $a_S(v)$ as the probability that every arm in $S$ chooses token $v$. If any selected arm assigns it zero probability, this event is impossible. Otherwise,

$$
a_S(v) =
\left(\sum_u \max_{i\in S}\frac{p_i(u)}{p_i(v)}\right)^{-1}.
$$

To see why, take independent unit-rate exponential clocks $E_u$ over IDs. Then $-\log E_u$ are standard Gumbels, and maximizing $\log p_i(u)-\log E_u$ is equivalent to minimizing $E_u/p_i(u)$ over positive masses. All arms reuse the same clocks.

Conditional on $E_v=t$, every other clock must exceed $t\max_{i\in S}p_i(u)/p_i(v)$. Multiply those exponential survival probabilities by the density $e^{-t}$ of $E_v$ and integrate from zero to infinity. The density supplies the $u=v$ term in the denominator.

For a nonempty subset of treatments, subtract the event where the baseline also chooses $v$. Summing these probabilities gives the binomial moments of the counts $C_k$.

$$
M_s = \sum_{\substack{S\subseteq\{1,\ldots,J\}\\ |S|=s}}\sum_v
\left(a_S(v)-a_{S\cup\{0\}}(v)\right)
= \sum_{k=s}^J \binom{k}{s}\,\mathbb{E}[C_k].
$$

Each nonbaseline token chosen $k$ times contributes once for every size-$s$ subset of its $k$ voters. Binomial inversion therefore gives

$$
\mathbb{E}[C_k] = \sum_{s=k}^J(-1)^{s-k}\binom{s}{k}M_s.
$$

Two useful checks follow directly. Summing the bins counts expected distinct alternative IDs. Weighting each bin by $k$ and summing gives the expected number of changed arms, $\sum_{i=1}^J \Pr(W_i\ne W_0)$.

## Independent draws

When every arm draws independently, $a_S(v)=\prod_{i\in S}p_i(v)$. Equivalently the number of treatments choosing $v$ has a Poisson-binomial distribution. The implementation multiplies the following polynomials and sums their coefficients at degree $k$ over tokens.

$$
(1-p_0(v))\prod_{i=1}^J \left(1-p_i(v)+p_i(v)z\right).
$$

The prefactor removes the baseline winner. This calculation uses independence **across arms**. Different token counts within one draw may be dependent.

## Scope and precision

The formulas integrate the ideal continuous one-step law. They describe neither a particular recorded field nor later trajectory differences. A high expected count of distinct IDs alone says little about the diversity of their eventual continuations.

The [implementation](../src/elsewhen/occupancy.py) converts binary input probabilities to proportional integer weights. In shared mode it takes ratio maxima and subtracts the baseline intersection with integer arithmetic, then rounds each contribution down on a $2^{-1138}$ grid before inversion. With $V$ supported IDs the absolute error in bin $k$ before final float conversion is bounded by $V\binom{J}{k}2^{J-k}2^{-1138}$, from summing the absolute inversion coefficients. Tiny negative residues within this bound are clipped to zero. Independent mode keeps integer coefficients until final division.

Shared mode takes $O(2^J V^2)$ arithmetic operations in the worst case. Use it on shortlists. Independent mode uses $O(VJ^2)$ arithmetic operations. The [tests](../tests/test_occupancy.py) include exhaustive shared rankings and independent winner tuples.

## A 25-million-draw check

At the 192 recorded switch contexts, keep the first-step distributions fixed. For each context use one baseline and four interventions. Let $c_k$ denote the mean number of nonbaseline IDs chosen by exactly $k$ treatments across these contexts. The fraction of changed choices that share their new ID is the ratio of expected totals

$$
1 - \frac{c_1}{\sum_{k=1}^4 k c_k}.
$$

This weights contexts by their expected number of changed choices. Contexts with no changes contribute zero to both counts. This is different from the unweighted mean of ratios on just the changed contexts.

| Coupling | Expected changed choices per context | Expected distinct alternatives | Fraction shared |
| --- | ---: | ---: | ---: |
| Shared Gumbels, analytic | 0.709576 | 0.567086 | 37.7103% |
| Shared Gumbels, Monte Carlo | 0.709521 | 0.567039 | 37.7128% |
| Independent Gumbels, analytic | 1.316262 | 0.983955 | 43.0187% |

We sampled 131,072 independent fields per context on UNSW Katana, totaling 25,165,824 fields. All five arms see the same token-indexed noise within each field. Every bin agreed with the analytic value within two estimated Monte Carlo standard errors. The error estimates use 32 independent batches, each averaging 4,096 draws at every context. They measure simulation precision conditional on these contexts. The prompts and weights have not been resampled.

~~~sh
python -m pip install numpy
python examples/scale/resample.py prepare
python examples/scale/resample.py audit --output examples/scale/counts.json
# Optional fresh Monte Carlo run
python examples/scale/resample.py run --workers 4
python examples/scale/resample.py audit
elsewhen agent occupancy '{"trial":106}'
~~~

[Archived batch counts](../examples/scale/counts.json) · [Machine-readable comparison](occupancy-audit.json) · [Code](../examples/scale/resample.py)

The original one-draw panel has [66 shared paths among 152 changed trials](indistinguishable.json). Its empirical fraction is a statistic of one realization at each context. The analytic calculation above rerandomizes the switch only. Independent draws additionally change the amount of randomness common to the arms, so differences between the two coupling rows should not be interpreted as effects of the watermark alone.
