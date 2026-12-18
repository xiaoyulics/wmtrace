# Which token pairs can a shared draw select?

At one fixed prefix, let $p$ and $q$ be the two sampling distributions **after** temperature, top-k and top-p. Give each token ID one independent standard Gumbel and reuse it on both sides. The joint law tells us which pairs of winners are possible and how much probability each carries.

~~~python
from math import fsum
from wmtrace.coupling import joint_draw

p = {0: 0.5, 1: 0.5}
q = {1: 0.5, 2: 0.5}
law = joint_draw(p, q)
flip = fsum(m for (i, j), m in law.items() if i != j)
~~~

| A winner | B wins 1 | B wins 2 | A marginal |
| --- | ---: | ---: | ---: |
| 0 | 1/6 | 1/3 | 1/2 |
| 1 | 1/3 | 1/6 | 1/2 |
| B marginal | 1/2 | 1/2 | 1 |

Both sides choose 1 precisely when its Gumbel is the largest of the three. Thus the probability of changing the token is $2/3$. Independent draws would give $3/4$. Total variation gives a lower bound of $1/2$.

## Derivation

Let $E_k$ be independent exponential clocks of rate one. Since $-\log E_k$ has the standard Gumbel distribution, choosing the largest perturbed log probability is equivalent to choosing the smallest clock divided by its weight. Define

$$
A=\arg\min_k E_k/p_k,\qquad B=\arg\min_k E_k/q_k.
$$

A zero weight means an infinite arrival time. Drop IDs that have zero weight on both sides. Ties between distinct positive clocks have probability zero.

**Same winner.** For $p_i q_i>0$, condition on $E_i=z$. Each other clock must exceed $z\max(p_k/p_i,q_k/q_i)$. Multiplying their survival probabilities, including the density of $E_i$, and integrating $z$ over the positive half-line gives

$$
M_{ii}=\Pr(A=B=i)=
\left(\sum_k\max(p_k/p_i,q_k/q_i)\right)^{-1}.
$$

**Different winners.** For $i\ne j$ with $p_i q_j>0$, set $E_i=p_i x$ and $E_j=q_j y$. The Jacobian is $p_i q_j$. Token $i$ must win the first race and token $j$ the second. In particular,

$$
q_j y\ge p_j x,\qquad p_i x\ge q_i y.
$$

Every remaining clock must exceed $\max(p_k x,q_k y)$. On the indicated region these maxima for tokens $i,j$ equal their assigned clock values. The product of the two clock densities and the survival probabilities of the others therefore contributes $\exp(-\sum_k\max(p_kx,q_ky))$.

Change variables to $r=x+y$ and $u=y/r$. The Jacobian is $r$. Write

$$
t_k=\frac{p_k}{p_k+q_k},\qquad
S(u)=\sum_k\max((1-u)p_k,u q_k).
$$

The two inequalities become $t_j\le u\le t_i$. When $t_i\le t_j$ the pair has zero mass. Otherwise,

$$
M_{ij}=p_i q_j\int_{t_j}^{t_i}\int_0^\infty r e^{-rS(u)}\,dr\,du
=p_i q_j\int_{t_j}^{t_i}\frac{du}{S(u)^2}.
$$

The integrand has an elementary primitive on every interval between adjacent distinct knots. On $[a,b]$, $S$ is affine and strictly positive. Direct integration, including the constant case, yields

$$
\int_a^b S(u)^{-2}\,du=\frac{b-a}{S(a)S(b)}.
$$

Summing these pieces requires no simulation or numerical quadrature. The events $(A=i,B=j)$ partition the sample space up to ties. In particular row and column sums recover $p,q$, and the total mass away from the diagonal recovers the [first-draw disagreement probability](sensitivity.md).

## What to hold fixed

The table integrates over **fresh shared noise at one position**. Fix the prefix, model, sampling settings, processors and all future random fields. If both paths resume the same deterministic source algorithm on their respective histories, each possible first ID $i$ determines one continuation $C_i$. For any outcome defined on all pairs, its conditional expectation is

$$
\sum_{i,j} M_{ij} f(C_i,C_j).
$$

Only one model continuation per distinct first ID is necessary, even when many pairs are possible. A later ID match alone does not justify sharing continuations across different histories.

For a mismatch rate at a later offset, sum mass over pairs with two observed draws and unequal IDs there. Divide by the mass of pairs with two observed draws there. If this denominator vanishes the rate is undefined. EOS can change this denominator. This conditional calculation leaves uncertainty in prefixes and future draws untouched.

If the question holds the **source winner** fixed at $i$ and averages over compatible first-step fields, use row $i$ divided by its sum. Fixing the entire realized first-step field instead determines both winners with certainty.

## Numerical scope and checks

The function takes finite, nonnegative probability dictionaries with integer token IDs. It accepts absolute normalization error up to $10^{-12}$. Each input is treated as proportional to its exact binary weights. Rescaling an entire side by a positive constant leaves that winner unchanged.

The implementation converts each side to integer weights, sorts exact rational knots and accumulates the interval areas with an integer common denominator. Only the final pair masses are rounded to binary64. This preserves small positive cells even when nearby knots both round to 1. Entries that round to zero are omitted. The law models continuous independent clocks. Actual pseudorandom draws, logits and floating-point ties have finite precision.

Use truncated sampling supports. With $n$ positive IDs in the union, the output can contain quadratically many pairs. Integer widths also grow with the number of distinct knots. A full-vocabulary dense matrix can be costly.

The tests enumerate uniform rankings, simulate a weighted Gumbel-max race, check tiny masses and equal ratios, and replay the initial decision of all 768 bundled forks. Across those forks, all realized pairs had positive computed mass. The maximum absolute errors in each marginal and in the comparison to the separate diagonal disagreement formula were at most $2.23\times10^{-16}$. In Trial 106 the particular observed pair carries about **7.00%** of the law, while **56.65%** of the mass changes the first token.
