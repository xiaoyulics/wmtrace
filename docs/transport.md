# How much can the choice of coupling change a fork?

Two samplers give the source and intervention their correct token probabilities. One reuses the same Gumbels, the other samples independently. How much of the difference in their propagation counts could be due to the way they pair the winners?

Fix the prefix, the two filtered switch distributions $p,q$, the resumed source policy and every future random field. Let $C_i$ be the token IDs produced when the switch selects $i$, starting with $i$ and ending at EOS or the end of the window. With these conditions fixed, we can evaluate every winner pair once. The only degree of freedom is their joint law at the switch.

## A three-path example

Here token 99 is EOS. If 1 meets 3, their two paired draws both disagree. If 2 meets 3, their second draws agree and their first and third disagree. The fourth draw has no partner.

~~~python
from wmtrace.transport import transport_bounds, verify_transport_bounds

p = {1: 0.25, 2: 0.75}
q = {1: 0.5, 3: 0.5}
paths = {1: [1, 99], 2: [2, 8, 6, 99], 3: [3, 8, 99]}
costs = {
    (i, j): sum(a != b for a, b in zip(paths[i], paths[j]))
    for i in p for j in q
}
result = transport_bounds(p, q, costs)
assert (result["low"], result["high"]) == (1.5, 2.0)
assert verify_transport_bounds(p, q, costs, result)
~~~

| Pair | Mismatches | Minimizing mass | Maximizing mass |
| --- | ---: | ---: | ---: |
| 1, 1 | 0 | 0.25 | 0 |
| 1, 3 | 2 | 0 | 0.25 |
| 2, 1 | 2 | 0.25 | 0.5 |
| 2, 3 | 2 | 0.5 | 0.25 |

Both plans reproduce the same marginals. A change of pairing alone moves the expected count by half a token. The whole interval is attainable by randomly choosing between the two plans before drawing the winner pair.

## Which quantity is bounded?

For a window of $H$ draws including the switch, let

$$
c_{ij}=\sum_{t=0}^{\min(H,|C_i|,|C_j|)-1}
\mathbf{1}\{C_i[t]\ne C_j[t]\}.
$$

EOS counts as a draw. Unpaired positions add zero. Early stopping can reduce this count even if the surviving pairs frequently disagree. Estimating the mismatch **rate among survivors** requires a separate denominator. This interval describes sensitivity to coupling, with no confidence level or population inference.

For each feasible matrix $\pi\ge 0$ with row sums $p$ and column sums $q$, the expected count is $\sum_{ij}\pi_{ij} c_{ij}$. We minimize and maximize this expression. The [shared Gumbel law](coupling.md), the product law and a maximal-agreement law all lie in this feasible set. A fixed pseudorandom field gives a single observed pair, whose realized count can lie outside the interval of expectations.

**One law governs every offset.** Consider four equally likely paths within their respective sides.

| Side | Switch | Next | Last |
| --- | ---: | ---: | ---: |
| Source | 0 | 4 | 6 |
| Source | 1 | 5 | 7 |
| Intervention | 2 | 4 | 7 |
| Intervention | 3 | 5 | 6 |

Pairing 0 with 2 and 1 with 3 eliminates all disagreements at the next draw. Swapping those partners eliminates all disagreements at the last draw. Each pair still has exactly **two** mismatches over the window, including the switch. Adding independently optimized per-offset minima would give one, which no joint law can achieve.

The extrema are conditional on the supplied paths. A plan selected after seeing future fields may exploit that information. To study a coupling chosen before future randomness is known, first estimate each pair's mean cost over future fields, then optimize a common plan. For an equally weighted panel with identical switch distributions, sum the integer cost matrices and divide the resulting endpoints by the panel size. Optimizing separately for each future field answers a different question.

## How to check sharpness

Each endpoint includes a sparse plan of triples $[i,j,\pi_{ij}]$ and a certificate. For the minimum, the certificate gives integer potentials $u_i,v_j$ satisfying $u_i+v_j\le c_{ij}$ for **every** pair. For any admissible law,

$$
\sum_i p_i u_i + \sum_j q_j v_j
= \sum_{ij}\pi_{ij}(u_i+v_j)
\le \sum_{ij}\pi_{ij} c_{ij}.
$$

The returned plan uses only pairs with equality. It therefore attains the lower bound. Reversing the inequality proves the upper bound. The solver verifies both arguments before returning. To check a saved result independently of the optimizer, pass it and the original inputs to **verify_transport_bounds**. Verification checks the plans, both marginals, every dual inequality, equality on used pairs and equality of the primal and dual objectives. This proves optimality for the supplied inputs. Model provenance and the accuracy of the continuation table require separate checks.

| Key | Meaning |
| --- | --- |
| low, high | Binary64 expected counts |
| minimizer, maximizer | Sorted triples of source ID, intervention ID and binary64 mass |
| min_certificate, max_certificate | Each contains the fields below |
| rows, columns | Lists of token ID and integer potential pairs |
| units | Exact positive mass numerators in the corresponding plan's order |
| numerator, denominator | Exact objective fraction. The denominator also applies to every mass. |

## Implementation and scope

Use nonnegative integer token IDs and finite probabilities in $[0,1]$ summing to one within $10^{-12}$. Provide a nonnegative integer cost for **every** positive-support pair, including pairs with zero shared-Gumbel probability. An unobserved continuation leaves costs unknown. Filling in zero would change the optimization problem.

The solver normalizes the exact binary input weights onto a common integer grid. It uses successive shortest augmenting paths on a bipartite network. Forward edges have the pair costs and unlimited capacity. A positive flow permits a reverse edge of the same capacity as that flow, at the negative cost. Reduced costs are nonnegative throughout. After each shortest path, the node prices change by the distances capped at the terminal distance, up to a common shift. The triangle inequality preserves nonnegativity, and the path edges become tight. Augmenting by the integer bottleneck preserves these invariants and strictly reduces the remaining supply. For the maximum the solver uses costs $\max c-c_{ij}$ and converts the potentials back.

The exact mass numerators and objective fraction use decimal strings so JSON readers can preserve integers beyond 53 bits. A displayed mass may round to zero for extremely small inputs. Use the integer fields for exact arithmetic. The algorithm stores a dense cost matrix and sparse positive flows. It targets filtered token supports of a few dozen IDs per side. The standard-library tests include exhaustive small assignment comparisons, tied costs, tiny probabilities and certificate tampering. An optional test compares both endpoints with SciPy's linear programming solver through 40 × 40 supports.
