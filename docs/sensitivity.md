# How sensitive was the switch?

An intervention can change the sampling distribution and still leave the chosen token unchanged. Separate how often a switch could change the first token from what happened downstream in the recorded draws.

~~~python
import wmtrace as wm

study = wm.load_study()
rows = wm.sensitivity(study)
for row in rows:
    print(row["target"], row["flip_rate"], row["expected_flip"], row["reappeared"])

bakery = wm.sensitivity(
    study, model="smol-135m", prompt=study["plan"]["prompts"][1], seed=8149478, at=3
)
gamma = next(row for row in bakery if row["target"] == "gamma")
trial = study["trials"][gamma["reappeared_indices"][0]]
wm.save_pulse(trial, "bakery.pulse.json")
~~~

The example selects trial 106. At token #4, the shared draw changes “rises” to “rose”. A fresh shared draw at this same prefix would change the token with probability **56.65%**. The two recorded paths agree for 11 tokens and split at #16, choosing “pastries” and “roasting”. In total, 13 of the 24 paired token IDs differ.

## The first draw

At a fixed prefix let *p* and *q* be the two sampling distributions after temperature, top-k and top-p. Assign zero mass off each retained support. With independent standard Gumbels across token IDs, shared between paths, the probability of a change is

$$
1 - \sum_{i:\,p_i q_i>0}
\left(\sum_{j\in\mathrm{supp}(p)\cup\mathrm{supp}(q)}
\max\{p_j/p_i,\, q_j/q_i\}\right)^{-1}.
$$

To see this, write the Gumbels as $-\log E_i$ with independent unit-rate exponential clocks. Condition on $E_i=t$. Token $i$ wins both races exactly when every other clock $E_j$ exceeds $t\max\{p_j/p_i,q_j/q_i\}$. Integrating against the density of $E_i$ gives the summand, with the term for $j=i$ contributing 1 to the denominator. Distinct common winners are mutually exclusive.

* **expected_flip** averages this probability over the observed prefixes. The calculation integrates out only the switch draw under the ideal continuous law. It leaves the model, prefix, key and processors fixed.
* **tv** averages total variation at the switch. For any coupling, the probability of agreement on token $i$ is at most $\min(p_i,q_i)$. Summing gives total variation as a lower bound on disagreement. Shared Gumbels can exceed that bound.
* **flipped** counts unequal IDs at +0 under the recorded draws. **flip_rate** divides by **n**, the number of observed forks for this target. A realized fraction can fall below the probability bound on the expectation.

For example, suppose A is uniform on tokens 0 and 1, and B is uniform on tokens 1 and 2. The two paths agree only if token 1 gets the largest of three Gumbels. The change probability is 2/3 and total variation is 1/2.

## What happened afterward?

The bundled study holds the source unmarked, substitutes one processor for token #4, then returns to the source. Each alternative has 192 starts across two fixed models, six prompts and 16 shared seeds. The window includes the switched token.

| Alternative | Changed at +0 | Expected flip | TV | Split again | Last pair differs | Complete | Mean unequal IDs in complete windows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KGW | 37 | 19.62% | 19.26% | 15 | 36 | 178 | 4.26 |
| Unigram | 35 | 16.05% | 15.72% | 17 | 33 | 180 | 4.11 |
| Gamma | 48 | 20.74% | 19.67% | 22 | 48 | 178 | 5.66 |
| Adaptive | 32 | 14.56% | 14.21% | 15 | 30 | 180 | 3.89 |

* **reappeared** counts each trial once if its first ID changed, the paths later agreed at least once, and another mismatch followed. Across the 152 initial changes, 69 showed this pattern. **reappeared_indices** and **indices** refer to the original zero-based trial list even after filtering.
* **unresolved** counts mismatches on the final paired draw of each trial, which can include EOS. Each trial uses its own stopping point. Short runs can end on the switch itself. A mismatch there says nothing about how many more positions could have differed.
* **complete** counts trials with paired draws through the entire window. **mean_differences** averages the number of unequal IDs in those trials, including +0 and trials with zero mismatches. Completion can depend on the intervention. Check counts before comparing targets.

The function returns one row per target in plan order. The optional filters take an exact model ID, prompt text, generation seed and zero-based fork position. Starts skipped after EOS never enter the denominator. An empty group has zero counts and `None` for undefined means and rates.

These diagnostics describe the chosen panel. Shared seeds and repeated contexts create dependence across observations. For uncertainty and paired comparisons on matching cells, see [Reading propagation curves](intervals.md).
