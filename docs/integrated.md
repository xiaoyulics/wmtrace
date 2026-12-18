# Integrate the switch across a panel

How much did the one sampled winner matter? Keep each recorded prefix and all future random fields fixed. At the switch, integrate over the possible pairs of winners and follow the stored continuation from each winner. The source algorithm resumes immediately after the switch. This calculation needs no model calls once the paths are recorded.

```python
from wmtrace import load_study
from wmtrace.atlas import load_bank
from wmtrace.integrated import integrated

study = load_study()
bank = load_bank()
curve = integrated(
    study, bank, target="gamma", reference="kgw",
    seed=3986463, cluster="prompt", reps=1000, random_seed=2026,
)
point = curve[12]
for key in ("estimate", "observed", "low", "high", "status"):
    print(key, point[key])

# Inspect the recorded pair for the first design cell.
i, j = point["indices"][0], point["reference_indices"][0]
gamma, kgw = (study["trials"][k] for k in (i, j))
```

In this illustrative slice of the bundled study, two models and six prompts give 12 starts for one seed. At +12, the recorded Gamma minus KGW difference is +27.27 percentage points. Integrating the switch gives +1.76 points. With only six prompt blocks, its exploratory 95% interval runs from −3.63 to +7.44 points. The comparison illustrates sensitivity to a single draw for each start. It cannot establish an algorithm ranking.

## What gets averaged

A cell fixes model, prompt, generation seed and zero-based switch position. Use `model`, `prompt`, `seed` and `at` for exact filters. Every selected start counts, including a recorded switch that leaves the token unchanged. Starts skipped because the source stopped before reaching the switch remain excluded. When combining tokenizers, one lag means one decoding step in each model.

For cell $c$, let $L_c(i,j)$ be the joint probability of source winner $i$ and intervention winner $j$. Let $x_{ci}(k)$ denote the token at lag $k$ on the path starting with $i$. The winner is at +0. Define $A_{cij}(k)$ to be one if both paths have a draw there, including an EOS draw, and zero otherwise. Then

$$
D(k) = \sum_{c,i,j} L_c(i,j) A_{cij}(k), \qquad
M(k) = \sum_{c,i,j:\,A_{cij}(k)=1} L_c(i,j) \, \mathbf{1}\{x_{ci}(k) \ne x_{cj}(k)\}.
$$

The returned `rate` equals `mismatch_mass / paired_mass`, or $M(k)/D(k)$. This weights each cell in proportion to its probability of having both draws. A cell with zero mass adds zero to both totals. If the entire denominator vanishes, the rate is undefined. Averaging normalized cell rates would weight short continuations differently. Taking the expectation of a random empirical ratio would also answer a different question.

With `reference`, the `estimate` subtracts the reference rate from the target rate. Both sums cover the same starting cells. Each arm retains its own denominator, so the mix of surviving paths can differ between arms. The [matched contrast in curves](intervals.md) instead requires both observed pairs at that lag.

| Output | How to read it |
| --- | --- |
| `n`, `indices`, `reference_indices` | Total selected starts and aligned trial indices, constant across lags. A recording can end before a particular lag. |
| `paired_mass`, `mismatch_mass`, `rate` | Expected paired count, expected mismatches and their ratio for the target. Counts can be fractional. |
| `observed_n`, `observed_mismatches`, `observed_rate` | Corresponding counts and rate on the original recordings. |
| `reference_*` | The same diagnostics for the optional reference. |
| `estimate`, `observed` | Integrated and recorded rates, or their respective target-minus-reference contrasts. Undefined values are `None`. |

## What can vary

- `mode="shared"` uses the [joint winner law](coupling.md) of a fresh ideal shared Gumbel field at the switch.
- `mode="independent"` uses independent draws at the switch. `mode="maximal"` assigns common mass to identical winners and pairs the residuals independently. This minimizes mismatch at +0. Later lags can behave differently.
- Every mode holds the subsequent random fields fixed. The recorded `observed` value always comes from the original shared draws. Only `shared` provides a like-for-like comparison of these two calculations.

The result is conditional on the stored prefixes, model outputs and subsequent fields. It does not integrate over new prompts, weights, seeds or future draws. Multiple switch positions with overlapping random fields describe separate one-step experiments.

## Intervals and coverage

The 95% pointwise percentile interval resamples whole seed blocks by default. Choose `cluster="prompt"` to resample prompts conditional on the seed panel. Each replicate applies the same multiplicities to both arms and every lag, including zero-contribution blocks, then recomputes both totals before dividing. A replicate must have positive denominators in all requested arms to count toward `valid_reps`. These intervals describe variation across the chosen blocks. They do not provide simultaneous coverage across lags.

`clusters` counts positive-mass blocks, using the smaller arm count for contrasts. The separate counts appear in `target_clusters` and `reference_clusters`. Endpoints are suppressed for no mass (`empty`), one contributing block (`one_cluster`), fewer than 90% valid replicates (`sparse`) or width at most $10^{-14}$ (`degenerate`). Other intervals carry `few_clusters` below ten blocks and `ok` otherwise.

Use a generated or verified study with its matching compact path bank. Each selected cell must cover every first ID across its recorded algorithms. Recorded paths can satisfy this on their own. If any path is missing, the call raises an error identifying the trial. Expand that cell or state a narrower design using explicit filters. Keep the full atlases for auditing individual decisions, since compact paths store IDs and labels.
