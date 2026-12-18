# Can one prompt change the direction of a result?

Select a point on the [propagation curves](intervals.md). Delete one seed or one prompt at a time, including every contributing model, fork position and matched alternative in that block. Each deletion answers how much the recorded estimate would change without that part of the experiment. No inference or additional generation is required.

~~~python
import wmtrace as wm
from wmtrace.influence import influence

study = wm.load_study()
point = influence(study, target="kgw", reference="unigram", lag=12, cluster="prompt")
print(point["estimate"], point["min_estimate"], point["max_estimate"])
print(point["blocks"][0])
~~~

For **KGW minus Unigram at +12**, the bundled panel gives **+1.63 percentage points** across 184 matched cases. Removing prompt index 0, shown as P1 in the browser, leaves 152 cases and **−2.63 percentage points**. This shift of **−4.26 points** changes the sign. Across all six one-prompt deletions the differences range from −2.63 to +3.29 points. Changing the deletion unit to seed gives a range of 0.00 to +2.89 points across sixteen deletions.

The first block links to trials 0 and 1. Both belong to the deleted block. The following check follows the comparison to the shared prefix and selected draw.

~~~python
block = point["blocks"][0]
for key in ("example_trial", "example_reference_trial"):
    i = block[key]
    t = study["trials"][i]
    f = t["steps"][point["lag"]]
    print(i, t["target"], t["model"], t["seed"], f["a"]["id"], f["b"]["id"])
~~~

## Reading the result

- Use a verified study with zero-based `lag` and one target ID. Optional `reference`, `metric`, `complete`, `conditional`, `model`, `prompt`, `seed` and `at` have the same meaning as in `wm.curves`. The default deletion unit is `cluster="seed"`. The prompt filter takes exact prompt text. Results identify prompts by zero-based `prompt_index`.
- For a point with total contribution *S* and count *n*, deleting a contributing block with sum *s* and count *m* gives `estimate_without = (S - s) / (n - m)`. A contrast subtracts the two contributions within each matched cell before deletion. The remaining cells retain equal weight, including when blocks have different sizes.
- `shift` is the estimate after deletion minus the full estimate. Multiply by 100 for percentage points on mismatch rates. The result orders blocks by absolute shift, breaking ties by ascending seed or prompt index. Each block records `n_removed`, `n_without` and the first participating trial in recording order. A contrast includes the corresponding reference trial.
- `sign_reversal` requires a strictly positive full estimate and a strictly negative deletion estimate or the reverse. A zero at either end does not qualify. A single contributing block yields `status="one_cluster"` with undefined deletion estimates and shifts. No contributing blocks yields `status="empty"` and an empty list. Both cases have null extrema and no assessable reversal.

The deletion range measures sensitivity to the available blocks. It carries no confidence level. This example was chosen after examining the panel. A reversal motivates checking prompt coverage and repeating the comparison on a preselected panel. A stable sign alone establishes neither statistical significance nor generalization to other models.
