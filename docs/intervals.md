# Reading propagation curves

A point at **+8** compares the token IDs chosen eight draws after the intervention. The panel is paired. A and B see the same prompt and random draw at each absolute position and candidate ID. They can see different text histories. A later match can be followed by another split.

## What a point estimates

Each available model × prompt × generation seed × fork position contributes one observation for the selected target. An observation compares two paths on the **same** model. When pooling models, the alignment unit is one decoding step. Tokenizers can divide the same text into different numbers of steps.

| Metric | One trial’s contribution at lag *j* | Interpretation of the mean |
| --- | --- | --- |
| `different` | 1 if A and B choose different token IDs at *j*, otherwise 0 | Fraction of pairs that differ at this exact step |
| `tv` | Half the sum of absolute probability differences over the union of A’s and B’s sampling supports | Mean total variation after temperature, top-k and top-p |
| `remaining` | 1 if any paired IDs differ from *j* through the last observed pair in that trial, otherwise 0 | Fraction with an observed difference at or beyond this lag |

The window includes the switched draw at +0. By default the eligible set can change with lag. A trial contributes only while both paths have a draw, including an EOS draw. A requested fork after the source path has stopped appears in `skipped`. wmtrace never fills missing positions with matches or mismatches. The count `n` at each point is the number of eligible pairs, weighted equally across the filtered panel.

For example, suppose a trial differs at +0, matches at +1 and +2, differs again at +3 and matches at +4. At +2 this trial contributes 0 to `different` and 1 to `remaining`. Its contribution to `remaining` falls to 0 at +4. The pooled `remaining` curve can rise when shorter trials leave the denominator. A difference at the final pair leaves the end of propagation unresolved. Both truncation and early stopping limit the interpretation of this curve.

## Try the bakery example

In the bundled study choose **SmolLM2-135M**, **Token mismatch rate** and **By seed**. Leave all six prompts and all 16 seeds selected. Inspect **KGW at +8**. The source path is unmarked, KGW runs once at #4, and the paths return to unmarked sampling at #5.

- 92 of 96 forks still have a pair at +8. Of those, 17 differ, giving **18.48%** with a seed-block interval of **11.69% to 26.60%**. Switching to **By prompt** gives 6.25% to 33.33% for the same point estimate with only six prompt blocks.
- **Only changed forks** keeps 18 of those 92 trials. The same 17 mismatches now yield **94.44%**. The two percentages answer different questions.
- For the one matching trial among those 18, choose the bakery prompt and seed **8149478**. At #4 “rises” changes to “dips”. The sampled IDs agree from #8 through #15. At +8, both paths choose “freshly” and their truncated sampling distributions agree. At +12, “pastries” and “roasting” split the paths again. That trial contributes 0 to **Token mismatch rate** at +8 and 1 to **Mismatch here or later**.

This example was selected after examining the study to illustrate the drill-down. The intervals describe the specified panel and resampling scheme.

## Which cases are comparable?

The default includes every eligible intervention, even when the substitute selected the same first ID. A matching first draw preserves the entire history. Deterministic processors restored to the same schedule then choose identical continuations. The distributions at +0 can still differ.

Set `conditional=True` to restrict the sample to first-draw changes. This separates how often a target changes the first draw from what happens in the selected cases. Different targets can select different cases.

For a direct algorithm comparison, set `reference` to another target ID. wmtrace matches trials on model, prompt, generation seed and fork position, requires both pairs at the selected lag, and subtracts the reference contribution **within each matched cell**. With conditioning enabled both targets must have changed their first draw. For `remaining`, each trial uses its own observed suffix, so a difference in opportunity before EOS may contribute to the contrast. A value of +0.05 for `different` represents five percentage points more mismatches for the target among matched cells.

In the same study, pool both models, leave **Only changed forks** off, set **vs KGW** and inspect Gamma at +8. The separate curves have 186 eligible observations for Gamma and 185 for KGW. On the 185 matched observations, Gamma has 46 mismatches and KGW has 32. The difference is **+7.57 percentage points** with a pointwise seed-block interval of **+2.16 to +13.11**. Turning on **Only changed forks** leaves just 21 matched observations. Both targets then have 20 mismatches. The resampled difference has no spread, so the interval is omitted. Selection changes the question and precludes treating this result as evidence of equivalence.

## Hold the cohort fixed across lags

When a curve rises, check whether short completions left the denominator. Set `complete=True` in `wm.curves` or pass `--complete` with `--csv` to keep only pairs observed through the final draw. The same trial indices then contribute at every lag of that curve, starting at +0. An EOS draw at the final position qualifies. An earlier EOS on either path excludes the entire pair. A contrast requires **both** interventions to meet this rule. Separate curves can still use different cohorts.

The bundled study switches at token #4 and observes 24 draws. These are matched Gamma minus KGW differences in token mismatch rate across both models, all six prompts and 16 seeds, including unchanged forks. Counts give Gamma and KGW mismatches among the same *n* cases. Intervals use 1,000 seed-block draws and are pointwise.

| Lag | Available *n* | Counts | Difference in percentage points (95% CI) | Complete *n* | Counts | Difference in percentage points (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| +0 | 192 | 48 vs 37 | +5.73 (+0.52 to +10.94) | 177 | 44 vs 33 | +6.21 (+0.57 to +11.73) |
| +12 | 184 | 46 vs 33 | +7.07 (+2.27 to +12.15) | 177 | 43 vs 32 | +6.21 (+1.11 to +11.67) |
| +23 | 177 | 44 vs 33 | +6.21 (+0.57 to +11.73) | 177 | 44 vs 33 | +6.21 (+0.57 to +11.73) |

The apparent increase from +0 to +12 disappears among the 177 complete cases. Their two mismatch counts both decrease by one. The difference alone hides this movement. At the last draw both rules always select the same cases. Inspect the `indices` and `reference_indices` columns to replay the pairs.

Use this as a sensitivity check. The switch can influence whether a completion reaches the end of the window. Restricting to complete pairs therefore selects on an outcome of the intervention and may introduce selection bias. It cannot recover unobserved draws or identify the effect on all original cases. The intervals above cover individual estimates. Testing a change between lags would require a separate paired contrast across lags.

~~~sh
wmtrace verify-study --reference kgw --csv available.csv
wmtrace verify-study --reference kgw --complete --csv complete.csv
~~~

## Confidence intervals

The shaded ranges are **pointwise 95% percentile bootstrap intervals**. Choose one axis for resampling and treat all other axes as fixed.

- **Seed** is the default. Each block contains every use of a generation seed across prompts, positions, targets and models. Interpretation over fresh randomness assumes independent seed draws from the sampling design.
- **Prompt** groups every use of one prompt. Interpretation over new prompts assumes independent prompt sampling. For a hand-picked list the range is descriptive sensitivity to the prompt mix.

The number of contributing blocks is `clusters`. Adding more positions with the same seeds increases the number of paired observations without creating new seed blocks. Neither option jointly resamples both crossed axes. Model checkpoints, algorithms and the watermark key remain fixed. A range at one lag has no simultaneous coverage guarantee across lags, filters or targets. Selecting a visually striking peak and then quoting its interval can overstate evidence.

For a filtered plan with *K* levels of the chosen axis, each replicate samples *K* blocks uniformly with replacement. All points share the same block draws. A selected block contributes its sum and its eligible pair count each time it is selected. For a point with block totals *S* and counts *N*, and replicate multiplicities *w*, the replicate estimate is

$$
\widehat\theta^* = \frac{\sum_{k=1}^K w_k S_k}{\sum_{k=1}^K w_k N_k}.
$$

Blocks with no eligible pairs remain in the resampling frame. A replicate with a zero denominator has no estimate at that point. The remaining estimates are sorted. Each endpoint uses linear interpolation at zero-based rank `(valid_reps - 1) * p`, for `p = 0.025` and `p = 0.975`.

| Status | Meaning |
| --- | --- |
| `empty` | No eligible observation. The estimate and both endpoints are missing. |
| `one_cluster` | Only one block contributes. |
| `sparse` | Fewer than 90% of resamples have a nonempty denominator. |
| `degenerate` | The empirical endpoints agree within 1e-14. The bootstrap cannot resolve uncertainty here. |
| `few_clusters` | An interval is shown, with only 2–9 contributing blocks. It can be unstable. |
| `ok` | At least 10 blocks contribute and both endpoints are available. |

Only the last two statuses have endpoints. The display rules for sparsity, width and small block counts are diagnostics. They do not guarantee nominal coverage. Rare events, strong selection and few independent blocks can make empirical intervals misleading. Report the filters, exposure counts, horizon and resampling axis alongside any quoted estimates.

## From one point to its evidence

~~~python
from pathlib import Path
import wmtrace as wm

study = wm.load_study()
points = wm.curves(study, model="smol-135m", metric="different", cluster="seed")
point = next(p for p in points if p["target"] == "kgw" and p["lag"] == 8)
print({k: point[k] for k in ("estimate", "low", "high", "n", "clusters", "status")})

# Trial indices refer to this exact study file, including its original ordering.
if point["indices"]:
    matches = (study["trials"][i] for i in point["indices"])
    trial = next(t for t in matches if t["seed"] == 8149478 and "bakery" in t["prompt"])
    frame = trial["steps"][point["lag"]]
    print(frame["index"], frame["a"]["id"], frame["b"]["id"])
    Path("example.html").write_text(wm.render_pulse(trial), encoding="utf-8")
~~~

For a contrast, zip `indices` and `reference_indices` to retrieve the two matched trials for each observation. The lag in both trials is relative to the same zero-based `at`. The interface starts absolute token numbering at 1.

Python and the browser use 1,000 bootstrap replicates and a separate bootstrap seed of 2026 by default. The resampling stream uses unsigned xorshift32 with left 13, unsigned right 17 and left 5, masking to 32 bits after each XOR. Each updated state *x* selects the block at index `floor(x * K / 2**32)` in filtered plan order. Changing the bootstrap seed or replicate count affects Monte Carlo precision and leaves every language-model draw untouched.
