# Find a counterexample, then replay its proof

A curve can summarize many different histories. The witness finder asks a narrower question. Does **any observed path** contradict a specific deterministic claim? It searches every eligible recording for each fixed predicate, ranks violations and returns a bounded list of references. It uses recorded IDs and replayed sampling distributions. No inference, external service or arbitrary code evaluation is needed.

```python
from pathlib import Path
import wmtrace as wm
from wmtrace.witness import witnesses

study = wm.load_study()
result = witnesses(study, claim="identical_distribution_absorbs", target="gamma")
print(result["status"], result["violations"], result["eligible"])
for row in result["examples"][:1]:
    i = row["trial"]
    trial = study["trials"][i]
    summary = wm.pulse_summary(trial)
    assert summary["tv"][row["witness_lag"]] == 0
    frame = trial["steps"][row["lag"]]
    assert frame["a"]["id"] != frame["b"]["id"]
    for field in ("witness_lag", "lag"):
        page = wm.render_pulse(trial, lag=row[field])
        Path(f"trial-{i}-{field}.html").write_text(page, encoding="utf-8")
```

Trial IDs and lags start at zero. The browser token number is `trial["at"] + lag + 1`. In the bundled study, Gamma trial **106** first differs at +0. At +2 its two truncated sampling distributions agree exactly. At +12 it splits again. The candidate probabilities can agree at one step while the model histories remain different.

## Three claims and their denominators

| Claim | Eligibility and counting unit | Violations / eligible in the bundled recording |
| --- | --- | --- |
| `match_absorbs` | One trial with a mismatch followed by a matching ID and at least one further paired draw. A later mismatch refutes the claim that the match prevents all future differences. | 69 / 70 |
| `identical_distribution_absorbs` | As above, requiring the matching step to have exactly equal replay probability maps after temperature, top-k and top-p. Any later mismatch refutes absorption. | 21 / 22 |
| `stronger_tv_wins` | One unordered pair of distinct targets on the same model, prompt, seed and fork position. Both forks must have paired draws throughout the window and strictly different total variation at +0. The larger-TV arm loses if it has fewer unequal IDs in the full window including +0. | 72 / 714 |

For the first two claims, each trial contributes at most once. The search keeps the longest delay from a qualifying match at `witness_lag` to the next split at `lag`, with earlier premises winning ties. The total `matching_run` can exceed this delay when equal IDs precede equality of distributions. The scan ends at the last paired draw, including a paired EOS. A match at the final position alone is untestable. The 70 eligible trials are a subset of the 152 that changed at +0. These denominators answer different questions.

For the third claim, target denotes the larger-TV arm and reference denotes the smaller-TV arm. Both measure ID changes against their own unchanged source. The source path is shared across their cell. `witness_lag` is +0. The returned `lag` is the first point at which the lower-TV arm leads by more than the number of draws left. Each remaining draw can close at most one unit of that gap. The ranking uses the final difference in counts. Trials 32 and 35 are one example. KGW has initial TV 0.5123 and zero changes. Adaptive has TV 0.4200 and 24 changes. Their ordering is already forced at +12.

Use exact filters `model`, `prompt`, `seed`, `at` or `target`. For the comparison claim, `target` filters the larger-TV arm. The default example limit is five. Values from 1 through 20 change the returned examples only. Ties between examples use stable trial indices. Output omits prompt and continuation text. Exported HTML contains both.

## Scope of the evidence

Equality and strict comparisons use the numerical distributions replayed from the recording with no tolerance or display rounding. The full untruncated model distributions can differ. Each violation disproves the corresponding universal pathwise claim within this replay setup. It does not settle an expectation over fresh random draws. Absence of observed violations leaves the claim open. The output distinguishes `no_eligible_cases` from `no_violation_observed`. The example claims are exploratory and were chosen with knowledge of this recording. Counts are descriptive, since prompts, seeds, source paths and target comparisons overlap.
