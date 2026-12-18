# Can these scores support a one-in-100,000 false-positive claim?

With **zero false positives in 10,000 independent negatives**, the one-sided 95% upper confidence limit for a single fixed key and population is about **0.000300**. To put the limit at or below **0.000010**, even a perfect run needs **299,572 negatives**. With four planned key/group combinations the minimum rises to **438,201 per combination** for simultaneous 95% coverage.

## Bring scores from any detector

Use one row per independently sampled document and key. For a hosted detector, only its scalar score and an opaque key identifier are needed. The example uses invented scores to demonstrate the arithmetic.

~~~python
from wmtrace.risk import audit_scores

rows = (
    {"id": str(i), "key_id": "release-a", "label": 0, "score": 0.2}
    for i in range(10_000)
)
report = audit_scores(rows, threshold=0.8, target=1e-5, confidence=0.95)
cell = report["cells"][0]
print(cell["fp"], cell["negatives"], round(cell["fpr_upper"], 8))
# 0 10000 0.00029953
print(report["zero_fp_required"], report["supports_target"])
# 299572 False
~~~

The decision rule is `score >= threshold`, including ties. For a detector that flags `p <= 0.001`, pass `score=-p` and `threshold=-0.001`. For a binary verdict, use scores 0 and 1 with threshold 1. Freeze the full procedure, including any searches over windows, keys or configurations, before evaluating held-out documents. If production flags a document when *any* key matches, audit that final combined decision once per document under a single detector identifier. Per-key audits alone do not estimate the combined false-positive rate.

| Field | Meaning |
| --- | --- |
| `id` | Stable nonblank string for a document. Repeated `(key_id, id)` pairs are rejected, even across groups. |
| `key_id` | Nonblank string naming the fixed key or the frozen detector. Use an alias and keep secret keys out of records. |
| `label` | Integer 0 for a known negative or 1 for a known positive. Define ground truth independently of the detector. |
| `score` | Finite number. Larger scores favor detection. |
| `group` | Optional nonblank string such as `code` or `news`. Omission assigns the literal group `all`. There is no extra pooled row. |

## Read the report

The returned dictionary is JSON serializable. `cells` is sorted by key and group. Each entry gives `fp` out of `negatives`, `tp` out of `positives`, the corresponding rates `fpr` and `tpr`, and the simultaneous one-sided limit `fpr_upper`. Missing denominators produce `None`. TPR is descriptive. A detector that never fires can meet an FPR target while missing every positive.

A cell's `supports_target` is true when its upper limit is at most `target`. False can mean too little evidence, too many observed errors, or no negatives. It does not establish that the true rate exceeds the target. The report-level flag requires support in every observed cell. The caller must check that all planned cells are present. Unobserved combinations cannot be inferred from the input.

## What coverage requires

- Choose a threshold, detector version, groups, keys, sample counts and stopping rule before inspecting audit scores. Fit thresholds and choose variants on separate data. Repeatedly checking for the first passing result invalidates fixed-sample coverage.
- Within each cell, the negative decisions must be independent Bernoulli draws with a common false-positive probability. Sample from the intended population. Overlapping windows, duplicated text, repeated completions for one prompt and documents sharing an author can violate independence. Unique ID checks only catch literal duplicates.
- Reusing the same documents for different fixed keys is allowed. The simultaneous correction permits dependence across cells. Coverage applies to the declared populations and detector versions. A change of domain or key calls for a new audit.
- Keep private texts, credentials and real key values out of exported data. Reports include the key and group aliases, counts and summary statistics. The implementation retains document identifiers in memory during validation.

## Calculation

For \(m\) observed, prespecified key/group cells, `per_cell_alpha` is \(a=(1-\mathrm{confidence})/m\). Every observed cell counts toward \(m\), including positive-only cells. For \(k\) false positives out of \(n>0\) negatives, the one-sided Clopper–Pearson upper limit \(U\) solves

\[
\sum_{j=0}^{k}{n \choose j}U^j(1-U)^{n-j}=a
\]

when \(k<n\). For \(k=n\), \(U=1\). With zero false positives, \(U=1-a^{1/n}\) and `zero_fp_required` is \(\lceil\log(a)/\log(1-\mathrm{target})\rceil\) negatives per cell. This is a best-case planning number. Observing errors can increase the required sample size.

The method inverts the [exact binomial tail](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm) with the entire per-cell error budget in the upper limit. The [Bonferroni inequality](https://www.itl.nist.gov/div898/handbook/prc/section4/prc473.htm) bounds the probability that any upper limit misses its true rate by \(ma\). Exact refers to the binomial model. The implementation evaluates these limits numerically in floating point. For evidence on differences between random-key averages and individual keys, see [Dao et al., *Are AI Watermarks Valid?*](https://arxiv.org/abs/2611.41706).
