# A nominal 1% threshold across ten frozen KGW keys

At 512 tokens, the same 10,000 unwatermarked outputs triggered 27 flags
under `kgw-03` and 4,836 under `kgw-07`. We recomputed the numerator and
denominator in **all 30 key × length cells** from public scores. Every pair
matched the author's table.

This is a score-level reanalysis of Nisaharan Genhatharan's
[When nominal false-positive rates fail](https://github.com/nisaharan/when-nominal-false-positive-rates-fail/tree/41cffb3bcd7f647b744670bd1c8afa84c9f2dc9a).
We did not regenerate the outputs or validate the original detector.

## Run the check

From the repository root, use Python 3.9 or later. The first command reads
two files from GitHub into memory (about 9 MiB combined). The second command
shows how to rerun offline with the same files saved in a directory.

```sh
PYTHONPATH=src python3 examples/recheck.py
PYTHONPATH=src python3 examples/recheck.py --data-dir /path/to/files --json
```

Both modes verify SHA-256 before parsing and exit with an error on any
count mismatch. The JSON contains all cells, including the simultaneous
upper bounds. The input files are not bundled.

| Pinned input | SHA-256 |
| --- | --- |
| [null-scores.csv.gz](https://raw.githubusercontent.com/nisaharan/when-nominal-false-positive-rates-fail/41cffb3bcd7f647b744670bd1c8afa84c9f2dc9a/results/phase2-nominal-fpr/null-scores.csv.gz) | `72c56a95950753a1135a24bb7c5eb17b1754dad94fdcdf31d8c0fed65c74e7b0` |
| [nominal-fpr-cells.csv](https://raw.githubusercontent.com/nisaharan/when-nominal-false-positive-rates-fail/41cffb3bcd7f647b744670bd1c8afa84c9f2dc9a/results/phase2-nominal-fpr/nominal-fpr-cells.csv) | `3e7495ca8b5b2c09015d5d8d6a50da11c0167545ec51fe9bc0d829274e2f769f` |

## What the counts measure

The [upstream analysis](https://github.com/nisaharan/when-nominal-false-positive-rates-fail/blob/41cffb3bcd7f647b744670bd1c8afa84c9f2dc9a/validation/analyse_phase2_nominal_fpr.py)
flags each KGW z-score strictly greater than the 99th percentile of a
standard normal distribution (approximately 2.326348). The example uses
the next representable float above that cutoff with the library's inclusive
comparison. No score tied the cutoff.

We selected `kgw_author_selfhash_v1` scores on SmolLM2-135M-Instruct
outputs from Dolly prompts. The threshold is fixed by the nominal test,
so we used both upstream splits, matching the published nominal-rate
analysis. Each cell contains one observation per prompt. Keys and prefix
lengths reuse the same prompts. The 300,000 scores represent 10,000
outputs, and pooling them as independent samples would understate dependence.

| Prefix tokens | Minimum FPR | Median FPR | Maximum FPR | Keys above 1% |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 0.32% | 3.490% | 19.08% | 6/10 |
| 256 | 0.26% | 4.975% | 33.02% | 7/10 |
| 512 | 0.27% | 6.940% | 48.36% | 7/10 |

**20 of 30 empirical rates exceeded 1%.** Ten were at or below 1%, but
only five had simultaneous 95% upper bounds at or below 1%. For example,
at 512 tokens `kgw-01` produced 80 flags (0.80%), with an upper bound of
1.098%. That result alone cannot establish that the underlying rate is
either above or below the target.

The example adds one-sided Clopper–Pearson bounds using a Bonferroni
allocation of 0.05/30. The upstream table reports two-sided intervals
for individual cells. We compare counts only. Our coverage interpretation
requires independent, identically distributed negative examples within
each cell and a prespecified family. Dependence across cells is allowed.
The CSV alone cannot establish the sampling assumptions.

All labels are negative, so the true-positive rate is undefined. These
figures describe the supplied keys, tokenizer, detector and corpus. They
cannot establish error rates for a different deployment or for the other
examples in this repository.

## What if any match triggers a flag?

The following **additional analysis** applies four hypothetical decision
rules to the same frozen scores. The published table supplied the individual
counts only. Run this example to reconstruct the decisions by prompt.

```sh
PYTHONPATH=src python3 examples/recheck.py --any-hit
```

Each rule keeps the original nominal cutoff with no adjustment for the
search. For each prompt, we take the maximum score over the specified
keys and lengths, then apply the cutoff once. This preserves the actual
overlap in the flagged sets without assuming independent detector outputs.

| Search on each unwatermarked output | Flagged out of 10,000 | FPR |
| --- | ---: | ---: |
| Ten keys at 128 tokens | 3,920 | 39.20% |
| Ten keys at 256 tokens | 5,528 | 55.28% |
| Ten keys at 512 tokens | 7,035 | 70.35% |
| Ten keys at any of the three lengths | 7,753 | 77.53% |

The last rule adds 718 flags beyond checking all ten keys at 512 tokens.
These numbers reflect both the individual keys' high error rates and the
expanded search. They describe an exploratory policy choice. A new detector
using a maximum score should calibrate that maximum on separate data.
With `--any-hit --json`, the upper bounds use a separate four-rule family
and require the same sampling assumptions as above.

## Calibrating the rule that actually runs

This additional exploratory reanalysis keeps all ten keys, three lengths
and the same any-hit decision. Fit thresholds on the original 5,000
calibration IDs and count decisions on the other 5,000 confirmation IDs.
The pooled example above uses all 10,000 outputs, so its denominator differs.
We had already inspected aggregate results. This is a retrospective comparison.

~~~sh
python examples/joint.py
python examples/joint.py --data-dir /path/to/files --json
~~~

| Threshold rule | False positives / 5,000 | Observed FPR | Simultaneous upper limit |
| --- | ---: | ---: | ---: |
| Original nominal threshold for all 30 | 3,890 | 77.80% | 79.042% |
| Calibrate each cell separately at 1%, then accept any hit | 756 | 15.12% | 16.232% |
| Calibrate the per-document maximum at 1% | 54 | 1.08% | 1.436% |

For n = 5,000 the rank cutoff uses the 50th largest calibration score.
The separate rule takes this order statistic 30 times. The joint rule first
takes the maximum across 30 tests within each document, then takes one order
statistic. Both use a strict greater-than comparison. The upper limits are
one-sided binomial limits at per-rule error budget 0.05/3. A simultaneous 95%
interpretation requires iid confirmation negatives within each rule and this
fixed three-rule comparison. The interval does not cover subsequent interactive
subset selection. Even the last row does not establish conditional FPR ≤ 1%.
A single high-bias key can dominate the maximum. The cost in detection power
is unknown on this negative-only panel.

### Recomputing arbitrary subsets offline

Run `python examples/build_panel.py` to generate the derived browser data.
The 30 decisions for one prompt form a 30-bit mask. The 10,000 prompts
produce 1,465 distinct masks. Summing multiplicities of masks that intersect
a selected subset gives the exact pooled any-hit count.

For recalibration, let c_j be column j's 50th largest calibration score.
The 50th largest row maximum over any selected subset is at least every
selected c_j, by monotonicity of order statistics. We retain all calibration
entries at or above their own c_j, including ties and row indices. Missing
entries cannot change the joint cutoff. For confirmation we retain only
entries at or above the smaller of the nominal cutoff and c_j. Thus each
displayed subset uses the exact overlap for these three rules. Changing
the target or family of scoring rules may require rebuilding from all scores.

The downloadable rule's `policy` block is the original inclusive nominal
rule. The `confirmation` block also gives the full-precision joint cutoff
for strict comparison. To use the joint rule with the CLI, map each selected
test to `math.nextafter(cutoff, math.inf)` and evaluate on a fresh panel.
No new population claim follows from tuning on the displayed examples.

## Attribution and reuse

The upstream result tables are © 2026 Nisaharan Genhatharan, licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). They derive
from [databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
by Databricks, Inc. (2023), [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
See the [upstream notice](https://github.com/nisaharan/when-nominal-false-positive-rates-fail/blob/41cffb3bcd7f647b744670bd1c8afa84c9f2dc9a/NOTICE.md)
and [documentation license](https://github.com/nisaharan/when-nominal-false-positive-rates-fail/blob/41cffb3bcd7f647b744670bd1c8afa84c9f2dc9a/LICENSE-DOCS).
We selected the KGW subset, recomputed counts, summarized rates across keys,
evaluated four combined rules and added simultaneous bounds. This page and those derived tables are
shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The example's source code follows the repository's code license.
