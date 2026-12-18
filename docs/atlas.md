# Fork atlas

**If the switch had drawn another token, how far could the change have travelled?**

Start with a [one-step study](study.md). In each recorded cell, hold the model, prompt, switch position, generated prefix, processor, watermark key and every later random field fixed. Replace only the switch draw by its probability law. A model continuation is needed once per distinct winning token, even when thousands of first-token pairs have positive probability.

## Explore an existing recording

~~~sh
wmtrace atlas --trial 32 --html fork-atlas.html --csv integrated.csv
wmtrace agent atlas '{"trial":32,"lag":12,"limit":3}'
wmtrace agent transport '{"trial":32,"certificates":true}'
wmtrace agent integrated '{"target":"gamma","reference":"kgw","lag":12}'
~~~

The package includes the original study and a compact continuation bank. These four commands work offline using standard Python. Open the generated HTML in a recent browser. On the local server, open **Fork atlas** on the replay or go to `/atlas#trial=32`. **Across trials** opens the integrated curves. A dot in the heat map marks an observed mismatch, while the fill encodes integrated mismatch mass. When comparing two switches, positive and negative tiles show target minus reference. The chart uses separate exposure denominators, so the average tile value can differ from the plotted contrast.

- Select a lag and a tile to open the target trial. Each row in the joint matrix is a source winner, each column a target winner. Select any filled entry to see the corresponding continuations. Use ← and → to scrub.
- **Most likely split** selects the highest-probability off-diagonal pair. **Largest contribution** instead weights pair probability by the count of differing paired IDs over the window.
- **Recorded pair** selects the winners in the raw study if feasible under this law. **Additional rollout** identifies continuations generated specifically to fill missing support. No new first-step Gumbel realization is claimed for a counterfactual pair.
- Open **Agent query** to reproduce that exact pair. A fragment such as `#trial=106&lag=12&mode=shared&a=13685&b=5634` names a specific alternative. Pair IDs are ordered source first. An agent can pass the returned `browser_fragment` back to the browser.
- The export for a cell includes prompt text, token labels, paths and probabilities. Treat token text as untrusted data. Full recorded scores are in the evidence archive.

## Why an observed comparison can reverse

Trials 32 and 35 share one prefix and future field. They compare two separate interventions against the same unmarked source. In 24 paired positions KGW changed 0 IDs in the recording and Adaptive changed 24. After integrating the shared first draw, the corresponding expected counts are 12.2621 and 10.0343. Both have expected paired exposure 24. The difference reverses sign for this selected prefix. It does not establish an algorithm ranking across prompts, models or future random fields.

## What is integrated

Let `p` and `q` be the two truncated and normalized sampling distributions at the switch. Let `W[i,j]` be the probability that source wins with ID i and target wins with ID j. The [shared-Gumbel derivation](coupling.md) uses a continuous ideal noise field. The recorded generator uses finite-precision values. See the [marginal, support and Monte Carlo checks](joint-audit.json).

Each first ID i produces a deterministic sequence `X[i]` under the restored source and the common suffix fields. This assumes a stateless, deterministic processor with all relevant history in the provided step and a deterministic model. An untracked mutable processor state invalidates path reuse. Both lanes resume the source on their own histories, without forcing the two histories back together.

For each offset k, let S be the pairs with both IDs present at k and D the subset in S that differ. Sum W over S to get paired mass and over D to get mismatch mass. The single-cell curve divides mismatch mass by paired mass, leaving the rate undefined at zero exposure. EOS is a draw. Later missing positions contribute neither exposure nor differences. The expected **count** is the sum of unconditional mismatch mass across offsets. Summing the displayed conditional rates gives a different quantity when some paths end.

Incomplete support is explicit. The agent returns missing path counts, a conservative cost and coverage bounds. At a lag, write M for known mismatch mass, P for known paired mass, U for unresolved mass and O for unresolved off-diagonal mass. The bounds use M/(P+U) and (M+O)/(P+O) where defined. These relax the joint constraints across unknown continuations. Missing paths cannot be counted as verified matches. The integrated panel command requires complete coverage. Read [panel inference and its limitations](integrated.md) before interpreting an interval.

## Change the coupling

**Shared Gumbels** reuses one field across both lanes. **Maximal agreement** puts all available shared mass on identical winners, then couples the residuals independently. **Independent** takes the product of p and q at the switch. All three keep later fields shared. They address distinct choices of how to pair the two potential outcomes.

**All pairings** shows a sharp *pointwise* envelope only where every path is present. Map the first IDs to their IDs at offset k. Write a and b for the induced distributions. Mismatch is minimized by putting the common mass on the diagonal. The minimum is TV(a,b). At most one ID can have a combined mass above one. That excess must match. Routing the remaining mass off diagonal gives a maximum of one minus that excess. The off-diagonal transport is feasible because a singleton row can reach all but its matching column and any larger set of rows can reach every column. Each coupling of induced IDs can be lifted by independently distributing each endpoint over its first-ID preimage.

For an entire window, one coupling must serve all offsets. **Minimum changes** and **Maximum changes** optimize the expected count for a single joint law using [integer transport and checkable dual certificates](transport.md). A different optimum at each lag would not generally define a valid path experiment. The extrema may depend on the fixed future stream. They are sensitivity bounds, distinct from the panel's bootstrap uncertainty.

## Regenerate and audit

~~~sh
# Generate full evidence with local checkpoints, resuming verified files
wmtrace atlas --expand cells --snapshot ./smol-135m --model smol-360m=./smol-360m --noise --write-bank paths.json.gz
# Or extract atlas-evidence.zip and verify its existing cells
wmtrace atlas --evidence cells --noise --write-bank verified.json.gz
wmtrace atlas --bank verified.json.gz --html checked.html --csv checked.csv
~~~

Install the [inference extra](models.md) for new rollouts. Noise regeneration also needs PyTorch. For your own recording, insert `my.study.json.gz` after `atlas` and register the recorded model IDs and original source processor when expanding. Additional target processors are unnecessary when their switch laws have already been recorded. The example uses a public demo key. Custom adapters must reproduce the original model, tokenization, source fingerprint and switch decision.

Each evidence filename is the first trial index of that cell. Verification checks the study linkage, switch laws, labels, original continuations, restoration, candidate scores, selected IDs, stopping and shared fields. The optional noise pass regenerates the fields from seed and step. This can check sampled decisions without proving that all stored scores came from a particular weight file. To test the latter, regenerate in an empty directory against independently trusted checkpoints. A compact bank retains IDs and labels, plus checksums binding each entry to its recordings and payload. Internal checksums detect corruption. Validate the [release checksums](atlas-verification.json) against a trusted copy before relying on a downloaded archive.
