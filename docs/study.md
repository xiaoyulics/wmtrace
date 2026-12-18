# How far does a one-step intervention travel?

Pick a lag on a propagation curve, find the exact forks behind its estimate, then inspect one decision at a time. Every point uses paired [One-step Fork](pulse.md) recordings. A follows the source algorithm throughout. B switches to a target for one draw, then resumes the source on its own history. Both paths reuse the same draw for a given generation step and token ID.

## Start with recorded runs

From the checkout, build an interactive report and a table without downloading any weights.

~~~sh
PYTHONPATH=src python3 -m wmtrace verify-study --html study.html --csv curves.csv
~~~

Open **study.html** in a recent browser with gzip decompression support. The [opening view](study.png) shows Gamma at +12. The estimate uses 185 pairs across 16 seeds. The table places **Trial 106** first because its paths split after 11 matching draws. This ordering helps find examples and has no effect on the estimates.

1. **Replay a trial.** Click a curve point and choose a row in **Contributing trials**. Use **← / →** to step through the pair, **Space** to play and **Shift + ← / →** to move along the curve. Open **Time Machine** for candidate scores and shared draws.
2. **Compare algorithms in pairs.** Set **Absolute rates** to **vs KGW** and select Gamma at +12. Switch between Gamma and KGW in **Trial replay** to see the two experiments for the same model, prompt, seed and position. In the bakery example, Trial 106 changes “rises” to “rose” and Trial 104 changes it to “dips”. The [paired estimator](intervals.md#which-cases-are-comparable) subtracts each matched KGW outcome before averaging.
3. **Look for variation.** Below the plot, choose **By model** or **By prompt**. The small multiples use a common scale on each page. Click a point in a small plot to filter the main curve and see its contributing trials. The separate **By seed** or **By prompt** control beside **95% CI** changes the bootstrap unit.
4. **Check the denominator.** Switch on **Full windows** for the same pairs at every offset. This conditions on surviving the window after the switch. Compare with the default estimates. Differences between the two can reflect which prompts stop early.
5. **Trace a row.** Open **Trace map**. Each plot shares the row order. A colored cell marks unequal token IDs. With a paired reference, color and charcoal identify which switch alone differs from its source. White indicates a missing pair. Hover to follow a row, click to replay. The map always compares IDs, even when the curve displays distribution gaps.
6. **Separate the switch from its consequences.** Open **Sensitivity**. Select the number under **Split again** to inspect the longest observed match before a new divergence for that target. [Expected flip](sensitivity.md) integrates over a fresh shared random field at the original prefix. The table retains panel filters and includes all eligible switches, independent of outcome or reference filters.
7. **Expand one fork.** On the live server, use **Batch study** inside One-step Fork to prefill the design with its model, prompt, seed, position and sampling settings. Add more seeds or alternatives before running. The server uses its registered processors and fixed sampling configuration throughout each path. A Time Machine schedule with prior edits or forced tokens cannot be reproduced by this constant-policy design.
8. **Share the evidence.** Under **Export**, the SVG figure and CSV use the current filters. Interactive HTML preserves your selected view and includes the whole study. Choose **Selected fork JSON** for a single pair or **Plan JSON** for the design alone.

To see what conditioning changes, return to **Absolute rates**, select SmolLM2-135M and inspect KGW at +8 across all prompts and seeds. Turn on **Only changed forks** and find Trial 104 with seed 8149478. Both paths choose “freshly” at +8. Step forward to +12 to see them diverge again. [The worked example](intervals.md#try-the-bakery-example) explains why the two views have different denominators.

The [example plan](../examples/study.json) crosses two SmolLM2 checkpoints, six prompts and sixteen generation seeds. In each of the 192 planned cells, the source is unmarked. At the fourth generated token, try KGW, Unigram, Gamma and the [Adaptive plugin](../examples/my_watermark.py) separately. These four experiments share the same source path. The 24-position window includes the intervention at lag +0 and 23 subsequent draws. These are selected prompts and fixed checkpoints. A ranking on this panel need not hold on other tasks.

## Run your own grid

Install the optional dependencies with `python -m pip install '.[hf]'` from the checkout. The [model guide](models.md) covers the two pinned snapshots. Start in the browser with both checkpoints and the local example plugin.

~~~sh
wmtrace arena --live --study --open --port 0 \
  --snapshot ./smol-135m --model smol-360m=./smol-360m \
  --plugin adaptive=examples/my_watermark.py:mark
~~~

Choose **New study** to enter your own design or **Open** to load a plan. Pause and resume the batch in the same tab. For a batch you can restart after closing the browser, use the CLI with `--resume`. Copy the example plan, edit it and keep it with the results. To reproduce the original grid, run

~~~sh
wmtrace study examples/study.json \
  --snapshot ./smol-135m --model smol-360m=./smol-360m \
  --plugin adaptive=examples/my_watermark.py:mark \
  --resume ./study-cache -o results.study.json.gz \
  --html report.html --csv results.csv
wmtrace verify-study results.study.json.gz --noise
~~~

The progress counter on stderr advances once per model, prompt and seed combination. Run the same command again to reuse completed cells in the checkpoint directory. The manifest records the plan, model metadata and processor descriptions. Keep the same code and environment. Use a separate directory for a different design. Checkpoint resume uses the public demo key. In Python, omit the checkpoint argument for experiments with a private key.

For a small first run, save the following as **small.json**. This plan tries removing KGW for one token or switching it to Gamma. Each position defines a separate fork from the original KGW path.

~~~json
{
  "models": ["smol-135m"],
  "prompts": ["Describe a cold sunrise.", "Explain why bread rises."],
  "seeds": [3, 7, 19, 41],
  "source": "kgw",
  "targets": ["plain", "gamma"],
  "positions": [0, 7],
  "horizon": 12,
  "sampling": {"temperature": 0.9, "top_k": 20, "top_p": 0.95}
}
~~~

~~~sh
wmtrace study small.json --snapshot ./smol-135m -o small.study.json.gz --html small.html
~~~

- The browser labels the first generated token #1. JSON plan positions, CLI position filters, trial indices and lags start at 0. Position 7 and lag +3 identify browser token #11.
- Every model ID must match a registered checkpoint. Repeat `--model ID=PATH` to add models. Include `--snapshot` to select the pinned 135M model alongside custom models. Use `--template raw` for local base models that require raw text.
- The source and each target are distinct registered algorithm IDs. For your own [processor](algorithms.md), add `--plugin mine=path/to/processor.py:mark` and use `mine` in the plan. Only load trusted code. Keep processors deterministic given their inputs.
- A path ending before a requested fork yields an EOS exclusion for that position and cell. After a fork, A and B stop independently. Only paired positions contribute to estimates. Check how the denominator changes with lag, especially for short tasks.
- A study stores the prompts, generated text, per-token scores, algorithm metadata and shared noise evidence. Checkpoints and HTML files can contain the same sensitive data. Review them before sharing.

### Use Python to vary the algorithm

Keep the same prompts, seed panel and positions, then compare two strengths of KGW against an unmarked source. Both processors receive the same prefix for the intervention draw. The experiment restores unmarked sampling immediately afterward.

~~~python
import json
from pathlib import Path
import wmtrace as wm
from wmtrace.engine import Engine

lab = wm.Arena({"smol-135m": lambda: Engine("./smol-135m")})
lab.register("gentle", wm.KGW(delta=0.75))
plan = json.loads(Path("small.json").read_text(encoding="utf-8"))
plan.update(source="plain", targets=["kgw", "gentle"])
result = wm.run_study(lab, plan, checkpoint="strength-cache")
wm.save_study(result, "strength.study.json.gz")
points = wm.curves(result, reference="gentle")
print([(p["lag"], p["estimate"], p["n"]) for p in points])
~~~

## Read the curves

| CSV option | Quantity at lag +j |
| --- | --- |
| `--metric different` | Fraction of observed pairs with unequal token IDs at +j. This is the default. |
| `--metric tv` | Mean total variation distance between the two filtered sampling distributions at +j. |
| `--metric remaining` | Fraction with at least one observed mismatch from +j through the end of the available paired window, among pairs observed at +j. |
| `--conditional` | Restrict to interventions that changed the first token ID. |
| `--reference kgw` | Subtract the KGW intervention outcome within matched model, prompt, seed and position combinations. KGW must be one of the plan's targets. |

For the example plan, the first point of **different** measures how often each watermark changes the initial choice. Subsequent points combine that chance with propagation. **Conditional** isolates the trajectories that actually diverged. Different algorithms can select different subsets. In a conditional contrast both interventions must have changed the initial ID. With **remaining**, an observed match can still have a mismatch ahead. Each qualifying trial contributes through its own observed endpoint. A final mismatch leaves the eventual duration unknown.

Use `--cluster seed` to resample entire seed blocks across the fixed prompt panel. Use `--cluster prompt` to resample whole prompts while holding the seed panel fixed. The models stay fixed. The intervals are 95% pointwise bootstrap intervals, with 1,000 resamples and bootstrap seed 2026 by default. A bootstrap seed controls inference only. The same generation seed can appear across many trials. Read `clusters` alongside `n`, `valid_reps` and `status`. Missing bounds indicate that the interval is unavailable. The small example is meant to exercise the pipeline. See [interval construction and limitations](intervals.md) before interpreting uncertainty or comparing many lags.

## From a CSV point to a replay

The following commands reuse **results.study.json.gz**. Filtering affects the exported CSV. HTML retains all trials and supports interactive filtering.

~~~sh
wmtrace verify-study results.study.json.gz --csv contrasts.csv \
  --metric different --reference kgw --filter-model smol-135m \
  --prompt-index 0 --at 3 --cluster seed --reps 2000 --bootstrap-seed 73
wmtrace verify-study results.study.json.gz --csv gaps.csv \
  --metric tv --seed 3986463 --cluster prompt
~~~

Each CSV row corresponds to a target and a lag. `indices` is a JSON array of zero-based indices in the original study's `trials`. In a contrast, `reference_indices` lists the matched comparison in the same order. Keep the CSV with the exact study file. To generate a standalone replay of the bundled Gamma trial in the opening view, run

~~~sh
wmtrace verify-study --trial 106 --pulse selected.pulse.json
wmtrace verify-pulse selected.pulse.json --html selected.html
~~~

To extract both sides of a contrast by name and lag, use the Python API.

~~~python
from pathlib import Path
from wmtrace import load_study, render_pulse
from wmtrace.curves import curves

study = load_study("results.study.json.gz")
rows = curves(study, model="smol-135m", prompt=study["plan"]["prompts"][0],
              at=3, reference="kgw", reps=2000, random_seed=73)
point = next(r for r in rows if r["target"] == "gamma" and r["lag"] == 4)
print(point["estimate"], point["low"], point["high"], point["n"])
if point["n"]:
    for field, name in [("indices", "gamma"), ("reference_indices", "kgw")]:
        trial = study["trials"][point[field][0]]
        frame = trial["steps"][point["lag"]]
        print(name, trial["seed"], frame["a"]["id"], frame["b"]["id"])
        Path(name + ".html").write_text(render_pulse(trial), encoding="utf-8")
~~~

## Check the evidence

`verify-study` checks the planned grid, retained decisions, linked reference histories and shared draws. Add `--noise` to regenerate the full CPU random fields with PyTorch and check their hashes and retained values. The [bundled verification](study-verification.json) covers 768 trials, 35,501 logged decisions and 384 distinct random fields.

Recomputing model logits also requires the original checkpoints, templates, processor code and environment. The [example cross-check](../examples/check_study.py) regenerates selected trajectories through a scheduled Arena processor, compares each to a standalone fork and checks the saved candidates against a full-vocabulary sampler. The [recorded cross-check](study-crosscheck.json) covers 724 decisions from 16 trials spanning both models and all four targets.

~~~sh
python examples/check_study.py --snapshot ./smol-135m --snapshot2 ./smol-360m
~~~

The default sample covers changed and unchanged first draws where available for each model and target. Use `--all` to check every recorded trial.

Token comparisons are positional within each model. A one-token shift can change many aligned IDs while preserving the subject of a passage. Different tokenizers can also divide the same text differently. Compare models separately before interpreting pooled estimates. Neither a mismatch rate nor a TV curve measures semantic quality or authorship.
