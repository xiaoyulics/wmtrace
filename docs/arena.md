# Compare watermarks with common random numbers

**Which changes come from this sampling decision? Which follow from earlier text?** The comparison view runs every algorithm on its own history and on the other algorithms’ histories. It keeps the same user message and one indexed random field. You can change the reference path after generation.

![Five synchronized watermark paths](arena.png)

To switch an algorithm for only one token and then restore it, use [One-step fork](pulse.md). Click a trajectory token, then **Fork**. The model, source, seed and token position carry over.

## Try it without a model

From the checkout, run `PYTHONPATH=src python3 -m wmtrace arena -o arena.html`. Open the page locally. All weights, Python imports and model calls are unnecessary for reading a saved experiment.

1. Select the 360M model, step 12 and **Unmarked** as the reference. With **Own paths**, the five winners are “of”, “star”, “space”, “us” and “astronomer”.
2. Switch to **Same prefix**. Each algorithm now sees the same model scores after “A faint, ethereal hum drifted from the depths”. All five choose “of”. The observed difference between those five winners disappears when you hold this history fixed.
3. Choose the 135M model and step 8. Keep **Same prefix**. KGW and Adaptive choose “old”, while the other three choose “veteran”. Click a word in the plot to inspect the same token ID under all five policies. The adjusted logits and filters can change. Its shared Gumbel draw stays fixed.
4. Change the reference by clicking an algorithm name or using the selector. Each dot marks a changed choice relative to that reference on its own prefix. The height of a curve is the sampling probability of its winning token under the displayed mode. The curves interpolate discrete measurements for readability.
5. **Pairwise** compares every pair. Select a cell to jump to the first difference. **Across models** compares the selected step, with the reference history taken separately in each model.

Space toggles playback. Use the left and right arrows to step or N to move to the next direct change. Browser steps start at 1. Python, CSV and JSON count from 0.

## Run a new comparison

Install `python -m pip install '.[hf]'` from the checkout. With no model flags the CLI uses the pinned 135M model, downloading its files on first inference if necessary. The [checkpoint guide](models.md) shows how to obtain both local snapshots. Start the browser with the actual example plugin loaded.

~~~sh
wmtrace arena --live --open --port 0 \
  --snapshot ./smol-135m --model smol-360m=./smol-360m \
  --plugin adaptive=examples/my_watermark.py:mark
~~~

The initial screen displays the bundled recording. **New experiment** lists the currently registered models and algorithms. Choose the prompt, seed, sampling parameters and a subset of the registry. Local runs stay in memory. Save them before refreshing the tab. The browser can only select already registered code. Its CPU service binds to IPv4 loopback. The **Time Machine** link opens the existing single-policy debugger for the pinned 135M example.

For a headless run with the same model and algorithm aliases, use

~~~sh
wmtrace compare --prompt 'Describe the first radio signal from Europa.' \
  --snapshot ./smol-135m --model smol-360m=./smol-360m \
  --plugin adaptive=examples/my_watermark.py:mark \
  --algorithms plain kgw unigram gamma adaptive \
  --steps 32 --seed 2026 --top-k 40 --top-p 0.95 --temperature 0.8 \
  -o run.arena.json --html run.html
wmtrace verify-arena run.arena.json --noise
wmtrace arena run.arena.json -o replay.html
~~~

Each `--model ID=PATH` adds a local Hugging Face checkpoint. If you supply only custom models, only those models run. Include `--snapshot` to add the pinned 135M engine. With base models use `--template raw`. For per-model formatting construct separate Python adapters.

## Python

~~~python
from pathlib import Path
import wmtrace as wm

lab = wm.Arena(models={
    "small": lambda: wm.HFEngine("./smol-135m"),
    "large": lambda: wm.HFEngine("./smol-360m"),
})
lab.register("gentle", wm.KGW(delta=0.75))
lab.register("mine", wm.load_plugin("examples/my_watermark.py:mark"))
run = lab.compare("What does a comet sound like?", steps=48, seed=2026,
                  algorithms=["plain", "kgw", "gentle", "mine"])
print(wm.inspect_arena(run, 0, model="large", prefix="plain"))
print(wm.paired_summary(run, model="small", reference="plain"))
wm.save_arena(run, "comparison.arena.json")
Path("report.html").write_text(wm.render_arena(run), encoding="utf-8")
# Optional local server with your Python registry and initial report
# wm.serve_arena(lab, report=run, open_browser=True)
~~~

The same registry accepts a Python function directly, for example `lab.register("mine", mark)`. The function receives a frozen `Step` and its own full vector of CPU float64 logits. Return a tensor of the same shape. A watermark can modify scores outside the original top-k. Computing the retained set **after** the transform preserves these newly promoted candidates. Use deterministic functions of the prefix and explicitly seeded private randomness. The runner reuses identical prefixes and evaluates additional counterfactuals. Stateful processors that mutate a call counter or opaque cache can invalidate the experiment. See [plugin examples, processor wrapper and method references](algorithms.md).

## What is shared

For each zero-based generation step t, the sampler constructs a vector of independent standard Gumbel draws indexed by vocabulary ID. The CPU generator seed is derived from the run seed and t. It is independent of algorithm, model alias, rank, preceding output, iteration order and the number of earlier draws. Paths stop independently at EOS. A changed ranking moves a token between ranks while preserving the draw attached to its ID. Algorithm-internal randomness, such as keyed mask selection, remains part of the intervention.

For each visited prefix, run the model, apply each processor to a private copy of the raw scores, divide by temperature, retain the highest k finite scores, then keep the shortest probability-ordered prefix reaching top-p. Ties go to the smaller ID. A p cutoff of 1 keeps all k available candidates. The winner maximizes the surviving scaled score plus its Gumbel. The displayed probability is the probability after filtering, before seeing that random field. A common seed alone need not synchronize two calls to an arbitrary library sampler.

The two example checkpoints use matching tokenizer files, vocabulary sizes and prompt IDs. Their noise fields agree over all 49,152 positions at each step. For other tokenizers, equal numeric coordinates can denote different text. Treat within-model algorithm comparisons as the paired experiment. Inspect cross-model outputs separately. Single-token decoding can split Unicode sequences. The JSON path's `text` is the full decoded completion.

## Reading the counts

The following results use one prompt, public key 15485863, seed 2026 and the recorded 48 steps, relative to Unmarked. **Own** counts different IDs at matching absolute positions up to the shorter path. **Fixed** re-evaluates each decision on each of the reference's prefixes. A reference can outlive another path. Fixed comparisons can continue on the available reference in this case.

| Algorithm | 135M own | 135M fixed | 360M own | 360M fixed |
| --- | ---: | ---: | ---: | ---: |
| KGW | 46 | 15 | 48 | 15 |
| Unigram | 40 | 15 | 45 | 14 |
| Gamma | 44 | 12 | 45 | 22 |
| Adaptive example | 47 | 17 | 45 | 10 |

The two counts have different conditioning. Subtracting them does not estimate a causal contribution. One insertion may shift many later positions. The mean switch probability in the Python summary averages [the shared Gumbel calculation](time-machine.md#what-5490-means-at-token-12) over reference prefixes with hypothetical fresh shared draws. This one trajectory cannot establish statistical superiority, detectability, quality or authorship.

## Verify and share

* `wmtrace verify-arena` checks the bundled recording. Pass a filename to replay a custom run. It verifies references to prefixes, stopping, retained winners, shared draws at overlapping coordinates and matching field fingerprints for equal vocabulary sizes. `--noise` regenerates every CPU field from the seed and requires PyTorch and NumPy. These checks cannot establish that a particular model produced the logits or that no higher-scoring candidates were omitted.
* [Full-vocabulary verification](../examples/check_arena.py) independently sorts, normalizes, filters and samples from the full scores. It shares the model adapters, transforms and random-field generator with the implementation. The [recorded check](arena-verification.json) covers 480 generated positions, 459 unique model prefixes and 2,295 saved decisions. Including revisits there were 2,400 full-vocabulary comparisons. All winners matched. The largest absolute probability error was 3.34 × 10⁻¹⁶ or less.
* `wmtrace.arena/1` records model metadata, prompt IDs, algorithm descriptions and hashes when available. Each path points to one frame per token. Frames contain decisions in algorithm order. Each decision's rows store token ID, raw logit, transformed logit and shared Gumbel, ordered by transformed score. A reference to a frame preserves the complete prefix identity. Repeated IDs alone never merge different histories.
* Exported HTML includes the selected model, reference, playback position and view. JSON contains all paths and retained scores. CSV gives one row per model, algorithm and position, with both kinds of winner IDs, probabilities and Gumbels. Use **Open JSON** for a local report. Review prompts, output, mask information, algorithm metadata and draws before sharing.
* The CLI and Python accept up to 2,048 steps within each model's context limit. Browser generation uses at most 4 models, 8 algorithms, 128 steps and top-k 64, with models × steps × algorithms² bounded by 4,096 to limit the response size. Time and storage scale with the number of distinct prefixes times the number of algorithms.

From the checkout, rebuild and verify the bundled experiment with

~~~sh
python examples/build_arena.py --snapshot ./smol-135m --snapshot2 ./smol-360m -o arena.json
python examples/check_arena.py arena.json --snapshot ./smol-135m --snapshot2 ./smol-360m
~~~
