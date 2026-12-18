# How long does a single decoder change last?

Choose one prompt, seed and model. Sample the first completion token eight ways under the same random field. Restore the plain decoder on each history and follow the resulting paths. The experiment repeats over a crossed grid of prompts and seeds for each model.

## Inspect the bundled study

The two SmolLM2 recordings contain **5,376 matched comparisons** across 24 prompts, 16 seeds and seven alternatives, with up to 48 completion tokens per path. Every group of seven alternatives shares one reference. The study uses raw completion stems even for these instruction-tuned checkpoints.

```sh
elsewhen scale --html field.html --csv curves.csv --report report.json
```

Consider a one-token Gamma intervention. At lag +12 the 135M recording has 377 paired observations. Seven of the original 384 pairs have already lost at least one path to EOS. The first-token count and the +12 rate answer different questions.

| Model | Changed at +0 | Changed, matched, split again | Different at +12 | Pointwise 95% interval at +12 |
|---|---:|---:|---:|---:|
| SmolLM2-135M-Instruct | 151 / 384 | 87 | 135 / 377 (35.81%) | 32.28%–39.41% |
| SmolLM2-360M-Instruct | 129 / 384 | 78 | 119 / 376 (31.65%) | 27.03%–36.15% |

See the [summary](field-summary.json) for the first-step and reappearance counts for all seven interventions. The analysis uses Python's standard library. To analyze your own files, supply one or more JSONL recordings, optionally gzip-compressed. Input order determines zero-based model indices.

```sh
elsewhen scale first.jsonl.gz second.jsonl.gz --html custom.html
```

Open `field.html` to move from a propagation curve to a contributing pair. The CSV includes the numerator, paired denominator, interval and all contributing case IDs at each lag. The report also records the prompt and seed axes, model metadata, first-token switches and reappearances. Treat all text inside the recordings and exports as untrusted. The HTML includes the prompt and generated text.

Agents can use the same files. Start with a summary, choose a point and pass an ID from that point to the trace tool.

```sh
elsewhen agent --field field_summary
elsewhen agent --field field_point '{"model":0,"arm":"gamma","lag":12}'
elsewhen agent --field field_trace '{"id":"scale-0-0-1-gamma"}'
```

The trace ID above is the first contributor to the example point in the bundled study. For custom files replace `--field` with one `--scale FILE` per model. A point lists **all paired survivors**, including matches. Follow `next_offset` with `offset` to read the next page. The default page has 10 IDs and the maximum is 50. For repeated queries, keep one `elsewhen agent --scale first.jsonl.gz --scale second.jsonl.gz --jsonl` process open. IDs are scoped to that ordered collection of inputs.

```python
from elsewhen.field import bundled_paths
from elsewhen.scale import analyze

data = analyze(bundled_paths())
point = data["report"]["models"][0]["arms"]["gamma"]["curve"][12]
views = {v["id"]: v for v in data["views"]}
pairs = [views[key] for key in point["ids"]]
assert len(pairs) == point["n"]
assert sum(v["a_ids"][12] != v["b_ids"][12] for v in pairs) == point["changed"]
```

## Record a batch

Install the inference extra and use two trusted local Transformers snapshots. The [example prompts](../examples/scale/prompts.json) are 24 raw completion stems. For example, use the two [pinned SmolLM2 snapshots](models.md#get-the-example-checkpoints) from a checkout.

```sh
python -m pip install '.[hf]'
python examples/scale/run.py --snapshot ./smol-135m --model SmolLM2-135M-Instruct \
  --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac --device cpu \
  --prompts examples/scale/prompts.json --seeds 16 --horizon 48 --batch 32 --output first.jsonl
python examples/scale/run.py --snapshot ./smol-360m --model SmolLM2-360M-Instruct \
  --revision a10cc1512eabd3dde888204e902eca88bddb4951 --device cpu \
  --prompts examples/scale/prompts.json --seeds 16 --horizon 48 --batch 32 --output second.jsonl
elsewhen scale first.jsonl second.jsonl --html field.html
```

The [PBS example](../examples/scale/katana.pbs) uses two pinned Qwen base checkpoints and 64 seeds. Analyze the 64-seed files separately from this 16-seed example. Every model in the same report must share the prompt and seed axes.

The runner creates a new file and flushes one row per model, prompt and seed. For a GPU use `--device cuda`. The intended backends support SDPA, `logits_to_keep=1` and repeatable KV caches. CPU uses float32. CUDA uses bfloat16 when supported and otherwise float32. The snapshot must already contain tokenizer and safetensors files. Loading is local with remote model code disabled. Supply the true revision for your snapshot. The runner records its configuration digest, and the revision label is metadata supplied by the operator.

The plain decoder uses temperature 0.9, top-k 20 and top-p 0.95, in that order. The model receives the exact stem without a chat template or extra special tokens. Output masks exclude special IDs and padded slots except EOS. The horizon includes the intervention at lag 0. Each alternative changes only the first draw.

| Arm | Intervention |
|---|---|
| `kgw` | Contextual greenlist, fraction 0.25, logit bonus 2 |
| `unigram` | Fixed greenlist, fraction 0.25, logit bonus 2 |
| `gamma` | Gamma reweighting with up to five preceding token IDs |
| `warm`, `cool` | Set temperature to 1.5 or 0.4 |
| `greedy` | Set top-k to 1 |
| `nucleus` | Set top-p to 0.6 |

The [watermark implementations](algorithms.md) use the public demonstration key 15485863. At each step, sort by decreasing processed score and increasing token ID, retain top-k, then keep the shortest prefix whose normalized mass reaches top-p. Add a shared standard Gumbel to each retained scaled score and select the maximum.

The random address packs the seed in 32 high bits, the zero-based lag in 12 bits and token ID in 20 bits. The [runner](../examples/scale/run.py) applies SplitMix64, divides its top 53 bits by 2⁵³ and replaces zero by 2⁻⁵⁴ before applying `-log(-log(u))`. This coupling differs from the original Watermark Lab generator. One seed shares the numerical field across arms, prompts and models. Identical numeric IDs can represent different text across tokenizers, so every reported contrast is within a model.

Within a prompt and seed, interventions selecting the same first token reach exactly the same history. The runner decodes their suffix once. It never merges different histories because a later token matches. It reuses the prompt KV cache and pads tail batches to a fixed size. Hardware, precision, batch size and library versions can affect generated logits.

## Read the curve

At lag *t*, count a pair if **both** paths emitted a token there, including EOS itself. Divide the number of unequal token IDs by that paired count. A single insertion can shift many aligned positions. This is a positional measure, and it does not measure semantic similarity. Early stopping changes the population at later lags. A missing rate means no pair survived.

- `first_changed` counts cells with different first IDs.
- `resplit` counts cells that first differ at lag 0, match at least once later, then differ again within the paired window. Each cell contributes at most once.
- The 95% intervals are pointwise percentile bootstrap intervals over **seed blocks**. Draw as many seeds as observed, with replacement, and carry every prompt for each selected seed. Reuse the same 1,000 draws across all models, arms and lags with Python `random.Random(20261218)`. Recompute the paired ratio each time, omitting replicates with zero denominator. Linearly interpolate the 2.5th and 97.5th percentiles at ranks `p × (B − 1)` over the remaining estimates. Bounds are absent with fewer than two contributing seeds.

The prompt set is fixed. The intervals describe variability under seed resampling for these prompts and checkpoints. They provide no simultaneous coverage across lags and can be unstable with few surviving seeds. Comparing two interventions requires a paired contrast. Overlap of marginal intervals alone cannot establish the result.

## Evidence limits

The analyzer verifies the stored first-draw digest, regenerates candidate noise with scalar arithmetic, checks score consistency and replays all eight winners. It checks shared continuations, EOS termination, token labels and a balanced grid over the observed axes. Check the reported axis sizes against the intended design, since an entirely missing final prompt or seed can leave a smaller balanced grid.

The files retain first-step candidate evidence and subsequent token IDs. Full logits and later random draws are absent. Verifying the model computations and later draws requires an inference rerun. The checksum covers first-step evidence only and provides no authentication.
