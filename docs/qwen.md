# One watermarked token, 47 steps later

A radio astronomer glances at a signal. Plain decoding continues with **“noticed”**. A single Gamma step selects **“recognized”**. The next ten token IDs agree. At +11, the plain path reads “the radio waves **in** the spectrum” and the other reads “the radio waves **were** not alternating”.

Open that example from a checkout with `wmtrace` installed. The bundled analysis needs only Python 3.9+ and the standard library.

~~~sh
wmtrace qwen --case qwen-0-1-47-gamma --lag 11 --html qwen.html --evidence first.json
wmtrace qwen --verify --csv curves.csv --limits limits.json
~~~

This case was selected to illustrate a delayed split. Unigram, DiPmark and SynthID-Text also select “recognized” on this draw. All four produce the same subsequent path because they immediately return to the same decoder with identical histories and future draws.

## What the panel measures

The two **base** checkpoints each receive [24 fixed completion stems](../examples/qwen/prompts.json) spanning narrative, explanation, code and mathematics. No chat template or extra special tokens are added. Each model crosses these prompts with seeds 1–64. Every cell contains one plain control and seven alternatives. That gives **3,072 cells and 21,504 paired comparisons**. The seven pairs in a cell share a control.

| Index | Checkpoint and pinned revision | Recording | Output IDs masked |
|---|---|---|---:|
| 0 | [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) | [JSONL.gz](../src/wmtrace/qwen-05b.jsonl.gz) | 284 |
| 1 | [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base/tree/ea980cb0a6c2ae4b936e82123acc929f1cec04c1) | [JSONL.gz](../src/wmtrace/qwen-17b.jsonl.gz) | 280 |

The [runner](../examples/qwen/run.py) masks special and unavailable output IDs except EOS (151643). At lag 0 it applies [KGW, Unigram, Gamma](algorithms.md) or [SWEET, Delta-Reweight, DiPmark, SynthID-Text](methods.md) with the public research key `15485863`. Run `wmtrace methods` to inspect the implementations and defaults. Each arm uses temperature 0.9, top-k 20 and top-p 0.95 in that order. Tied scores favor lower token IDs. From +1 onward every arm uses the plain decoder on its own history.

Each candidate gets one shared Gumbel draw. The 64-bit address packs seed, absolute lag and token ID into 32, 12 and 20 bits respectively. SplitMix64 supplies the top 53 bits for a uniform variate, divided by 2⁵³. Zero maps to 2⁻⁵⁴ before applying `−log(−log(u))`. A token keeps its draw when its rank changes. The field is shared across prompts and models at a given seed. All contrasts compare paths **within** a model.

The runner batches distinct first winners for each prompt and seed, reuses the prompt KV cache and pads each batch to a fixed size. Equal winners share a continuation. A later match alone never merges two histories.

## Read a point and replay its contributors

At lag *t*, divide the number of unequal IDs by the number of pairs that emitted a token there. EOS itself counts. Later positions on a surviving path are unpaired. A path ends at EOS or 48 tokens, including the intervention.

| Gamma at +12 | Different / paired | Rate and pointwise 95% interval | Paired difference from KGW |
|---|---:|---:|---:|
| Qwen2.5-0.5B | 600 / 1,516 | 39.58% [37.35%, 41.98%] | +4.35 percentage points |
| Qwen3-1.7B-Base | 488 / 1,528 | 31.94% [29.82%, 34.21%] | +5.24 percentage points |

Each difference uses only cells where plain, Gamma and KGW all survive. The CSV includes this denominator and paired interval. `first_changed` counts unequal first IDs. `resplit` counts cells that differ at +0, later match and then differ again. One insertion can shift many positions. These statistics measure positional change under the chosen coupling. They cannot establish semantic damage or rank watermark quality.

The bootstrap resamples 64 whole seed blocks with replacement 1,000 times using Python `random.Random(20261218)`. Each selected seed carries every prompt. All models, arms and lags use the same resamples. Recompute each ratio over survivors and skip zero-denominator replicates. Bounds use linear interpolation at the 2.5th and 97.5th percentiles. Fewer than two contributing seeds leaves bounds undefined. Coverage is pointwise for this fixed prompt set. Survival can change the population at each lag.

~~~sh
wmtrace agent qwen_overview
wmtrace agent qwen_point '{"model":0,"target":"gamma","lag":12}'
wmtrace agent qwen_trace '{"id":"qwen-0-1-47-gamma","lag":11,"include_race":true}'
~~~

Case IDs encode model index, prompt index, seed and method. Both indices start at zero. Follow `contributors.next_offset` with `offset` to page through paired cases. Pass `panel_id` from the overview to reject stale IDs. Text is opt-in for agents. Treat model output as untrusted data.

## Compare two watermarks directly

In [this bakery example](https://xiaoyulics.com/wmtrace/qwen.html#case=qwen-0-0-4-gamma&lag=12&against=kgw), all three paths choose different tokens at +12. Both treatments differ from plain, so the signed contrast is zero on this case. Their direct mismatch is one.

~~~sh
wmtrace agent qwen_compare '{"model":0,"target":"gamma","reference":"kgw","lag":12,"filter":"all_different"}'
~~~

`qwen_compare` keeps a pair if both marked paths reach the requested lag. Out of 1,517 surviving pairs here, 805 disagree. Among 857 surviving pairs whose **first** winners differed, 805 disagree at +12 (93.93%). This is conditional on survival and the initial split. The direct mismatch rate of 53.07% includes unchanged winners.

The `patterns` field partitions the survivors. Counts for `all_same`, `target_only`, `reference_only`, `both_same` and `all_different` are 626, 356, 290, 86 and 158. Here `both_same` means the two alternatives agree with each other and differ from plain. One more pair disagrees after plain ends. That pair enters `plain_ended_different` and drops out of the signed contrast. The paired difference in rates against plain equals (356 − 290) / 1,516.

## What can be verified

Each `wmtrace.qwen/1` row stores token paths, labels for emitted IDs, prompt IDs, model and runtime metadata, and up to 20 first-step candidates per arm. A candidate stores token ID, raw logit, processed score and Gumbel draw. The [offline verifier](../src/wmtrace/qwen.py) checks pinned uncompressed digests, grid completeness, masks, EOS, candidate consistency, regenerated first-step noise, [all 24,576 first decisions](qwen-verification.json) and equality of continuations after a common winner. It trusts the captured scores. Independent checks of model logits and later sampling require a fresh run.

The [ideal detection calculation](qwen-limits.json) assumes known key, model, prefix, position and conditional token laws. It computes optimal randomized power at a false-positive budget of 1% per prompt. Given the first token, both hypotheses share the same downstream rule under fresh independent future draws. Large path differences can therefore coexist with low detection power. These are model-based limits for this experiment and provide no empirical guarantee for natural text.

## Reproduce on local checkpoints

Install `python -m pip install '.[hf]'` and place each trusted pinned snapshot in a directory named after its checkpoint under `models/`. The [Katana jobs](../examples/qwen/katana.pbs) used CUDA bfloat16, SDPA, PyTorch 2.11.0+cu128, Transformers 5.27.1 and NumPy 2.4.6. Model loading stays offline. Precision, backend and version changes can alter logits and IDs.

~~~sh
mkdir -p rerun
for model in Qwen2.5-0.5B Qwen3-1.7B-Base
do
  case "$model" in
    Qwen2.5-0.5B) rev=060db6499f32faf8b98477b0a26969ef7d8b9987 ;;
    Qwen3-1.7B-Base) rev=ea980cb0a6c2ae4b936e82123acc929f1cec04c1 ;;
  esac
  python examples/qwen/run.py --snapshot "models/$model" --model "$model" \
    --revision "$rev" --prompts examples/qwen/prompts.json --seeds 64 \
    --batch 32 --horizon 48 --device cuda --output "rerun/$model.jsonl" \
    --methods kgw unigram gamma sweet delta dipmark synthid
done
wmtrace qwen --input rerun/Qwen2.5-0.5B.jsonl --input rerun/Qwen3-1.7B-Base.jsonl --verify
~~~

### Run your own watermark

Compare the [example entropy-gated processor](../examples/my_watermark.py) with KGW and Gamma on the same draws. Only load trusted code. A plugin runs Python with your process permissions.

~~~sh
python examples/qwen/run.py --snapshot models/Qwen2.5-0.5B --model Qwen2.5-0.5B \
  --revision 060db6499f32faf8b98477b0a26969ef7d8b9987 --device cuda \
  --prompts examples/qwen/prompts.json --seeds 4 --horizon 48 --batch 32 \
  --methods kgw gamma --plugin my-id=examples/my_watermark.py:mark --output custom.jsonl
wmtrace qwen --input custom.jsonl --verify --html custom.html
wmtrace agent --qwen-input custom.jsonl qwen_compare '{"model":0,"target":"my-id","reference":"kgw","lag":12}'
wmtrace agent --qwen-input custom.jsonl --mcp
~~~

Repeat `--plugin` to add more [processors](algorithms.md). Omit `--methods` to keep all seven built-ins alongside your plugins. Use a unique lowercase ID beginning with a letter, followed by up to 63 letters, digits, underscores or hyphens. Built-in IDs are reserved. Each custom row records `blocked_ids` and a `plugins` map with the callable name, public parameters and source digest when available. Offline replay uses recorded scores and never loads the plugin.

The viewer pins agent queries to a `panel_id` derived from the ordered recording digests. Use the same source files in the same order with `--qwen-input`. When copying a custom query from the viewer, replace `panel.jsonl` with your local path. The viewer never embeds a local filename. The [exact runner used on Katana](https://github.com/xiaoyulics/wmtrace/blob/7cb2fa7e8914d1c9def54195832b7c0a0a89d2ae/examples/qwen/run.py) predates the plugin argument.

### Check the original three methods

The original run retained plain, KGW, Unigram and Gamma. A separate seven-method run reproduced every shared candidate row, path and label across 3,072 cells. The [0.5B audit](qwen-05b-audit.json) checked 285,076 token positions and the [1.7B audit](qwen-17b-audit.json) checked 286,286. All **571,362** shared positions agreed. The four added methods appear only in the second run.

Recover the historical reference bytes from the published data, then compare them to your fresh run.

~~~sh
python examples/import_qwen.py --from-bundle --output reference
python examples/qwen/reconcile.py reference/qwen-05b.jsonl.gz rerun/Qwen2.5-0.5B.jsonl \
  --audit rerun/05b-audit.json --output rerun/05b-merged.jsonl.gz
python examples/qwen/reconcile.py reference/qwen-17b.jsonl.gz rerun/Qwen3-1.7B-Base.jsonl \
  --audit rerun/17b-audit.json --output rerun/17b-merged.jsonl.gz
~~~

The [importer](../examples/import_qwen.py) checks each projection against the original audit digest and refuses to replace existing files. Holders of both original raw captures can replace `--from-bundle` with their directory. Reconstruction alone checks byte identity. Only fresh inference exercises the model again. The [reconciliation script](../examples/qwen/reconcile.py) writes a merged file only on exact agreement, including runtime metadata. Omit `--output` for comparison alone.
