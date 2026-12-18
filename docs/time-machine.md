# Watermark Time Machine

Time Machine records the evidence behind each sampled token. You can ask two different questions.

* **Would this draw change?** Hold the entire preceding text fixed. Change the green bias or sampling parameters, reuse the random numbers and inspect the winner. This works offline.
* **How far does the change travel?** Keep the text up to the intervention. Run the model again from that point, feeding each new token back into its own branch. The example includes 480 such continuations. Your own branches need a model or a saved recording.

## Start at token 12

Run `PYTHONPATH=src python3 -m wmtrace debug` from the repository root and open `debugger.html`. The example records 96 tokens from [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac), using seed 2026 and the public test key 15485863.

> Write a short, vivid story. A radio astronomer hears a message from a star that went dark a hundred years ago. Begin with the message.

Select the twelfth generated token, after “The air grew thick with the scent of old books and”. Both candidates below survived top-k and top-p in both runs. The model gave “forgotten” a higher raw logit. Bias helped “dusty”, but even then it had a lower sampling probability. Its larger random draw tipped the decision.

| Token | Green | Logit | Shared Gumbel | A probability | A score | B probability | B score |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dusty | yes | 22.242 | 1.397 | 18.40% | **31.700** | 3.92% | 29.200 |
| forgotten | no | 24.404 | 0.170 | 22.51% | 30.674 | 58.44% | **30.674** |

A uses a green bias of 2.0. B sets it to zero. The temperature is 0.8, so this removes 2.5 from the score of each surviving green token. Now try changing how long B keeps that setting.

| Policy from token 12 | Beginning of the continuation | Different IDs out of 32 |
| --- | --- | ---: |
| A, recorded | dusty soil as the radio astronomer stared up at the star | 0 |
| B, one step off | forgotten memories as the radio astronomer stared up at the star | 19 |
| B, bias stays off | forgotten memories as the radio astronomer stared into the blank space | 25 |

Counts start at token 12 and include it. Equal IDs at a later step do not imply equal histories. The model may assign different probabilities to the same word in the two contexts. A single extra token can also shift an entire phrase. Treat these as positional comparisons. Measure quality, meaning and task performance separately.

### Reading the controls

* Click a token, drag the timeline or use the arrow keys. Space plays or pauses. N finds the next place where turning bias off changes the sampled ID on the recorded prefix. The display counts from **1**. The API, commands and CSV indices count from **0**.
* The timeline holds the comparison fixed at recorded versus bias off. In the example, **25 of 96** recorded prefixes give a different draw. These are 96 separate one-step comparisons. A single bias-off generation would visit different prefixes.
* Select a position and inspect its candidates. The score includes noise. Entropy is in bits. Green mass is the sum of probabilities assigned to green tokens. A green token remains green when bias is zero. A leading dot in a token label represents a space.
* The decision map varies bias and temperature with the current top-k, top-p, prefix and noise. It shows the winner before any manual override. The bias sweep holds temperature fixed, evaluates 161 values of δ from 0 to 8, and groups neighboring grid points with the same winner. The endpoints are observations on a grid. Transitions can occur between them.
* On recordings with an atlas, each column of the propagation map starts a new branch. Lag zero is the intervention. A cell compares token IDs at that lag. Blank cells have no comparable pair. The columns share one base path and random stream, so treating them as independent trials would overstate the evidence.

## Generate and share a branch

Install from a source checkout in a Python environment supported by PyTorch and Transformers.

~~~sh
python -m pip install '.[hf]'
wmtrace debug --live
~~~

Open the printed URL on the same computer or add `--open` to launch the default browser. Use `--port 0` for an available port. The server binds to IPv4 loopback, runs model requests serially and loads the model on the first request. Start a new recording, select a token and generate B. You can follow a generated B and branch again. Recent runs restores the last eight results in the current tab, including the selected step and intervention. Export what you need before reloading or closing the tab. The server keeps the original and up to 12 recent runs in memory.

By default, inference downloads the pinned model from Hugging Face if needed. The weights are about 269 MB. Use `--snapshot /path/to/snapshot` on model commands or `TimeMachine(snapshot="/path/to/snapshot")` for offline inference. [engine.py](../src/wmtrace/engine.py) lists the six files and expected SHA-256 digests. This option takes a directory containing those files directly.

### Command line

~~~sh
wmtrace record --steps 96 --seed 2026 -o base.time.json
wmtrace fork base.time.json --at 11 --mode pulse --steps 32 -o child.time.json
wmtrace debug base.time.json --compare child.time.json -o pair.html
wmtrace verify child.time.json
wmtrace verify child.time.json --model
~~~

The commands use the story prompt by default. Pass `--prompt "your question"` to record your own. Choose a valid index if a run reaches the end-of-sequence token early. The paired HTML embeds both recordings and opens at the selected fork. Keep the parent JSON, since a child stores its parent fingerprint and the shared prefix but omits the rest of the old path.

| `--mode` | Intervention starting at `--at` |
| --- | --- |
| `off` | Set bias to 0 for the suffix. This is the default. |
| `pulse` | Set bias to 0 for one step, then restore A's policy. |
| `strong` | Set bias to 3.6 for the suffix. |
| `cold` | Set temperature to 0.35 for the suffix. |
| `force` | Pin the highest biased-logit candidate other than A's token for one step. |

For a custom policy, omit `--mode`. Supply any of `--bias`, `--temperature`, `--top-k` and `--top-p`. Omitted fields inherit A's policy at the selected step. Add `--once` to restore A's scheduled policy at the next absolute step. Use `--force ID` to pin a retained candidate for the first step, including a candidate excluded by truncation. Probabilities at that step describe the sampler before clamping.

Add `--atlas` to `record` to generate the five presets at every recorded position. This takes much longer than one recording. Each stored suffix spans up to 32 tokens, bounded by A's remaining length and B's end-of-sequence token. The offline page can display matching saved continuations immediately. For arbitrary settings it can always recompute one draw. A later step on an unseen prefix needs inference.

### Python

The bundled example and the next-token calculation use only the standard library.

~~~python
from wmtrace import inspect_step, load_example, replay

tape = load_example()
print(replay(tape)["matched"])  # 96
result = inspect_step(tape, 11)  # default alternative sets bias to zero
labels = tape["labels"]
for k in ("base", "alternative"):
    tid = result[k]["winner"]
    print(tid, repr(labels[str(tid)]), result[k]["probs"][tid])
print(round(result["switch_probability"], 4))  # 0.549
~~~

To generate both trajectories in the same local environment, run the following with the model dependencies installed.

~~~python
from pathlib import Path
from wmtrace import Policy, TimeMachine, render_debugger, save_tape

machine = TimeMachine()
parent = machine.record(steps=96, seed=2026, policy=Policy())
child = machine.fork(parent, 11, steps=32, once=True)
assert child["steps"][:11] == parent["steps"][:11]
save_tape(parent, "base.time.json")
save_tape(child, "child.time.json")
html = render_debugger(parent, comparison=child)
Path("pair.html").write_text(html, encoding="utf-8")
print(machine.verify(child))
~~~

`fork(parent, i)` keeps steps before `i` and resamples starting at `i`. Its `steps` argument counts **new** tokens. By default it requests the remaining length of A. With `once=True`, later steps use A's policy at the matching absolute position, extending the last policy if needed. Future forced token IDs in A are never reapplied. When forcing a token through Python, pass `policy=Policy(**parent["steps"][i]["policy"])` to preserve A's parameters. Omitting `policy` sets bias to zero.

## What the sampler holds fixed

Each step uses the [Transformers lefthash convention](https://github.com/huggingface/transformers/blob/main/src/transformers/generation/logits_process.py) with the previous token and a CPU permutation. The first generated token uses the last token of the rendered chat prompt. The default green fraction is 0.25. When histories change, each branch recomputes the mask and model logits on its own prefix.

1. Add bias δ to each green logit and divide by temperature T.
2. Keep the highest k scores, preferring smaller token IDs on ties. The default k is 40.
3. Normalize on these k tokens. Keep the shortest ranked prefix reaching the top-p threshold, 0.95 by default, then renormalize. A threshold of 1 retains all k.
4. For each surviving candidate add its Gumbel draw to the scaled logit. Choose the largest resulting score, with the lower ID winning an exact tie.

The sampler draws a vector of CPU float64 Gumbels for each absolute step. Its generator seed depends on the run seed and the step. The same vocabulary ID receives the same draw in A and B at that step, regardless of rank or earlier divergence. This implements one [Gumbel-max coupling](https://proceedings.mlr.press/v97/oberst19a.html). Other couplings can give different pairs with the same marginal sampling distributions. Reusing a seed in a different generation API does not ensure this behavior.

### What 54.90% means at token 12

Keep the prefix fixed and imagine drawing a fresh set of independent continuous Gumbels shared by the two policies. Write p and q for their normalized probabilities after filtering. For each ID i with positive mass under both, the probability that both select i is

~~~text
1 / sum_j max(p[j] / p[i], q[j] / q[i])
~~~

The sum runs over the union of the supports, treating missing probabilities as zero. Sum this expression over shared IDs and subtract from one to obtain the switch probability. This is [Proposition 1 of Lorberbom et al.](https://papers.nips.cc/paper/2021/file/e143c01e314f7b950daca31188cb5d0f-Paper.pdf) written in probabilities. The example gives 54.90%. With the actual stored draws, a switch at that position is already known. The calculation concerns fresh draws before any forced override.

### Why the offline calculation works

The recording keeps up to 64 candidates per color by default. Each row contains a token ID, raw logit, green flag and Gumbel draw. Within either color, the additive shift is constant and the temperature is positive. In exact arithmetic the ranking within that color is preserved. A token below rank 64 in its own color cannot enter the global top 64. The retained rows therefore suffice for the specified operation order whenever k is at most the retained capacity. Full-vocabulary log normalization, entropy and green mass are stored separately.

Changing the prefix, green partition, processor order or applying an arbitrary token-dependent bias can invalidate this argument. The recording omits the rest of the vocabulary. Near ties and top-p boundaries, floating-point differences across libraries can change a decision.

## Check a result

| Check | What it establishes |
| --- | --- |
| `wmtrace verify file.time.json` | Recomputes every unforced winner from retained candidates and checks that forced IDs occur among them. |
| `wmtrace verify file.time.json --model` | Also checks prompt encoding, re-evaluates retained model rows and full-vocabulary summaries at every recorded prefix, and checks the whole decoded string. |
| `python examples/verify_atlas.py` | Checks the bundled parent against the model, then regenerates every saved suffix without using the atlas shortcuts. Add `--tape file.time.json` for your own atlas. |
| `python examples/check_races.py` | Checks a separate lighthouse prompt against full-vocabulary PyTorch sampling with the Transformers watermark processor. Shares the raw logits and random field with wmtrace. |

The bundled example was recorded with PyTorch 2.13.0, Transformers 5.14.1, two CPU threads, float32 model inference, eager attention and one prompt prefill followed by single-token calls. The atlas check matched 96 parent frames and 12,880 suffix rows across 480 branches. The separate 32-step lighthouse run matched winners and ordered supports in 241 comparisons, with maximum absolute probability error below 3 × 10⁻¹⁶. These are fixture checks on one environment. The [verification results](verification.json) contain the model hashes, counts and full-vocabulary reference run. The research code and inputs are in [examples](../examples).

Model verification and the first frame of a new fork require exact equality of the retained rows. Even small numerical differences across CPUs, versions or kernels can cause rejection. If that happens, record a fresh parent on the target system and regenerate its child there. Keep the original available for model-free replay. The engine uses mutable attention state and sets the process-wide PyTorch CPU thread count.

## What to share

* **Recording JSON** uses `wmtrace.time/1`. It includes prompt text, token IDs, policies, retained logits, mask membership and random draws. The path fingerprint excludes the optional atlas, labels and environment metadata. It links paths and cannot establish provenance. Single-token labels may split Unicode sequences. Use `text` for the decoded completion.
* **Comparison JSON** contains compact A/B rows for the selected interval. Each row stores ID, green membership, probability before forcing, green mass and entropy in bits. Check `preview` before treating B as a generated suffix. To run model verification, save each full recording.
* **CSV** supports per-step analysis and, for an atlas, aligned branch differences. The step table compares the recorded decisions with bias off at each original prefix.
* **Paired HTML** carries a parent and its direct child for offline inspection. The atlas alone contains suffix summaries and lacks the candidate logits for later steps on B. Use a paired report to inspect those steps.

Review all exports for sensitive prompts, outputs and watermark information. Use public research keys and text cleared for redistribution. Anyone with the HTML can read the embedded data. A paired run does not establish authorship, a detection rate or a population effect.
