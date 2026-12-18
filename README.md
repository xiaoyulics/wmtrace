<p align="center">
  <img src="docs/wmtrace.svg" width="100%" alt="wmtrace — Trace what an LLM watermark changes, one token at a time.">
</p>

<p align="center">
  <a href="https://xiaoyulics.com/wmtrace/qwen.html#case=qwen-0-1-47-gamma&amp;lag=11"><b>Explore Qwen</b></a> ·
  <a href="https://xiaoyulics.com/wmtrace/provenance.html">Provenance</a> ·
  <a href="https://xiaoyulics.com/wmtrace/evidence.html#case=qwen-1-4-1-synthid&amp;mode=methods">Evidence</a> ·
  <a href="https://xiaoyulics.com/wmtrace/">Propagation</a> ·
  <a href="https://xiaoyulics.com/wmtrace/arena.html">Arena</a> ·
  <a href="https://xiaoyulics.com/wmtrace/time-machine.html">Time Machine</a> ·
  <a href="https://xiaoyulics.com/wmtrace/atlas.html">Fork atlas</a> ·
  <a href="docs/algorithms.md">Plugin API</a> ·
  <a href="docs/agents.md">Agent guide</a>
</p>

## How far can one watermarked token change a generation?

Turn on a watermark for a single draw. Turn it off. Give the two continuations the same random numbers at every later step. When does the text stop changing?

In a SmolLM2 recording, Gamma turns *As the sun rises* into *As the sun rose*. **The next eleven tokens agree.** Then one path chooses *pastries* and the other chooses *roasting*. You can [replay Trial 106](https://xiaoyulics.com/wmtrace/) down to the candidate scores and the shared draw.

[![Interactive comparison of one-step watermark interventions](docs/pulse.png)](https://xiaoyulics.com/wmtrace/forks.html)

**wmtrace** is an open-source Python toolkit for LLM watermarking research. Compare watermark processors under matched sampling, trace how a decision propagates and audit how detectors choose their thresholds. A researcher and an agent can inspect the same evidence.

| Research question | Start here |
| --- | --- |
| Can a watermark survive an edited agent log? | [TRACE and TrajMark](https://xiaoyulics.com/wmtrace/provenance.html#lab=trace&model=0&case=rewrite&task=0&step=3) · [Use your own logs](docs/provenance.md#use-your-own-logs) |
| Can I verify a watermark verdict without the private key? | [Run the ZK-Bind verifier in your browser](https://xiaoyulics.com/wmtrace/provenance.html#lab=zk&model=1&case=plain&task=0&step=4) · [Prove a new verdict](docs/dispute.md) |
| Does a long divergence give a detector more evidence? | [Evidence](https://xiaoyulics.com/wmtrace/evidence.html#case=qwen-1-4-1-synthid&mode=methods&lag=47) · [Theory and scope](docs/evidence.md) |
| Can two watermarks have similar effects on average yet choose different tokens? | [Compare Gamma and KGW](https://xiaoyulics.com/wmtrace/qwen.html#case=qwen-0-0-4-gamma&lag=12&against=kgw) · [Qwen data](docs/qwen.md) |
| How much can one token tell an ideal detector? | [Detection limits](docs/detection-limits.md) |
| How do seven built-in watermarks and my own processor change the same logits? | [Arena](https://xiaoyulics.com/wmtrace/arena.html) · [Write a processor](docs/algorithms.md) |
| What changes if I switch the watermark for just one token? | [One-step Fork](https://xiaoyulics.com/wmtrace/forks.html) · [Time Machine](https://xiaoyulics.com/wmtrace/time-machine.html) |
| Is a difference typical across models, prompts and seeds? | [768-fork study](https://xiaoyulics.com/wmtrace/) · [Interval guide](docs/intervals.md) |
| How much did the first random draw matter? | [Fork atlas](https://xiaoyulics.com/wmtrace/atlas.html) · [Joint winner law](docs/coupling.md) |
| What happens to false positives after searching multiple keys? | [Detector audit](https://xiaoyulics.com/wmtrace/audit.html) · [Replication](docs/replication.md) |

## Quickstart

Python 3.9+ · Standard library replay · Optional CPU inference · Research preview 0.9.0

~~~sh
git clone https://github.com/xiaoyulics/wmtrace.git
cd wmtrace
python -m pip install .
wmtrace qwen --verify --html qwen.html --csv qwen.csv
wmtrace evidence --html evidence.html --csv evidence.csv
wmtrace provenance --html provenance.html
wmtrace verify-study --html study.html --csv curves.csv
~~~

Open `qwen.html`, `evidence.html`, `provenance.html` or `study.html` locally. No weights or API key are needed for the recorded examples. To run a new prompt, see [local model setup](docs/models.md). To cite the software, use [CITATION.cff](CITATION.cff).

## Follow a claim from a tool call to a proof

What does a watermark protect when a model starts using tools? We ran **240 agent trajectories** and **16 text continuations** on Katana with Qwen2.5-0.5B and Qwen3-1.7B-Base. Start with the experiment that surprised us.

[![Replay an edited TRACE action and inspect both evidence channels](docs/provenance.png)](https://xiaoyulics.com/wmtrace/provenance.html#lab=trace&model=0&case=rewrite&task=0&step=3)

**1. Investigate a false alarm.** [TRACE](docs/trace-agent.md) tracks the actions an agent chooses and the number of logged observations. The unmarked Qwen2.5 batch raised an alarm at the 1% threshold. [Hold those actions fixed and inspect 512 additional key pairs](https://xiaoyulics.com/wmtrace/provenance.html#lab=trace&model=0&case=plain&task=0&step=0&key=64). Seven flagged the same unmarked batch.

**2. Find the boundary of an integrity check.** [TrajMark](docs/trajmark.md) recovered deployment label 63 on both batches. [Change one patch target, then flip only its status](https://xiaoyulics.com/wmtrace/provenance.html#lab=traj&model=0&case=edited&task=11&step=6). The protected target triggered an alarm. The status-only edit left the protected record unchanged. With shared random draws, the extra reads and changed read types also altered 3 of 24 proposed patches on Qwen2.5.

**3. Verify a negative.** [ZK-Bind](docs/zkbind.md) lets a verifier check a detector decision without learning its secret key. [Check a real 128-byte Groth16 proof](https://xiaoyulics.com/wmtrace/provenance.html#lab=zk&model=1&case=plain&task=0&step=4) in your browser. Change a token ID and check it again. The proof covers a committed detector and a digest of the distinct token pairs. It cannot establish authorship.

~~~sh
wmtrace agent provenance '{"lab":"traj","model":0,"case":"edited","task":11}'
wmtrace provenance --lab trace --case plain --key-index 64
(cd proof && go build -o wmprove .)
wmtrace provenance --verify-proofs ./proof/wmprove
~~~

The default Python replay runs from packaged records. Fresh proof checks use Go or the browser build. The study uses a constrained coding environment, a shared repeated-bigram mask for both text arms and a single-party research setup. [Read the full protocol, failed pilots and limitations](docs/provenance.md) · [Try the public ZK-Bind Arena plugin](docs/bind-demo.md).

## Seven watermarks, one draw

Give Qwen2.5-0.5B the prompt *“As the sun rose over the bakery, the first thing I noticed was”*. Fix the seed at 4. Apply a watermark only to the first token in bold. The rest of each line comes from ordinary sampling with shared random numbers.

| Intervention | Generated continuation |
| --- | --- |
| None | **how** many customers were there. It was over 20, and |
| KGW | **a** large sign that read "Welcome to the bakery". The baker was |
| Gamma | **the** bakery sign that read "The Best Bakery in Town". I knew |

[Replay these three continuations](https://xiaoyulics.com/wmtrace/qwen.html#case=qwen-0-0-4-gamma&lag=12&against=kgw) or [find a split after ten identical tokens](https://xiaoyulics.com/wmtrace/qwen.html#case=qwen-0-1-47-gamma&lag=11).

[![Qwen propagation curves with the matched token replay](docs/qwen.png)](https://xiaoyulics.com/wmtrace/qwen.html#case=qwen-0-1-47-gamma&lag=11)

**How different are Gamma and KGW?** At +12 on Qwen2.5-0.5B, the answer depends on the question.

| Question | Result | Pointwise 95% interval |
| --- | ---: | ---: |
| How much more often does Gamma differ from plain than KGW does? | +4.35 percentage points | +1.19 to +7.38 points |
| How often do Gamma and KGW differ from each other? | 805 / 1,517 · **53.07%** | 50.99% to 55.23% |

The first comparison needs all three continuations to reach +12. It keeps 1,516 cases. The second needs only the two watermarked paths. In 158 cases all three tokens are different. Those cases contribute zero to the first contrast and one each to the second. Intervals resample seed blocks with prompts and the public key held fixed.

The [Katana study](docs/qwen.md) crosses **Qwen2.5-0.5B** and **Qwen3-1.7B-Base** with 24 prompts and 64 seeds. Each of 3,072 cells has one unmarked control and seven treatments, giving **21,504 matched comparisons**. Explore KGW, Unigram, Gamma, SWEET, Delta-Reweight, DiPmark and SynthID-Text. The [implementation notes](docs/algorithms.md) specify each transform and key schedule.

On both checkpoints, Gamma changes the first draw more often than KGW under ideal shared sampling. Yet at a 1% false-positive budget, an ideal detector has lower power for Gamma. This [calculation](docs/detection-limits.md) assumes the detector knows the key, prompt, intervention position and both sampling distributions.

[Run your own watermark on Qwen](docs/qwen.md#run-your-own-watermark) · [Experimental design](docs/qwen.md) · [Generation code](examples/qwen/run.py) · [Replay checks](docs/qwen-verification.json) · [Per-prompt limits](docs/qwen-limits.json)

## Can one token identify a watermark?

Qwen3 finishes *“When the river froze overnight, the villagers decided to”* with **move**. Its unmarked twin picks **make**. All 48 recorded token IDs differ. With a shared decoder after the first draw and fresh future randomness, the other 47 tokens add **zero new information** about the source once the first token is known.

[![The recorded token move has different implications for method and key attribution](docs/evidence.png)](https://xiaoyulics.com/wmtrace/evidence.html#case=qwen-1-4-1-synthid&mode=methods&lag=0)

1. [Guess the method](https://xiaoyulics.com/wmtrace/evidence.html#case=qwen-1-4-1-synthid&mode=methods&lag=0). With the public key fixed and equal priors on seven methods, observing this one ID assigns **90.1%** posterior probability to SynthID-Text.
2. [Guess the key](https://xiaoyulics.com/wmtrace/evidence.html#case=qwen-1-4-1-synthid&mode=keys&lag=0). Fix SynthID-Text and give 16 public keys equal prior probability. Slot 11 leads at **51.2%**. The actual key, slot 00, gets **40.3%**.
3. [Adjust the entropy budget](https://xiaoyulics.com/wmtrace/evidence.html#case=qwen-1-4-1-synthid&mode=frontier&budget=0.10). Change the mean KL allowance on the fixed unmarked candidate sets and compare maximum entropy with the detection power of an ideal single race.

The [study and paper guide](docs/evidence.md) connects the information profile of [Li, Gao et al.](https://arxiv.org/abs/2607.13003), the contextual entropy optimizer of [Gao, Li et al.](https://arxiv.org/abs/2612.22262) and the [TRACE selection rule](https://arxiv.org/abs/2607.08400). The [Katana experiment](examples/qwen/keys.py) evaluates 5,376 marked first-step distributions. The additional keys supply conditional scores. All displayed continuations use the original public key. These calculations identify experimental labels only.

[Information profiles](docs/forensics.md) · [Reward constraints](docs/frontier.md) · [Numerical results](docs/evidence.json) · [Agent queries](examples/qwen/evidence.jsonl)

## Give an agent a research question

Install the package with `python -m pip install .` or run `PYTHONPATH=src python -m wmtrace` from this checkout. The recorded study, paired counterfactuals and analytical tools run locally without model downloads.

~~~sh
wmtrace agent --mcp
~~~

For an agent with a shell, use individual tools or keep one process open for a sequence of requests.

~~~sh
wmtrace agent --schema
wmtrace agent --jsonl < examples/qwen/queries.jsonl
wmtrace agent qwen_compare '{"model":0,"target":"gamma","reference":"kgw","lag":12,"filter":"all_different","limit":1}'
wmtrace agent qwen_trace '{"id":"qwen-0-0-4-gamma","lag":12,"include_race":true}'
wmtrace agent --jsonl < examples/queries.jsonl
wmtrace agent atlas '{"trial":32,"lag":12,"limit":2}'
wmtrace agent integrated '{"target":"gamma","reference":"kgw","lag":12}'
python examples/research_agent.py --output evidence
~~~

Ask it to **find a case where identical next-token distributions are followed by a split**, identify the exact trial and lag, and check what happens under a different first draw. The [MCP example](examples/research_agent.py) finds a witness, tests the recorded decisions, evaluates sensitivity to removing blocks and writes replayable evidence. The agent can inspect IDs and scores without reading prompt text. Export and inference are separately enabled by the operator.

[Agent guide](docs/agents.md) · [MCP config](examples/mcp.json) · [Counterexample search](docs/witness.md) · [Leave-one-block-out analysis](docs/influence.md)

An agent can return a portable brief and a machine-readable manifest. Use `wmtrace verify-brief manifest.json --html brief.html` to recompute the claims against the same study and check the rendering. The verifier uses a fixed read-only analysis.

## Explore the paths a single recording missed

In Trial 32, a one-step KGW switch changed **0 of 24** token IDs. With the same prefix and future random fields, Adaptive changed **24 of 24**. Integrating over the first draw reverses the order for this example. KGW has **12.26** expected changes and Adaptive **10.03**. One observed pair can be a poor description of its prefix.

~~~sh
wmtrace atlas --trial 32 --html fork-atlas.html --csv integrated.csv
~~~

![A first-token probability matrix, an expected path comparison and two linked continuations](docs/atlas.png)

Open **Across trials** to compare the integrated estimate with the observed curve, including pointwise block intervals. Choose a lag and a prefix to replay the pair. Change how the first draw is shared or ask for the attainable extrema of the whole-window count. The conditional rollouts reuse the original processor and all future fields.

[How the atlas works](docs/atlas.md) · [Joint winner law](docs/coupling.md) · [Whole-window bounds](docs/transport.md) · [Panel estimates](docs/integrated.md) · [Evidence checks](docs/atlas-verification.json)

![An integrated curve with a recorded analogue and the underlying prompt-by-seed matrix](docs/across.png)

For example, at +12, the observed Gamma minus KGW gap is **6.93 percentage points** when each arm uses its own surviving pairs. Integrating the first draw reduces the gap to **0.71 points**. The pointwise 95% seed-block interval runs from **−0.99 to 2.37 points**. This exploratory comparison holds the two models and six prompts fixed. The interval includes zero and does not establish equivalence.

## From a curve to a single draw

Run this from a source checkout and open `study.html`. The report includes **768 recorded forks** from two SmolLM2 checkpoints, six prompts, sixteen seeds and four watermarking algorithms. You can explore it offline without downloading model weights.

~~~sh
PYTHONPATH=src python3 -m wmtrace verify-study --html study.html --csv curves.csv
~~~

Start with **Gamma at +12**. Twelve draws after the switch, the paths chose different token IDs in **46 of 185** pairs that reached that step. That’s **24.9%** with a pointwise 95% bootstrap interval of **19.8% to 29.9%** when resampling seeds on this panel.

![Gamma at +12 with Trial 106 open in the propagation study](docs/study.png)

In **Trial 106**, Gamma changes “As the sun **rises**” to “As the sun **rose**”. The next **11 tokens match** under the original sampler and shared random draws. Then one path chooses “pastries” and the other chooses “roasting”. Open **Time Machine** to see which candidates competed for that token.

Choose **By model** or **By prompt** to compare small multiples on a common scale. Select **vs KGW** to estimate paired differences on matched trials. To run your own grid, edit the [example plan](examples/study.json) and use `wmtrace study` with local models and your own Python processors.

Open **Trace map** to follow one prompt, model, seed and position across all four switches. Select any colored cell to inspect its exact tokens. **Sensitivity** compares the expected and observed first-token changes. In this panel, 69 of the 152 forks that changed the first token later matched and split again. **Full windows** keeps the same pairs at every lag to check the effect of early stopping.

[Read the sensitivity diagnostics](docs/sensitivity.md) · [Run a study](docs/study.md) · [Interpret paired curves and confidence intervals](docs/intervals.md) · [Shared draw checks](docs/study-verification.json) · [Model cross-checks](docs/study-crosscheck.json)

## Switch a watermark for exactly one token

Open the [one-step debugger](docs/pulse.md) from a source checkout. The first command creates an offline, interactive comparison using recorded model runs. The second starts a local Python server for new forks.

~~~sh
PYTHONPATH=src python3 -m wmtrace arena --fork -o forks.html
# After installing .[hf] and preparing the snapshots
wmtrace arena --live --fork --open --snapshot ./smol-135m --model smol-360m=./smol-360m --plugin adaptive=examples/my_watermark.py:mark
~~~

In **Arena**, click a token in a trajectory and choose **Fork**. In **Time Machine**, use **Switch algorithm**. The fork keeps the entire prefix, changes the algorithm for one draw, then restores the original schedule on each path’s own history. The two paths share the same random number for each absolute step and vocabulary ID.

Try **Jump to #27**. On the bundled 135M path, switching off KGW at #12 changes “dusty soil” to “forgotten memories”. The two paths then choose **13 identical token IDs** before separating again at #27. The chart can show total variation or the conditional probability of drawing different IDs. The ticks mark the IDs actually drawn. A single run measures positional changes over the observed window. It does not establish a typical duration or the size of a semantic change.

The offline example includes 480 forks across two models. Choose a cell on the **Fork map** to inspect a different intervention and lag. For new prompts, additional algorithms or longer windows, use live mode. Export a self-contained HTML replay, candidate-level JSON or per-step CSV. [Python API, plugin example and verification](docs/pulse.md)

## Compare algorithms and models

From a source checkout, open a recorded two-model experiment without installing dependencies.

~~~sh
PYTHONPATH=src python3 -m wmtrace arena -o arena.html
~~~

Open `arena.html`. At step 12 of SmolLM2-360M, the five paths select **of**, **star**, **space**, **us** and **astronomer**. Switch from **Own paths** to **Same prefix**. All five now choose **of**. Change the reference to any algorithm and inspect the scores, truncation and common Gumbel draws.

![Five synchronized paths on one prompt](docs/arena.png)

Use the [Qwen batch runner](docs/qwen.md#run-your-own-watermark) to compare trusted plugins with built-ins and export a custom study for an agent. Run `wmtrace methods` to see the full registry, defaults and source fingerprints. Use a live Arena to select [SWEET, Delta-Reweight, DiPmark or SynthID-Text](docs/methods.md) for a new prompt. The older SmolLM2 recording preserves the original five paths.

### Plug in a watermark

A processor receives a `Step` and a full, private CPU logits tensor. Return adjusted logits. wmtrace takes care of sampling, branching, prefix reuse, alignment and recording. See the [example processor](examples/my_watermark.py) and [plugin guide](docs/algorithms.md). Load only trusted Python code.

~~~sh
python -m pip install '.[hf]'
wmtrace arena --live --open --plugin adaptive=examples/my_watermark.py:mark
~~~

**New experiment** starts your own generation. The default local engine uses SmolLM2-135M. To select both example models, follow the [snapshot guide](docs/models.md) and add `--snapshot ./smol-135m --model smol-360m=./smol-360m`. The public report contains a no-watermark control, contextual KGW, fixed Unigram, Gamma reweighting and an entropy-gated example plugin.

~~~python
from pathlib import Path
import wmtrace as wm

lab = wm.Arena()
lab.register("gentle", wm.KGW(delta=0.75))
lab.register("mine", wm.load_plugin("examples/my_watermark.py:mark"))
run = lab.compare("What do pulsars sound like?", seed=2026, steps=32)
print(wm.paired_summary(run, reference="plain"))
Path("report.html").write_text(wm.render_arena(run), encoding="utf-8")
~~~

[Compare and reproduce](docs/arena.md) · [Register your own model](docs/models.md) · [Write an algorithm](docs/algorithms.md) · [Full-vocabulary checks](docs/arena-verification.json)

For recursive branches, forced tokens and sampling changes, use Time Machine below. For decisions about a detector's search policy, use the separate detector viewer.


## Watermark Time Machine

From a source checkout, create an offline debugger with one command. No installation or model download is needed.

~~~sh
PYTHONPATH=src python3 -m wmtrace debug -o debugger.html
~~~

Open `debugger.html` and select **token 12**. SmolLM2 wrote “old books and **dusty** soil”. Remove the green bias for a single draw and the same random numbers give “old books and **forgotten** memories”. The bias returns at token 13. Over 32 aligned positions, including the intervention, **19 token IDs differ**. Leave the bias off and 25 differ. These counts describe one prompt and seed.

![Time Machine comparing the recorded path with a continuation generated without green bias](docs/time-machine.png)

Click a word or scrub through the 96 steps. Press **Space** to play, **← / →** to step and **N** to jump to a changed draw. Inspect the logits and shared noise, try five recorded interventions at every position, or change the sampling parameters for an immediate one-step comparison.

To write your own prompt, regenerate arbitrary branches and export a paired HTML report, install the optional model dependencies from the checkout.

~~~sh
python -m pip install '.[hf]'
wmtrace debug --live
~~~

Open the loopback URL printed in the terminal. The first model request loads a pinned [SmolLM2-135M-Instruct snapshot](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac). Pass `--snapshot /path/to/snapshot` to use local files. The interface opens in English. A language switch and `--lang zh` are available.

**[Time Machine guide](docs/time-machine.md)** · [How the sampler works](docs/time-machine.md#what-the-sampler-holds-fixed) · [How to verify a recording](docs/time-machine.md#check-a-result)

## Replay the detector search

Use the separate detector viewer to inspect localization and false positives. These commands use the source tree with no model dependencies.

~~~sh
PYTHONPATH=src python3 -m wmtrace demo --trace sample.wmtrace.json
PYTHONPATH=src python3 -m wmtrace replay sample.wmtrace.json
~~~

Open `wmtrace.html` in a modern browser. For the commands below, install from this checkout with `python -m pip install .` or use the local wheel.

1. **Signal replay.** Select **Clean**. At the winning coordinates the tail rank is 0.023. Let each of 999 reference keys search the same 390 windows and it becomes 0.274. Now insert one sentence. The peak covers 48 tokens even though only 19 were inserted. The public key makes this an illustration.
2. **Key audit.** Select all ten keys and three prefix lengths. Compare per-test calibration and calibration of the final maximum. Click a column, a row or a single cell to change the rule. The counts preserve overlap across tests on the same texts.
3. Export a trace and rerun the scan. Both the browser and Python use original token coordinates and a shared exclusion mask. Switch language in the header or use `wmtrace demo --lang zh`.

![Splice experiment using one real generation pair](docs/replay.png)

## Bring your own detector

**I have document scores.** Export one JSON object per document and fixed detector. No key material, model weights or prompt text are needed. The checked-in toy file demonstrates the schema.

~~~json
{"id":"a","key_id":"k1","label":0,"score":0.12,"group":"news"}
~~~

~~~sh
wmtrace audit examples/scores.jsonl --threshold 0.8 --target 0.01
wmtrace audit examples/scores.jsonl --policy examples/rule.json
~~~

`audit_scores` compares each score with an inclusive cutoff and reports counts, TPR and simultaneous one-sided FPR upper bounds. With `--require-target` the CLI exits 1 if any observed cell lacks evidence for the requested target. Invalid input exits 2. A pipeline should also check the presence of expected cells. [Assumptions and sample size](docs/risk.md)

**I test multiple keys or configurations.** Give each test its own `key_id`, use one common document ID across tests and supply a complete rectangular panel. `audit_policy` counts one decision per document, with no independence assumption across tests. A missing or duplicated test fails validation. Supply `min_hits=2` for a two-hit rule.

~~~python
from wmtrace import audit_policy, rank_threshold

# Each calibration item is one document's fixed vector of test scores.
def evaluate(calibration_vectors, test_rows):
    threshold = rank_threshold((max(v) for v in calibration_vectors), target=0.01)
    return audit_policy(test_rows, thresholds={"k1": threshold, "k2": threshold})
~~~

The calibration and evaluation documents must be disjoint. The [worked replication](docs/replication.md) uses 300,000 public scores on 10,000 unmarked outputs. The original study reports single-test rates. Our additional rule comparison uses its two 5,000-document splits.

**I can score each token.** Wrap a function `score(ids, key)` that returns one number per position and `None` for unavailable positions. Alternatively, construct `Trace(rows=...)` directly from cached contributions. The first row is the candidate and the rest are matched controls. See [custom.py](examples/custom.py) for an executable toy scorer or [HFLeftHash](docs/hf.md) for a tested CPU adapter.

~~~python
from pathlib import Path
from wmtrace import demo, run, Plan, render_html

trace = demo(insert=19)
result = run(trace, Plan(widths=(16, 32, 48, 64, 96)))
print(result["windows"], result["winner_only_rank"], result["search_rank"])
# 485 0.001 0.028
trace.save("story.wmtrace.json")
Path("story.html").write_text(render_html(trace), encoding="utf-8")
~~~

~~~sh
wmtrace replay story.wmtrace.json --deduplicate --widths 16 32 64
wmtrace view story.wmtrace.json -o story.html
~~~

The whole text is always included. A bare `--widths` requests the whole text alone. Only a predeclared selection plan supports confirmatory interpretation. [Trace format and statistical contract](docs/trace.md)

## Scope

- The original Time Machine tape uses a CPU model and a one-token lefthash watermark. The one-step workspace also accepts registered algorithms and Arena model adapters. The detector viewer supports additive evidence with a common mask. Document score audits work for arbitrary scalar detectors. The KGW selfhash scores in the key audit come from a separate published experiment.
- A trace lets a reviewer recompute downstream statistics. It cannot verify the generator, the key sampler, the honesty of the exported scores or the absence of other searches. Shared scores may leak information. Use public experimental keys and cleared text for public fixtures.
- No result establishes authorship. FPR control does not imply detection power or robustness. This library does not recognize arbitrary AI text.

## Build on it

See [contribution guidelines](CONTRIBUTING.md), the [research roadmap in Chinese](docs/vision.zh.md) and [data attribution](NOTICE.md). The source uses MIT. The derived KGW score panel, its tables and [replication write-up](docs/replication.md) use CC BY-SA 4.0. The demo makes no network requests during computation. Optional generation and public-data rebuild scripts download the documented inputs.

Related projects include [MarkLLM](https://github.com/THU-BPM/MarkLLM) for watermark algorithms and pipelines, [WaterSeeker](https://github.com/THU-BPM/WaterSeeker) for localization and [watermark_validity](https://github.com/Nghi-Dao/watermark_validity) for experiments on fixed-key validity. wmtrace aims to make both generation and evaluation decisions reproducible.
