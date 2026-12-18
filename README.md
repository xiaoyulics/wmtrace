<p align="center">
  <img src="docs/elsewhen.svg" width="100%" alt="Elsewhen — Explore the futures a model could have taken.">
</p>

<p align="center">
  <b><a href="https://xiaoyulics.com/elsewhen/">Open the Observatory</a></b> ·
  <a href="#run-an-experiment">Quickstart</a> ·
  <a href="docs/protocol.md">Agent protocol</a> ·
  <a href="docs/watermark.md">Watermark Lab</a> ·
  <a href="README.zh-CN.md">中文</a>
</p>

> **We built tools to train models, evaluate models, and deploy models.**<br>
> **We are building tools to investigate the futures they never took.**

A model begins a sentence with *As the sun rises*. Change the decoding rule for one token and the model writes *rose*. Then the next eleven tokens agree, word for word. Has the effect worn off?

At the twelfth step, one bakery smells of **pastries**. The other smells of **roasting vegetables**.

Elsewhen is an open-source toolkit for running that experiment. Save a decision, intervene briefly, restore the original policy and replay both continuations with the same random draws. A researcher can follow the split in a browser. An agent can find it, test the claim and hand back the exact step.

[![Elsewhen Observatory showing two real SmolLM2 continuations at the second split, with eleven matching tokens between the differences.](docs/observatory.png)](https://xiaoyulics.com/elsewhen/#case=bakery&lag=12)

<p align="center"><em>Trial 106 · SmolLM2-135M-Instruct · seed 8149478 · one Gamma step · original decoding resumes at +1</em></p>

## Run an experiment

**No installation.** [Start at the second split](https://xiaoyulics.com/elsewhen/panel.html#case=trial-106&lag=12) or download the [13-case Observatory](https://github.com/xiaoyulics/elsewhen/releases/download/v0.1.0/elsewhen.html) or the [complete replay panel](https://github.com/xiaoyulics/elsewhen/releases/download/v0.1.0/elsewhen-panel.html) and open the HTML file locally. Use the arrow keys to move one step. Switch to **Temperature 1.5** without moving the playhead. Look at what stays the same.

**Python 3.9+** · Use a fresh environment. Replay works with the standard library, offline, without weights or an API key.

~~~sh
git clone https://github.com/xiaoyulics/elsewhen.git
cd elsewhen
python -m pip install .
elsewhen demo --open
elsewhen inspect bakery --lag 12
elsewhen twins trial-106
~~~

The last command asks a different question. **Could you tell which intervention happened by reading all 24 token IDs?** In this example, Gamma, Unigram, Adaptive and a one-step temperature increase produce exactly the same sequence. All four select *rose* under the same draw, then the original decoder sees the same history and future draws. A single path cannot distinguish those four decisions here.

<details>
<summary><b>Audit the result</b> · 66 of 152 changed watermark trials shared their path with another watermark</summary>

The original panel crosses two model checkpoints, six prompts, sixteen seeds and four watermark processors. Of the 768 one-step interventions, 152 changed the first token. Among those 152, 66 belong to a group of two or more watermark methods with the same changed sequence in a matched context. There are 29 such groups. The temperature probes are separate.

~~~sh
python examples/indistinguishable.py
elsewhen agent occupancy '{"trial":106}'
elsewhen verify --full
~~~

[Every matching group](docs/indistinguishable.json) · [Counting script](examples/indistinguishable.py) · [Mathematical derivation](docs/occupancy.md)

What if the one recorded draw was unusual? Integrating over the shared Gumbel noise at those 192 fixed contexts gives **37.710%** for the pooled fraction of changed choices that share their new ID with another watermark. A separate check using 25,165,824 five-arm draws gave **37.713%**. These are re-draws of recorded distributions. They add no new prompts or model calls. See the [counts and audit](docs/occupancy-audit.json).

</details>

## From one fork to thousands

The [field study](https://xiaoyulics.com/elsewhen/field.html#case=scale-0-1-4-kgw&lag=12) compares three watermark interventions and four decoding changes across two SmolLM2 checkpoints, 24 completion prompts and 16 shared seeds. Each of the **5,376 paired trajectories** runs for up to 48 tokens. Click a curve to inspect the pairs that contributed at that lag.

Of the [1,792 pairs that changed at the switch](docs/field-summary.json), **1,133** later agreed at a position and then split again. Stopping the replay at the first matching token would miss each of those later differences.

[![Field study with a propagation curve and a linked pair of continuations](docs/field-study.png)](https://xiaoyulics.com/elsewhen/field.html#case=scale-0-1-4-kgw&lag=12)

~~~sh
elsewhen scale --html field.html --csv curves.csv
elsewhen agent --field field_point '{"model":0,"arm":"gamma","lag":12,"limit":3}'
~~~

A point measures the fraction of **paired token IDs that differ at that step**. Once either path stops, it leaves subsequent denominators. The bands are pointwise 95% bootstrap intervals over seed blocks with prompts fixed. They do not measure semantic distance or establish a ranking on new prompts.

[Study design and GPU runner](docs/scale.md) · [Original 768-trial study](docs/study.md) · [Interval guide](docs/intervals.md) · [Sensitivity to coupling](docs/coupling.md)

## Five labs, one question

| Lab | What can you change for one step? | Evidence today |
| --- | --- | --- |
| [Watermark](docs/watermark.md) | Substitute a logit processor. How far does a single marked choice travel? | Live local inference, recorded studies, [plugin API](docs/algorithms.md) |
| [Sampling](docs/sampling.md) | Change temperature, top-p or top-k. Which tokens become possible? | Real model captures, candidate scores and shared noise |
| [Agent](docs/core.md) | Force a courier to detour. Can identical actions hide different positions? | A replayable grid simulation |
| [Reasoning](docs/pilots.md) | Corrupt a register. Can a correct final answer conceal the error? | A checked arithmetic program |
| [Alignment](docs/pilots.md) | Favor urgent requests for a step. Which later request loses a slot? | A constrained allocation simulation |

The last three labs are small programs with observable state and known rules. They demonstrate experiments that can be checked end to end. They provide no evidence about a language model’s private reasoning or safety.

## Bring your own system

**Core** checkpoints JSON state, forks at an absolute index and addresses random draws by step and label. **Observatory** turns a pair into a portable HTML replay. Here a second server briefly helps a queue.

~~~python
from pathlib import Path
from elsewhen import Experiment, case_from_pair, render, verify_pair

def queue(backlog, step, draws, intervention):
    arrivals = int(draws.uniform("arrivals") * 4)
    served = 2 if intervention == "extra server" else 1
    backlog = max(0, backlog + arrivals - served)
    return backlog, backlog

run = Experiment(start=4, step=queue, seed=42, horizon=24).run()
pair = run.fork(at=3, intervention="extra server")
assert verify_pair(pair.to_dict(), queue)["replayed"]
view = case_from_pair(pair, title="One extra server", unit="tick")
Path("queue.html").write_text(render(view), encoding="utf-8")
~~~

**Atlas** asks how much the first draw mattered. Integrate over possible first-token pairs, then follow each stored continuation under the original suffix draws. [Explore the atlas](docs/atlas.md) or [inspect the joint law](docs/coupling.md).

**Protocol** gives agents the same experiment IDs and observations. Start with a read-only server, expose a larger field study when needed, or keep an agent in a single JSONL process.

~~~sh
elsewhen agent --schema
elsewhen agent --field --mcp
~~~

[Connect an MCP client](examples/elsewhen-mcp.json) · [Ask for a counterexample](docs/witness.md) · [Export a replay and evidence](docs/protocol.md) · [Run an autonomous study](docs/agents.md)

## Reproduce and extend

- **Check the recordings** with `elsewhen verify --full`. For fresh model calls, install `python -m pip install '.[hf]'` and follow the [model guide](docs/models.md). Replay checks stored choices. Rerunning inference also requires compatible weights, numerics and software.
- **Add an algorithm** using the [example processor](examples/my_watermark.py). The distribution includes `wmtrace` and the original recording formats. Use a fresh environment if you previously installed standalone `wmtrace`.
- **Contribute a counterexample** with a precise intervention, matching assumptions and a small [replayable failure](CONTRIBUTING.md). Please remove private prompts, credentials and sensitive data before sharing.
- **Cite the software** using [CITATION.cff](CITATION.cff). Code is [MIT licensed](LICENSE). The derived KGW audit panel and associated tables use CC BY-SA 4.0. See [data sources and attribution](NOTICE.md).

<p align="center"><i>Explore the futures a model could have taken.</i></p>
