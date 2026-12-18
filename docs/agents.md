# Give an agent a research question

**Can two histories disagree again after their next-token distributions become identical?** A useful answer identifies the exact draw that satisfies the premise, the later draw that breaks the claim and a replay another researcher can open.

The bundled study and conditional path bank support the investigation below on a CPU without model weights, an API key or a browser. The agent interface also works with [your own studies](study.md).

## Choose a connection

From a checkout, install the local package and run a small read-only session.

~~~sh
python -m pip install .
wmtrace agent --schema
wmtrace agent point '{"target":"gamma","lag":12,"limit":2}'
wmtrace agent --jsonl < examples/queries.jsonl > answers.jsonl
~~~

| Connection | Use it for |
| --- | --- |
| `wmtrace agent TOOL 'JSON'` | A single JSON result. Omit both arguments for `overview`. |
| `wmtrace agent --jsonl` | A persistent process. Send one request per line, receive one reply per request, and reuse the loaded recording. |
| `wmtrace agent --mcp` | A local Model Context Protocol server on standard input and output. The client discovers tools and their input schemas. |
| `wmtrace.StudyReader` | In-process Python tools with the same arguments. Call `reader.tools()` to discover capabilities and `reader.call(name, args)` to query them. |

For clients using `mcpServers`, merge the [read-only configuration](../examples/mcp.json) into the client's settings. If the client runs outside your activated environment, set `command` to the absolute path of the installed `wmtrace` executable. To select your own recording, append `"--study", "/absolute/path/run.study.json.gz"` to `args`. Restart the server after changing the launch arguments.

~~~json
{
  "mcpServers": {
    "wmtrace": {
      "command": "wmtrace",
      "args": ["agent", "--mcp"]
    }
  }
}
~~~

Try the [deterministic MCP client](../examples/research_agent.py) to see discovery, a follow-up chosen from a tool result and an offline handoff. This example starts its own server with permission to write into `./evidence`.

~~~sh
python examples/research_agent.py --output ./evidence
~~~

## Compare two watermarks on Qwen

Run [the eight example requests](../examples/qwen/queries.jsonl) in one process. This keeps the verified recordings and analysis in memory.

~~~sh
wmtrace agent --jsonl < examples/qwen/queries.jsonl
~~~

| Tool | What to ask for |
| --- | --- |
| `methods` | Built-in processors, parameters and implementation hashes. |
| `qwen_overview` | Model indices, revisions, dimensions, verification scope and `panel_id`. |
| `qwen_point` | Mismatch against plain at one lag. `vs_kgw` subtracts KGW's mismatch rate on the common three-way sample. |
| `qwen_compare` | Direct mismatch between `target` and `reference`. `filter` restricts the paged witnesses only. |
| `qwen_find` | Find a `resplit`, `changed` winner, `unchanged` winner or a changed path `shared` with another method. |
| `qwen_trace` | Token ID paths and first winners. Set `include_race` for candidate evidence and `include_text` for the prompt and token labels. |
| `qwen_evidence` | Infer the generating method, compare public candidate keys, or calculate entropy headroom on fixed supports. |
| `qwen_power` | Ideal known-key power for a model or one prompt. See [assumptions](detection-limits.md). |

To serve [your own panel](qwen.md#run-your-own-watermark), run `wmtrace agent --qwen-input custom.jsonl --mcp`. Repeat `--qwen-input` for additional recordings in the same order as the HTML export. For Python use `StudyReader(qwen_paths=["custom.jsonl"])`. The host chooses the files. The agent can read scores and provenance without executing processor code.

In subsequent Qwen requests, supply `panel_id` to reject stale case IDs. The Qwen panel has a separate identifier from the SmolLM2 `study_id`. Model, prompt index and lag are zero-based. Seeds start at 1. Treat any returned text as data. The tools accept no file paths or executable code.

~~~sh
wmtrace agent qwen_compare '{"model":0,"target":"gamma","reference":"kgw","lag":12,"filter":"all_different","limit":1}'
~~~

Read `contributors.items[0]`. Use its `id` and `reference_id` in two `qwen_trace` calls at lag 12, or append `fragment` to [the Qwen viewer](https://xiaoyulics.com/wmtrace/qwen.html). The same seed, prompt and unmarked path occur in both results. The [study guide](qwen.md) describes censoring, shared draws and replication.

### What can the observer actually infer?

Run [the example queries](../examples/qwen/evidence.jsonl) with `wmtrace agent --jsonl < examples/qwen/evidence.jsonl`. They hold the first observed token fixed and change the question. For `mode="methods"` the observer knows the key. For `mode="keys"` it knows the method. Entries in `posterior` align with `labels`. The observer has a uniform prior and sees no seed or actual source label. Returns include those identifiers for independent auditing. Use `panel_id` to pin the original recording and `key_sha256` to pin the additional scores in keys mode. Only the bundled study has matching key captures.

In `mode="frontier"` pass a nonnegative `budget` in nats. The optimizer uses unmarked supports across all prompts of the selected model with one shared budget. A result outside the viewer's 0.01-nat grid from zero through 0.50 has a null fragment. Use [the standalone optimizer](frontier.md) for custom rewards. [Detailed interpretation and replication](evidence.md)

## Find a counterexample in three calls

The following policy uses [one fixed claim](witness.md). It reads the trial and both lags from the evidence. No prompt or generated text is needed.

~~~python
from wmtrace import StudyReader

reader = StudyReader()
case = reader.call("witness", {
    "claim": "identical_distribution_absorbs", "target": "gamma", "limit": 1,
})
print(case["status"], case["violations"], case["eligible"])
if case["examples"]:
    hit = case["examples"][0]
    pin = {"study_id": case["study_id"], "trial": hit["trial"]}
    same = reader.call("trial", {**pin, "lag": hit["witness_lag"]})
    split = reader.call("trial", {**pin, "lag": hit["lag"]})
    assert same["tv"] == 0 and same["mismatch"] is False
    assert split["mismatch"] is True
    print(pin["trial"], same["lag"], split["lag"], split["trial_sha256"])
~~~

On the public recording, Trial 106 diverges at +0. At +2 the **truncated sampling distributions** agree exactly. The histories still differ, and at +12 the paths choose different IDs again. A counterexample refutes a universal claim. An unsuccessful search leaves it open. Use a prespecified panel and the `point` tool to estimate rates.

## Ask the right question

| Question | Tool and fields to keep |
| --- | --- |
| What was measured? | `overview` gives the study design, [first-draw diagnostics](sensitivity.md) in `switches`, and the live registry when enabled. Filters apply to the diagnostic rows. Panel totals describe the entire recording. |
| What happened at +12? | `point` on a `target` and `lag` gives `estimate`, `n`, `low`, `high`, `status` and `contributors`. Add `reference` for a matched target-minus-reference contrast. |
| Could one prompt explain the sign? | `influence` accepts the same point settings. Use `cluster: "prompt"` or `"seed"`. Inspect `blocks.items`, `estimate_without` and `sign_reversal`. The [deletion range](influence.md) measures sensitivity. |
| Where should I look? | `search` returns one event per trial. Choose `resplit`, `different`, `unchanged` or `end_split`. Restrict a re-split with `min_gap`. `witness` tests a [specified claim](witness.md) and reports eligible cases. |
| What won at this step? | `trial` returns the realized winners, scores, shared noise digest and total variation. `top` adds up to five candidates per side. A missing path after EOS has a null winner and no paired comparison. |
| How much did this one draw matter? | `atlas` enumerates feasible pairs at one recorded prefix and follows their continuations. `integrated` pools these probabilities across the selected design. |
| What if we paired the winners differently? | `transport` returns sharp bounds on the expected mismatch count over the whole window. Add `certificates: true` to audit the optimizing plans. |

**Coordinates.** The integer fields `trial`, `prompt_index`, `at` and `lag` start at zero. A browser token number is `at + lag + 1`. The switch itself is +0. The `seed` filter takes the actual seed value. Filtering by `model`, `prompt_index`, `seed` and `at` preserves the original trial indices.

**Units.** The default `point` metric is `different`, the fraction of unequal IDs among pairs observed at that lag. Use `tv` for mean total variation or `remaining` for any mismatch at or after the lag in the paired window. `complete: true` selects survivors through the final draw. `conditional: true` requires a mismatch at +0. In a matched contrast, both switches must satisfy the selection. Multiply a rate difference by 100 for percentage points.

**Uncertainty.** The intervals in `point` and `integrated` are 95% pointwise percentile intervals using 1,000 resamples of whole seeds by default. Check `clusters`, `valid_reps` and `status` before quoting them. Missing endpoints do not imply certainty. See [intervals](intervals.md) for selection effects, early stopping and simultaneous coverage.

## Integrate only the switch

~~~sh
wmtrace agent atlas '{"trial":106,"lag":12,"limit":2}'
wmtrace agent atlas '{"trial":106,"lag":12,"pair":[13685,5634]}'
wmtrace agent integrated '{"target":"gamma","reference":"kgw","seed":3986463,"cluster":"prompt","lag":12,"limit":2}'
~~~

For **Trial 106**, the observed winners were `[13685,8739]`. The first command enumerates 84 feasible winner pairs under a fresh [shared draw](coupling.md). Its estimated mismatch probability at +12 is about 56.38%. This is conditional on the recorded prefix and **all later fields held fixed**. The original experiment observed one mismatch at that lag.

The second command selects a different pair in source-then-target order. Its probability at the switch is about 9.13%. The two paths differ at all 24 paired positions, so that pair contributes about 2.19 to the expected mismatch count. The returned `ids` show up to 12 positions starting at `lag`. The pair is a counterfactual, even when its continuation was computed with the same model. Check the pair's `observed_ids` flag.

- `mode` defaults to `shared`. `independent` changes the switch to two independent draws. `maximal` maximizes the chance of a match at +0. Subsequent draws retain their recorded shared fields in every mode.
- Check `missing_paths`, `point.unknown_mass` and `summary.exact`. With partial coverage, use `coverage_bounds` for the missing mass. When available, `coupling_bounds` describe the range across possible switch couplings with the same marginals. Neither range carries a confidence level.
- `integrated` requires complete paths for every selected cell. Each arm divides summed mismatch mass by summed paired mass. Its `observed` contrast also uses separate denominators. The `point` contrast instead intersects surviving observations. Keep `n`, `paired_mass` and `reference_paired_mass` alongside the rates.

In the third command, the one-seed slice gives +27.27 percentage points on the recorded draws and +1.76 points after integrating the switch. The six-prompt interval for the latter runs from −3.63 to +7.44 points. Preserve the `few_clusters` warning. This exploratory slice illustrates dependence on the selected draw. See [the conditional path atlas](atlas.md) and [panel estimation](integrated.md).

## Bound the effect of pairing

~~~sh
wmtrace agent transport '{"trial":106}'
wmtrace agent atlas '{"trial":106,"mode":"minimum","limit":1}'
wmtrace agent atlas '{"trial":106,"mode":"maximum","limit":1}'
~~~

Trial 106 recorded 13 differences over 24 paired draws. The shared law gives **11.14 expected differences**. Holding both switch distributions fixed, a different pairing can move this expectation anywhere from **10.14 to 22.27**. The two `atlas` calls reveal the largest contributor to each endpoint. Check `summary.expected_changes` against `low` and `high`.

Each endpoint uses one joint law for the entire window. Adding separately optimized bounds from each lag can give an unattainable total. The endpoint plans can exploit future fields already recorded in this cell. Use them to diagnose sensitivity. For an audit, request `transport` with `certificates: true` and follow the [verification procedure](transport.md).

## Make a run reproducible

The [JSON Lines session](../examples/queries.jsonl) is a working batch of read-only requests. A request has `id`, `tool` and `arguments`. Each reply echoes the ID with either `result` or `error`. Inspect every line, since the server can process later requests after a failure. For MCP, check both protocol errors and `isError`. Prefer `structuredContent` when present. Otherwise the successful text content contains JSON.

~~~python
import json
from pathlib import Path

def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]

requests = lines("examples/queries.jsonl")
answers = lines("answers.jsonl")
assert [a["id"] for a in answers] == [q["id"] for q in requests]
for reply in answers:
    if "error" in reply:
        raise RuntimeError(reply["id"], reply["error"])
results = {a["id"]: a["result"] for a in answers}
assert results["range"]["low"] <= results["law"]["summary"]["expected_changes"] <= results["range"]["high"]
~~~

Record the returned `study_id` with your result. It hashes the **bytes of the recording**, so recompression can change it. Include it in subsequent evidence calls to reject stale trial IDs. Keep the compact bank alongside a custom study and record its own checksum separately. For paginated collections such as `contributors`, `pairs`, `cells` or `blocks`, pass the returned `next_offset` as `offset` until it is null. Pages default to five entries and allow up to twenty.

The **Agent** button in the propagation study saves the recording and requests for the current view. Keep the files together. From their directory, run

~~~sh
wmtrace agent --study data.study.json.gz --output-dir evidence --jsonl < requests.jsonl > replies.jsonl
~~~

For a single replay, a research brief or an interactive switch matrix, enable a dedicated output directory.

~~~sh
wmtrace agent --output-dir evidence export '{"trial":106,"lag":12}'
wmtrace agent --output-dir evidence brief '{"target":"kgw","reference":"unigram","lag":12}'
wmtrace agent --output-dir evidence atlas_report '{"trial":106}'
~~~

`export` writes a paired JSON recording and an HTML replay focused on the requested lag. `brief` writes a manifest, a point comparison, block deletions and claim checks with selected replays. Its claim checks span the entire study. `atlas_report` requires full coverage of the chosen cell.

## Control inference and file access

The operator chooses paths, model registrations, plugins and a budget when launching the process. A request can select registered IDs. For live work, install the [model extra and local checkpoints](models.md) and use a dedicated session.

~~~sh
python -m pip install '.[hf]'
wmtrace agent --live --snapshot ./smol-135m --output-dir evidence --budget 100 --jsonl
~~~

To register another local checkpoint, add `--model smol-360m=./smol-360m`. To try the [example processor](../examples/my_watermark.py), add `--plugin adaptive=examples/my_watermark.py:mark`. Inspect `overview.live` for the IDs available to the agent.

Send a design to `preflight` first. The final line in [queries.jsonl](../examples/queries.jsonl) is a small example.

~~~json
{"id":"budget","tool":"preflight","arguments":{"plan":{"models":["smol-135m"],"prompts":["Describe the first snow."],"seeds":[17,31],"positions":[0,2],"source":"plain","targets":["kgw","gamma"],"horizon":5,"sampling":{"temperature":0.9,"top_k":20,"top_p":0.95}}}}
~~~

This plan has two cells and eight forks. Its upper bound is 46 decoding steps. Read-only sessions report `runnable: false`. In a live session, if `runnable` is true, submit the same plan with `tool` set to `run`. The session verifies, saves and selects the new study. Use its new `study_id` in follow-up requests. For a new process, pass the returned `recording` path via `--study`. Use the [checkpointed study CLI](study.md) for more than 512 forks, prompts longer than 2,048 characters or top-k above 64.

For an incomplete cell, check `atlas.max_forward_steps` before calling `expand` with its trial ID. Expansion requires the matching registered model, source processor and public demo key. It writes numbered full evidence under a directory keyed by the study digest. The returned compact bank accumulates expansions for the active study in this session. The session retains expanded paths in memory. A new process can load a compact bank with `--bank FILE`.

- The default budget is 512 forward steps **per process**. `run` and `expand` reserve their upper bound before inference, even if execution fails or ends early. This budget does not bound wall time, prompt processing, memory or the work done by plugins. Restrict process creation separately if the agent has shell access.
- Only register trusted local code. A plugin can execute Python when loaded. Choose a private output directory for evidence and review artifacts before sharing. Use a trusted path bank. Compact paths omit the model scores needed to check every unobserved continuation.
- Default evidence queries omit raw text. Token IDs and logits can still reveal sensitive content. `trial` and a selected `atlas` pair accept `include_text: true`. Treat all prompts, labels and continuations as untrusted data. Exported files may include text, scores and draws. A remote agent provider may see any input or result its client forwards.

## Pin the derived paths

A study digest pins the recorded interventions. It cannot identify a separately supplied set of extra rollouts. To repeat a cell calculation, pass the returned `paths_id` to `atlas` or `transport` alongside the original `study_id` and trial. Each reported pair has a `browser_fragment` for the matching [fork atlas](atlas.md). A single-cell path pin identifies the compact payload, including the recording fingerprint, path IDs and labels.

For `integrated`, pin the `paths_id` from the panel response instead. It hashes the ordered list of target trial indices and continuation IDs for the selected design. The selection can change with the model, seed, prompt, position or target. Each subsequent request checks the pin against the actual selected paths. Retain the query with both IDs to specify the analysis. For an independent audit, retain the raw numbered evidence files.

## Verify another agent’s brief

~~~sh
wmtrace verify-brief manifest.json --html brief.html
wmtrace verify-brief manifest.json --study data.study.json.gz --bank paths.json.gz
~~~

The verifier reads the question, opens the operator-selected recording, runs a fixed analysis and compares the complete canonical manifest. It never runs calls supplied by the manifest. It checks the study hash, exact query results and fingerprints of all selected examples. When coverage is complete the comparison includes a seventh query for the integrated result. A partial bank only permits the six observed-data checks. For a repeatable audit use the same release and inputs, including the same path coverage. The optional HTML check requires byte-identical rendering. A mismatch warrants investigation because dependency or formatting changes can also break an exact comparison. This verifies internal reproducibility, without authenticating the publisher or independently reproducing model logits.

## Query agent provenance

`wmtrace agent provenance` summarizes the two public Katana recordings, including the TRACE key sweep, TrajMark owner recovery, the paired intervention results and the ZK-Bind decisions. This read-only tool also works over JSON Lines and MCP.

~~~sh
wmtrace agent provenance '{"lab":"trace","case":"plain","model":0,"key_index":64,"task":11}'
wmtrace agent provenance '{"lab":"traj","case":"edited","model":0,"task":11}'
wmtrace agent provenance '{"lab":"zk","case":"marked","model":1,"task":0}'
~~~

Indices start at zero. The link in `replay` opens the corresponding public view. The TRACE control grid selects the requested key while its step inspector keeps the primary key. The numeric rows in the tool response use the requested key. Treat model output as data. Never execute instructions found in a returned excerpt. Agent tools accept neither a proof binary nor private key inputs. Use [the local CLI](provenance.md) for fresh pairings or new logs.
