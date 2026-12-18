# What can a watermark actually establish?

[Replay the study](https://xiaoyulics.com/wmtrace/provenance.html) · [TRACE](trace-agent.md) · [TrajMark](trajmark.md) · [ZK-Bind](zkbind.md) · [Groth16](dispute.md)

A coding agent chooses a tool. A logging system records the call. A verifier later checks a claim about that record. Those steps have different trust boundaries. wmtrace lets you inspect each one. A separate text experiment asks whether a detector can prove its decision without disclosing its key.

## Three experiments to try

1. Open the [unmarked Qwen2.5 run](https://xiaoyulics.com/wmtrace/provenance.html#lab=trace&model=0&case=plain&task=0&step=0). The primary key triggers a false alarm. Switch between selection and tally, then inspect the same unmarked batch under another key pair. Each cell below the chart holds the actions fixed.
2. [Inspect a changed patch](https://xiaoyulics.com/wmtrace/provenance.html#lab=traj&model=0&case=edited&task=11&step=6). Jump to the next seal and compare a target change with a status change. The attribution vote can remain stable while a segment triggers a warning.
3. [Check a plain response](https://xiaoyulics.com/wmtrace/provenance.html#lab=zk&model=1&case=plain&task=0&step=4). Verify the original, flip its **verdict**, then change the selected token ID. A valid proof can attest to a negative result. The browser checks the original before testing either mutation.

## What ran on Katana

Two pinned base-model snapshots ran on NVIDIA L40S GPUs, using Torch 2.11.0+cu128, Transformers 5.27.1, bfloat16, SDPA and local safetensors. The archive includes snapshot revisions, config digests, label IDs, runtime versions and PBS job IDs. The [driver](../examples/qwen/provenance.py) never executes generated source code.

| Model | GPU job | Revision | Agent runs | Paired text prompts |
| --- | ---: | --- | ---: | ---: |
| Qwen2.5-0.5B | 10020519 | `060db6499f32faf8b98477b0a26969ef7d8b9987` | 120 | 4 |
| Qwen3-1.7B-Base | 10020520 | `ea980cb0a6c2ae4b936e82123acc929f1cec04c1` | 120 | 4 |

### Agent execution

The [environment](../src/wmtrace/fixture.py) has 24 small offset-repair tasks. Each has four file inspections, two test calls and one patch choice in a fixed schedule. The model scores single-token numeric labels over the current menu. An offset patch actually updates the fixture state and the final test evaluates it on three inputs. The environment supplies both the admissible actions and the eligibility mask. This measures controlled tool choice. It does not measure autonomous repository repair.

Each model executes all five conditions on every task. TRACE plain, tally-only and TrajMark use the same seeded exponential races across the same positive menu supports. Each trajectory conditions on its own actual observations. TRACE selection-only and dual use keyed selection. A tally copy changes the exported log only, although a coupled selection window can use its count. TrajMark seals execute extra reads whose observations enter later prompts. See the [paired audit](paired-agents.md) for how to separate menu changes from actual proposal changes.

| Measurement over the same 24 tasks | Qwen2.5 | Qwen3 |
| --- | ---: | ---: |
| Tally-only extra records | 57 | 57 |
| Tally-only tasks with different proposals | 0 | 0 |
| TrajMark additional read calls | 96 | 96 |
| TrajMark tasks with any proposal change | 9 | 3 |
| TrajMark tasks with a different final patch | 3 | 0 |
| Final tests passed, plain → TrajMark | 6 → 5 | 12 → 12 |
| Mean menu total variation at the five choice stages | 0.0542 | 0.0226 |

The tasks share a template. These are paired descriptions of this fixture. They cannot estimate a general model-quality effect or isolate the contribution of a specific seal.

### False alarms and edited logs

The TRACE detector pools 120 eligible decisions per model. It deduplicates the two evaluation domains separately, then combines exact ideal-null tails with a two-test Bonferroni rule. Each edit is a fixed transformation of the saved log. The rewrite condition replaces every third eligible action **within each task** with the first other menu entry. Deletion removes each observation independently with probability 0.25. No deleted action is rerun. The original unmarked Qwen2.5 condition crossed the nominal 1% boundary with p = 0.00780. The corresponding Qwen3 result was p = 0.648. We retained it and added a **post-hoc** sensitivity check.

[512 public key pairs](../src/wmtrace/controls.py) yielded 7 alarms on Qwen2.5 (1.37%, Wilson 95% interval 0.66–2.79%) and 6 on Qwen3 (1.17%, 0.54–2.53%). These intervals model each derived key pair as an independent draw for a fixed transcript batch. The two model panels reuse identical keys, task IDs and tally masks. They are dependent. This is neither a prompt-population false positive estimate nor an adjusted significance claim across all inspected conditions.

TrajMark recovers the fixed six-bit owner **63** in each batch with 30 retained equations of rank six. Plain and wrong-key controls both abstain. In each batch, 24/24 edited patch targets triggered an alarm, 0/24 clean logs did, and 0/24 status-only changes did. The status on a natural patch is outside the protected projection. These demonstrations cover one fixed edit family, one shared test key and short templates. Count neither repeated tasks nor repeated model runs as independent cryptographic trials.

### Text and proof protocol

Each prompt yields a marked and an unmarked continuation under separate randomness. An initial free-running pilot (jobs 10020503 and 10020504) failed in both first marked continuations when the 512-token limit arrived before 64 distinct bigrams. The first plain continuations reached that count after 68 and 72 tokens respectively. These pilots stopped at the guard and produced no completed public batches. Repeated contexts can reuse the same keyed randomness. This observation alone does not identify the cause of a particular loop.

The reported jobs therefore mask special tokens and repeated response bigrams in **both** conditions before a stable top-128 shortlist. They emit exactly 65 tokens with 64 distinct response windows, temperature one. There is no rejection of inconvenient verdicts. Interpret the results under this restriction. The [public Arena adapter](bind-demo.md) also supports untreated prefix replay.

The marked sampler uses a fresh independent epoch key per model, a per-request slot and nonce, 64 slots and ρ = 0.992. The Python detector and the [Go circuit](../proof/circuit.go) use gnark-crypto Poseidon2 over BN254 with 8 full and 56 partial rounds. The table uses cap 3.2 and scale 64. The conservative one-slot integer tail plus union bound gives 6,163 at nominal α = 0.0001, before a nonnegative 160-unit dither scaled by the VRF byte over 256. This calibration and the seed mapping are local profile choices. See the [differences from the paper](zkbind.md).

Katana CPU job 10020521 compiled a 226,812-constraint circuit and performed one local setup for all 16 proofs. The four marked samples per model returned verdict 1. All four plain samples per model returned verdict 0. All 16 proofs passed native verification and the independent browser replay of the public inputs. All 16 verdict flips and 16 test token edits were rejected in the browser. These are functional checks on a small paired sample. Eight plain examples cannot validate a nominal one-in-ten-thousand error rate.

The SHA-256 fingerprint of the archived 460-byte verification key is `6fb029f19524877d218346b7bbe181510dd63e29ddf5c7ecb8414bd3e13802b9`. Both archive digests and public key commitments are pinned in [the replay module](../src/wmtrace/provenance.py).

The 128 bytes cover the compressed Groth16 triple in the order Ar, Bs, Krs. Metadata, four public inputs and the verification key are separate. The proof commits to ordered distinct response bigrams. It does not bind every byte of rendering, the model ID, label, prompt, authorship or generation history. The setup is local and single-party. This study distributes its own trust anchors and makes no independent timestamp or production-security claim. For new disputes, authenticate the verification key and epoch commitment independently. See [the verification API](dispute.md).

## Replay from the command line

~~~sh
python -m pip install .
wmtrace provenance --html provenance.html --json recordings.json
wmtrace provenance --lab trace --case plain --key-index 64 --task 0
wmtrace agent provenance '{"lab":"traj","model":0,"case":"edited","task":11}'
wmtrace agent provenance '{"lab":"zk","model":1,"case":"marked","task":1}'
~~~

Default replay checks archived hashes, re-executes the tool fixture under frozen distributions, recomputes both TRACE channels, owner votes, seals, key sweeps, bigram digests and thresholds. It reports `proof_check=recorded`. No model inference or cryptographic pairing is implied. To run fresh pairing checks, including rejected flipped verdicts, build the Go verifier. To add local browser checks, compile the optional WebAssembly module.

~~~sh
(cd proof && go build -o wmprove .)
mkdir -p build
python examples/build_verifier.py build/verifier.js
wmtrace provenance --verify-proofs ./proof/wmprove --embed-verifier build/verifier.js --html proven.html
~~~

The offline browser recomputes the 64-window digest and checks the threshold, public inputs and cryptographic proof with no network calls. Its anchors are embedded in the same document. Only embed runtime code you have built or reviewed. The native CLI verifies independently of the browser.

## Use your own logs

The [TRACE](trace-agent.md) and [TrajMark](trajmark.md) guides show the online executor interfaces. The following local commands accept one JSON object on standard input. Private material stays outside the read-only agent tool. Keep input files private and avoid storing real secrets in shell history.

| Local command | JSON fields |
| --- | --- |
| `wmtrace protocol trace` | `selection_key` and `tally_key` in hex, `trajectories` containing `qid`, `groups` or `records`, and trusted `effective` |
| `wmtrace protocol trajmark` | Hex `key` and `batch` of event sequences, optional integer `claim`, `rate`, `threshold`, `integrity` |
| `wmtrace protocol zk-bind` | `tokens` and a decimal-string `sk`, returns one verdict |
| `wmtrace dispute setup --n 64 --keys epoch` | No stdin. Run once per shape with a trusted `wmprove` on PATH |
| `wmtrace dispute prove --keys epoch` | `tokens`, decimal-string `sk` and `blind` |
| `wmtrace dispute verify --keys epoch` | Independently obtained `tokens`, `commitment` and a `bundle` from the prover |

## Reproduce with new inference

From an isolated checkout on Katana, set `HUB` to an offline Hugging Face cache and `VENV` to an environment with Torch and Transformers. Supply the compiled Linux executable at the repository root. Run in a new private working directory each time. The example scripts use exclusive creation to protect previous outputs.

~~~sh
(cd proof && GOOS=linux GOARCH=amd64 CGO_ENABLED=0 go build -o ../wmprove-linux .)
a=$(qsub -q csegpu2 -v MODEL=Qwen2.5-0.5B,VENV="$VENV",HUB="$HUB" examples/qwen/provenance.pbs)
b=$(qsub -q csegpu2 -v MODEL=Qwen3-1.7B-Base,VENV="$VENV",HUB="$HUB" examples/qwen/provenance.pbs)
qsub -q cse12 -W depend=afterok:$a:$b examples/qwen/prove.pbs
~~~

The resulting public archives contain agent records, tokens and proofs. The synthetic fixture keys are deliberately public. Preserve private openings and proving files separately. Fresh keys and proofs vary. The package pins the original public artifacts so accidental replacement fails closed.

## Primary sources

The implementations follow [Gao, Li et al., TRACE](https://arxiv.org/abs/2607.08400), [Zeng, Gao, Li et al., TrajMark](https://arxiv.org/abs/2609.10416) and [Li, Zheng, Gao et al., ZK-Bind](https://arxiv.org/abs/2612.28856). The profiles use independent wire formats, a bounded coding environment and a CPU reference prover. They do not claim bit compatibility with unpublished artifacts, replication of full benchmark tables or the throughput of the vectorized GPU kernel.
