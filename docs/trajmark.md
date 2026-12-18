# TrajMark · Who owns the batch? Where did the record change?

A researcher receives 24 public coding-agent logs. A deployment label can survive a change to one logged edit. Can a verifier recover the label **and** point to the affected part of that log?

[Zeng, Gao, Li, Feng and Jiang, TrajMark](https://arxiv.org/abs/2609.10416) give these questions separate answers. The owner decoder pools sparse signals across a predeclared batch. Integrity replay examines one sequence at a time. This implementation follows the [reference algorithms in §§3–5 and Appendix D](https://arxiv.org/pdf/2609.10416) with an independent wmtrace adapter and wire format. The SWE-agent, OpenHands and OpenDev experiments in Appendix E use different native adapters.

## Run a paired experiment

From the repository root after `pip install -e .`, run this offline example. It uses an explicitly uniform policy and an executable offset-repair task. The policy chooses a tool, the wrapper dispatches the actual call, and its result enters the next prompt. The fixed public key is for reproducible demonstrations.

```python
from copy import deepcopy
from wmtrace.fixture import TASKS, READ_KEY, episode
from wmtrace.trajmark import attribute, compare, verify

def uniform(prompt, actions):
    return {action: 1 / len(actions) for action in actions}

batch = [episode(i, "traj", uniform)["events"] for i in range(len(TASKS))]
owner = attribute(batch, READ_KEY, claim=63)
print(owner["decision"], owner["retained"], owner["rank"], owner["distance"])
print(attribute(batch, READ_KEY, claim=7)["decision"])

clean = batch[0]
print(verify(clean, READ_KEY)["decision"])
edited = deepcopy(clean)
site = next(i for i, a in enumerate(edited) if a["class"] == "GENERATE_FIX")
edited[site]["target"] = "return x + 999"
report = compare(clean, edited, READ_KEY)
cover = next((r for r in report["regions"] if r["start"] <= site <= r["end"]), None)
print(report["detected"], cover)
print(attribute([edited, *batch[1:]], READ_KEY, claim=63)["decision"])
```

This example distinguishes a new alarm from one that already existed on the clean run. A new alarm can occur outside the modified site. `compare` matches each role and ordinal to the paired-clean replay, subtracts baseline issues, then returns regions in order of increasing width. The site annotation is used only after both replays. Count a localization miss when no mapped region covers an eligible site. In insertion or deletion studies, declare how edit boundaries map to original positions before scoring.

## Connect a live agent

Use one `TrajMark(key, owner=63, rate=0.30, integrity=True, seal_target="README.md")` per trajectory. Send its `step` method a structured proposal and an executor. Call `finish` once, including on controlled early termination. The callback runs each modified request **before the next decision**, including additional seal reads. A replay of a previously collected unmarked run cannot recover the actions an agent would have chosen under the new observations.

```python
from wmtrace.trajmark import TrajMark

def run_agent(agent, environment, key, owner):
    session = TrajMark(key, owner)
    def execute(request):
        status, observation = environment.dispatch(request)
        agent.observe(request, status, observation)
        return status

    for proposal in agent.proposals():
        session.step(proposal, execute)
    session.finish(execute)
    return session.events
```

The caller supplies the agent and the dispatcher. The dispatcher must execute every supported READ subtype as a read-only operation, enforce repository boundaries, validate regular-file targets, and enforce the task's normal permissions. Pass a repository-relative path as `target` for file reads. Use null for an absent target or a directory-only inspection. Extra arguments such as line numbers reach the callback. The release omits these arguments, raw results, private action origins and keys. Check visible paths and arguments for sensitive information before sharing.

| Public action class | Q6 pair in bit order | Additional Q12 symbols |
|---|---|---|
| `EXPLORE` | `dir`, `meta` | `tree`, `files` |
| `SEARCH` | `content`, `name` | `symbol`, `import` |
| `LOCATE` | `range`, `whole` | `head`, `tail` |

A proposal has a string `class`, a `subtype` for READs, and an optional `target`. Critical classes are `GENERATE_FIX`, `REFACTOR`, `RUN_TESTS` and `REPRODUCE`. Other classes act as noncritical events. Each execution returns `success`, `failed` or `unknown`. Convert recoverable tool failures to public statuses in the dispatcher. An exception interrupts the session. Its partial record should be preserved as incomplete.

| Experiment | Constructor arguments | Verification |
|---|---|---|
| Both channels | `owner=63` | `attribute(batch, key, 63)` and `verify(events, key)` |
| Owner only | `owner=63, integrity=False` | `attribute(batch, key, 63, integrity=False)` |
| Integrity only | `owner=None` | `verify(events, key)` |
| Unmarked control | `owner=None, integrity=False` | Run independently under the same task, agent and randomness |

Use the same selection rate during generation and attribution. Compare against a predeclared different claim and independent wrong keys. Measure action count, downstream task success and error rates alongside detection. The fixture uses task-specific literal targets for tests and patch choices. It exercises the protocol on constrained calls with a small tool vocabulary. General coding-system performance needs its own evaluation.

## Interpret owner evidence

1. Replay excludes all seal roles. The first eligible READ per normalized basename per trajectory uses a keyed selection draw. Selected reads keep their family and original target. Their visible Q6 variant encodes one masked binary equation in the six deployment bits.
2. Majority voting pools copies of each filename slot. Ties erase the slot. Repeated coefficient vectors on distinct basenames remain separate rows. A loop over one file contributes at most one vote per trajectory.
3. `scores` counts satisfied equations for each of the 64 candidates, indexed by integer label. Rank six, a unique winner and a winning score `z ≥ threshold` are all required. The default threshold of 3.09 requires at least ten retained slots even with perfect agreement. An eligible winner yields `ACCEPT` or `REJECT` according to the prior claim. A failed gate yields `ABSTAIN` and a null owner.

For U retained slots and H agreements the descriptive score is (2H − U)/√U. `claim_z` uses the registered claim. `z` uses the best score. Both display zero on empty input. `distance` is the minimum Hamming weight of Av over nonzero six-bit v. Fewer than half this many erroneous retained slots guarantee unique decoding. The separate evidence gate still applies.

`fixed_claim_bound` evaluates the upper binomial tail at ⌈(U + threshold × √U)/2⌉ for U fair bits. It bounds false acceptance of **one fixed claim** under the paper's independent wrong-key and idealized mask assumptions. Searching over claims, tuning the threshold or choosing a batch after inspecting key-dependent evidence invalidates this interpretation. `capacity(96, rate=0.30)` computes the frozen-pool full-rank and clean-acceptance probabilities by the Appendix A recurrence. A live agent can change which files it reads in response to earlier rewrites, so measure live performance separately.

## Read an integrity report

`verify` reconstructs the complete seal schedule from public records. A transition into a critical run closes one ordinary segment. Later consecutive critical calls enter the following buffer. Every second ordinary seal triggers a group seal. The terminal seal closes the suffix even when empty. With m ordinary seals the wrapper adds m + ⌊m/2⌋ + 1 calls.

Each role has a one-based ordinal and a zero-based inclusive interval from `start` to `end`, including its seal. `index` identifies the expected record. A missing role has index equal to the stream length. Ordinary alarms concern one segment. A group covers two adjacent segments. A terminal alarm can reflect a suffix change or an earlier inconsistency in the accumulated history. A missing, malformed, failed, unknown or trailing carrier also raises an alarm. The state advances on attempted roles, including failures. A deleted seal can shift later assignments.

The integrity payload contains the histogram of twelve READ variants and the ordered sequence of critical ordinals, classes and normalized targets. The full ordinary digests feed the pair and terminal checks. An edit can collide modulo 12 at one level and become visible higher up. The test suite includes such a fixed collision. The projection omits exploratory filenames, READ order within a segment, seal targets, natural outcomes and observation text. Edits preserving the public projection can replay cleanly. Failure, an incorrect key or a mismatched configuration can also explain alarms.

## Wire profile and trust boundary

- `wmtrace.trajmark/1` serializes `class`, `subtype`, `target`, `status` and a visible `header: "finish"` on the terminal call only. Preserve that marker when exporting. It supplies a public termination boundary and allows trailing-record checks. It is unauthenticated. Replay ignores auxiliary labels and diagnostics.
- Both slash styles delimit paths. Basenames use lowercase followed by Unicode NFC. A missing target, an absolute path, parent traversal or directory suffix gives a null slot. Verification uses public syntax and never checks a local filesystem.
- Each encoded field starts with one ASCII type byte followed by its eight-byte big-endian payload length. Tags `n/i/s/b/l` encode empty null, decimal integer, UTF-8, raw bytes and concatenated encoded sequence members. HMAC-SHA-256 takes the encoded sequence of profile, domain and fields. Text keys use UTF-8. Use independent high-entropy secret keys in actual deployments.
- Selection uses the first 64 big-endian bits. The row uses the low six bits of `owner-row` on basename and a zero-based counter, retrying zero. Mask and orientation use the low bit of `owner-mask` and `owner-orient`. Orientation includes the family before the basename.
- The Q12 inventory follows the table in row order, pair first within each row. Equations 13–18 use one-based ordinary and group ordinals, a zero-based critical index, `GENESIS` for an absent predecessor and SHA-256 of the encoded seal history for terminal closure. Replay carries forward observed symbols and the sentinels `INVALID` or `MISSING`. These serialization choices define the wmtrace profile. Byte compatibility with the paper's evaluated adapters is unverified.

Keep expected subtypes, candidate scores and localized reports inside the trusted verifier. A symmetric-key holder can create marks for any label. The protocol has no public proof of identity, execution freshness, or binding to a particular commit or final patch. The paper's single-edit collision bounds require fresh inputs and fixed, role-preserving changes. Repeated adaptive queries and arbitrary splices fall outside those assumptions.

Run `python -m unittest discover -s tests -p test_trajmark.py` for frozen wire vectors, all 64 labels, edited logs, baseline failures, controls and capacity checks.

The [paired agent audit](paired-agents.md) measures how changed tool histories affect later choices under shared random draws.
