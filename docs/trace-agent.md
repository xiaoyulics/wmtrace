# TRACE for visible agent trajectories

How much evidence survives if someone changes the logged actions but preserves the number of tool results? A TRACE run answers twice. The selection channel scores **which action won**. The tally channel scores **how many observations followed that decision**. An edited log can disagree with the first while matching every target in the second.

This is a standard-library Python implementation of [Gao, Li et al., TRACE, Algorithms 1 and 2](https://arxiv.org/pdf/2607.08400#page=27). The serialization, redundant record and conversion from pseudorandom bits below define the wmtrace profile. Interoperability with a separate implementation has not been established.

## Follow a decision from execution to verification

The following small example is self-contained. Replace the weights at each step with the current model's distribution over available nonterminal actions and replace the observation with the single real tool result. Select again **after** the environment advances.

```python
from wmtrace.dual import DualTrace, delete, records, rewrite

# Public test vector. Use two independent secrets.token_bytes(32) keys in private studies.
trace = DualTrace(b"example selection", b"example tally")
qid = "q.β"
groups, effective = [], []
for i in range(6):
    weights = {"A": 4, "B": 1, "C": 2}
    choice = trace.select(weights, groups[-1] if groups else None)
    observation = "obs"  # In an agent, call env.step(choice) once.
    groups.append(trace.group(qid, i, choice, observation, admissible=True))
    effective.append(len(weights) >= 2)  # All decisions here are nonterminal.

# The verifier joins a visible log with its own qid and effectiveness mask.
run = {"qid": qid, "records": records(groups), "effective": effective}
result = trace.detect([run], alpha=0.01)
assert result["selection"]["n"] == 5
assert result["tally"]["p"] == 1 / 64
assert result["p"] == 1 / 32 and not result["reject"]
changed = rewrite(run, {1: "A"})
assert trace.detect([changed])["tally"] == result["tally"]
print(trace.detect([delete(changed, rate=0.25, seed=17)], details=False))
```

With six decisions and six tally hits the joint test still does not cross 1%. The final decision repeats a selection point, leaving only five distinct selection scores. Inspect `result["rows"]` privately to see what each channel retained.

## Adapter contract

- Use a nonempty string `qid` fixed by the verifier for each task instance. Positions start at zero in Python and include ineligible groups. For every recorded decision, retain an independent Boolean mask entry from the executed stream. Mark it effective only when there are at least two available behaviors and the executed selection is nonterminal. Preserve intervening groups. Removing a forced step changes the next window and all subsequent positions.
- `select(weights, previous)` accepts a nonempty mapping from canonical action strings to finite nonnegative weights. The race compares `log(-log(r)) - log(weight)`. A common weight scale cancels. Zero weights sit out the race unless all are zero, when the policy falls back to uniform. Ties use string order. For an unmarked baseline pass `selection=False, rng=random.Random(seed)` and reuse that generator across the run.
- `group(qid, index, action, observation)` appends an exact copy of the primary observation when the keyed target is two and the log permits augmentation. Send **only the primary result** to the agent. No redundant tool call occurs. If a copy would change the environment, context, costs of execution or logging semantics, set `admissible=False`. Such groups remain in the pool. Set `tally=False` for the tally ablation. Record admissibility and channel settings in the study manifest. Neither supplies evidence to detection.
- `records(groups)` emits objects with string `content` and `role` equal to `dec` or `obs`. `regroup(records)` uses only those tags to find boundaries. A decision can have zero observations after deletion. Alternatively supply `groups` instead of `records` using `{"action": "...", "observations": ["..."]}`. Ignore claimed indices, scores, flags and counts in individual records. Authenticating the task identifier, decision boundaries and executed action stream remains the verifier's responsibility. Mask length catches a change in decision count but cannot detect every substitution.
- `rewrite(run, replacements)` changes action strings at specified positions while preserving roles. Supply plausible substitutes from your own model for an informed rewrite. `delete(run, rate, seed)` independently drops observations and retains all decision records. Both return new grouped inputs. These operators isolate log edits from changes to the executed trajectory.

## Reproducible key schedule

For a coupled window, associate each surviving observation with the group's action identity. A logged copy repeats that identity. Encode the previous list as compact UTF-8 JSON without ASCII escaping. A missing predecessor is JSON `null`, an erased group is `[]`. With `coupled=False` both sides use only the previous decision identity, as in [Appendix E](https://arxiv.org/pdf/2607.08400#page=36).

1. Derive the selection HMAC key with SHA-512 of the encoded window concatenated with the first key's raw bytes. The message is the candidate's UTF-8 identity. No position or task ID enters this channel.
2. Derive the tally HMAC key with SHA-512 of the second key. The message is SHA-512 of compact UTF-8 JSON `[qid, index + 1]`. The target is one below 0.5 and two otherwise.
3. Each draw uses HMAC-SHA512. Interpret the first 52 bits as an unsigned big-endian integer and map it to the midpoint of its bin on the unit interval. This keeps every logarithm finite.

Conditional on fresh independent ideal draws, the race reproduces the normalized action probabilities. Repeating a previous window and action reuses the same draw. Determinism on repeated points matters for short, repetitive action vocabularies. Deduplicating scores cannot restore randomness during execution.

## Interpret a pooled result

Call `detect` once on a prespecified batch under one key pair. Among eligible decisions the first occurrence of each evaluation point wins, independently for each channel. Selection deduplicates on (previous identity sequence, observed action) across tasks. Tally deduplicates on (task ID, position). Thus the two sample sizes can differ. The verifier reads only the selected action's draw.

| Channel | Statistic | Upper tail under the ideal null |
| --- | --- | --- |
| Selection | Sum of −log(1 − r) for retained observed actions | Gamma with shape n and scale 1 |
| Tally | Number of retained observation counts equal to their targets | Binomial with n trials and probability ½ |

The reported `z` values standardize these statistics for display. The test uses the two finite-sample tails directly. The merged p-value is the smaller tail doubled and capped at one. Reject at or below the prespecified `alpha`. An empty channel returns p = 1 and z = null. For tiny tails inspect the natural logarithm `log_p` because floating point p may underflow. Counts outside one and two always miss, making the tally reference conservative.

The null assumes the log, eligibility, pooling and edits are independent of both secret keys and distinct evaluation points act as independent draws. No correction covers searching across many batches, attacks, thresholds or keys. Public test vectors demonstrate arithmetic only. Detailed rows expose keyed targets and scores. Keep them inside the trusted verifier and avoid offering repeated adaptive queries. A positive result is statistical evidence under these assumptions. It provides no independent proof of the executed actions, ownership or model identity.
