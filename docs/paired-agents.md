# When a watermark changes the next choice

Each model in the provenance study has five independently executed runs on each of 24 small coding tasks. The [fixture](../src/wmtrace/fixture.py) follows the same seven stages per task. Four file inspections surround an initial test, then a patch choice and final test close the episode. The two tests are forced. In the other five stages, the policy scores the available tools under the history it actually saw.

```python
from wmtrace.provenance import load_provenance
from wmtrace.paired_agents import paired_agents

for model in load_provenance()["models"]:
    report = paired_agents(model)
    print(model["model"], report["tally"], report["passed"])
    print(report["traj"]["stages"])
    for case in report["cases"]:
        if case["patch_changed"]:
            print(case["qid"], case["tv"][5], case["plain_passed"], case["traj_passed"])
```

The report also lives under `model["paired"]`. Replay joins by task ID, validates the five executed logs against the stored distributions and replays the fixture seed. It cannot independently establish how the model produced those distributions.

## Which comparisons share randomness?

**Plain, TRACE tally-only and TrajMark** use the same seeded draw per positive-weight menu action in sorted order. The audit rejects mismatched positive supports that would shift later random draws. The tally channel can add duplicate observations to the public record. The live agent receives each real observation once. The tally report checks exact agreement with plain on actions including status, one observation per action, and recorded weights. It separately counts extra visible copies.

**TRACE selection-only and dual** use keyed exponential races. Dual also allows prior log multiplicity to affect later keyed draws. `passed` lists final-test outcomes for every arm. Shared-draw comparisons exclude these two conditions.

## Which observations preceded a changed proposal?

- `first_q6` locates the first actual change between a TrajMark proposal and its executed READ. A keyed choice that already matches the proposal leaves no visible change. `first_q12` locates the first inserted seal. Both use zero-based positions in the TrajMark public event log.
- `q6_stages`, `first_change`, `changed` and `tv` use zero-based **natural decision stages** after separating seals. A changed proposal compares plain with the TrajMark agent proposal before the current wrapper step. This separates a new policy choice from a direct rewrite.
- Total variation equals half the sum of absolute differences between the normalized action probabilities on the two visited histories. `mean_tv` averages the 120 free choices per model. The two forced test stages remain in the per-stage table. The exposure groups count free choices according to the Q6 changes and Q12 calls strictly **before** the proposal.
- `patch_changed` counts different patch choices. `gained` counts tasks whose final test switched from failing to passing. `lost` counts the reverse. Distinct patches can fail the same tests.

Exposure groups are selected by the realized history. A later distribution shift may include feedback from many earlier choices. Estimating the causal contribution of one particular seal would require an additional controlled branch at that call. The tasks share a template, and the study uses one seed per task. Treat counts and distances as descriptions of this finite panel.
