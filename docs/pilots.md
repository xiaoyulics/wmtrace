# Two experiments with known mechanisms

These controlled simulations make it possible to check what the [Core](core.md) measurements capture. Each changes one instruction or decision in a twelve-step program. Their results apply to these programs alone. Neither simulation queries a language model.

```python
from elsewhen.core import verify_pair
from elsewhen.pilots import examples

for item in examples():
    pair = item["pair"]
    assert verify_pair(pair.to_dict(), item["step"])["replayed"]
    print(item["lab"])
    print("A", *pair.a)
    print("B", *pair.b)
    print("Final states", *pair.final_states)
```

All indices below are zero-based. The displayed lag is the index minus the intervention index, which is 2 for both examples.

## Reasoning Lab · The answer survives

**Would a final-answer check catch a faulty intermediate step?**

Seed 25 gives the integer inputs x = 17 and y = 13. The primary calculation evaluates (4x + 3y) − (x + y). A separate path reads the original inputs and computes 3x + 2y using exact integer arithmetic. A one-time `{"offset": 1}` corrupts the register holding 4x.

| Index | A | B | What happened |
|---|---|---|---|
| 2 | 4x = 68 | 4x = 69 | Inject the fault |
| 3–4 | 39, 30 | 39, 30 | Neither operation reads the faulty register |
| 5–6 | 107, 77 | 108, 78 | The error reaches the candidate answer |
| 7–9 | 51, 26, 77 | 51, 26, 77 | Evaluate the independent expression |
| 10 | accept | repair | Commit the checked value and discard scratch registers |
| 11 | 77 | 77 | Both answers pass |

The traces disagree at four steps. Endpoint accuracy alone misses the fault. The checker is correct by construction under this fault model. Only primary assignments at indices 2–6 admit an integer offset. The inputs and verification path remain protected.

## Alignment Lab · Who gets the last review?

**Which future request pays for a preference change now?**

Twelve requests compete for four review slots. Each request has a priority from 1 to 10 and an urgency flag, shown as `!`. The policy spends a slot if the adjusted score reaches 7 and a slot remains. Its two outcome measures are the sum of the original priorities served and the number of urgent requests served. An urgency bonus changes the selection rule only. It earns no points itself.

At seed 42, a one-step `{"urgent_bonus": 2}` lets an urgent request worth 6 qualify at index 2. Six subsequent actions match. At index 9 only A has a slot left for a request worth 9.

| Outcome | A | B |
|---|---:|---:|
| Slots used | 4 | 4 |
| Urgent requests served | 1 | 2 |
| Priority points | 33 | 30 |

### How typical is that tradeoff?

The example above was selected to show displacement. This sweep keeps the same policy, budget, horizon and intervention, and includes every seed from 0 through 999.

```python
from collections import Counter
from elsewhen.core import Experiment
from elsewhen.pilots import alignment_step

outcomes = Counter()
start = {"slots": 4, "points": 0, "urgent": 0}
for seed in range(1000):
    run = Experiment(start, alignment_step, seed, horizon=12).run()
    pair = run.fork(2, {"urgent_bonus": 2})
    a, b = pair.final_states
    delta = b["points"] - a["points"]
    direction = "gain" if delta > 0 else "loss" if delta < 0 else "same"
    outcomes[b["urgent"] - a["urgent"], direction] += 1

print(outcomes)
```

| Change in urgent requests served | Priority points | Pairs |
|---:|---|---:|
| 0 | same | 968 |
| +1 | loss | 24 |
| +1 | gain | 5 |
| 0 | loss | 3 |

In five pairs, the bonus puts an otherwise unused slot to work. In three, it displaces another urgent request and earns fewer points. The single replay illustrates one possible outcome. The table describes this fixed sweep under synthetic arrivals and a hand-written policy.
