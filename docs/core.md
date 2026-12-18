# Elsewhen Core

**Can two agents make the same five decisions in a row while the effect of a detour is still present?**

A courier has six blocks east and six north to travel. At each intersection it picks the faster feasible direction using the same random traffic for each step in both runs. Force a single detour at index 2 and let the policy take over again.

```python
import json
from elsewhen.core import routing_example, routing_step, verify_pair

run = routing_example(seed=42, horizon=12)
pair = run.fork(at=2, intervention="detour")
record = json.loads(json.dumps(pair.to_dict()))

print("A", *pair.a)
print("B", *pair.b)
print(pair.summary)
assert verify_pair(record, routing_step)["replayed"]
```

| Zero-based index | 0–1 | 2 | 3–7 | 8 | 9–11 |
|---|---|---|---|---|---|
| A | east × 2 | north | north × 5 | east | east × 3 |
| B | east × 2 | east | north × 5 | north | east × 3 |
| Same position **after** step? | Yes | No | No | Yes | Yes |

The routes disagree twice. Between those decisions the courier takes the same actions from different positions. At index 8 it takes different actions and arrives at the same position. A position match and an action match have different meanings. The final mismatch occurs six steps after the detour, with just one mismatch outside the intervention window.

## Bring a deterministic environment

The following queue receives the same arrival in each arm. Add a second server for two ticks and compare the resulting backlog.

```python
from elsewhen.core import Experiment, verify_pair

def queue(backlog, i, draws, intervention):
    arrivals = 2 if draws.uniform("arrivals") < 0.65 else 0
    capacity = 1 if intervention is None else intervention["capacity"]
    remaining = max(0, backlog + arrivals - capacity)
    return remaining, {"waiting": remaining}

run = Experiment(start=3, step=queue, seed=17, horizon=20).run()
pair = run.fork(at=4, intervention={"capacity": 2}, duration=2)
assert run.state_at(4) == pair.a[3]["waiting"]
assert verify_pair(pair.to_dict(), queue)["replayed"]
```

- Use Python 3.9+ and the standard library. From a checkout, set `PYTHONPATH=src` to run these snippets without installing the package.
- `step(state, index, draws, intervention)` returns `(next_state, observable)`. Store every dependency that can change between steps in the state. Avoid global randomness, external side effects and hidden mutable memory. Core snapshots JSON at each boundary, so mutating the supplied state in place is safe.
- Use ordinary JSON values with string keys, finite numbers and valid UTF-8. A seed is an integer in `[0, 2**53)`. A horizon is a positive integer. To represent early termination, return a stable terminal state and a designated terminal observable through the remaining steps.
- `run.state_at(i)` copies the state immediately before step `i`. Index `horizon` returns the final state. `run.fork` shares the recorded prefix, then calls the transition exactly `horizon - at` times. Each fork starts from the baseline.
- B receives a fresh copy of the intervention on `[at, at + duration)`. Elsewhere both lanes receive `None`. A null intervention serves as a placebo. Exposure records the schedule even when the action is infeasible or unchanged. After exposure, B continues from **its own** state.
- `a_end, b_end = pair.final_states` gives detached copies of both final states for outcome metrics. Only their digests travel in the record. The [pilot simulations](pilots.md) use this to measure answer correctness and budget allocation.

## Coupling

Choose labels for quantities that should share exogenous noise across arms. For example, `"arrivals"` and `"service"` identify different quantities. Calling a label twice during one step returns the same number. Use distinct labels when two separate draws are intended. Adding another label, skipping a draw, or changing call order leaves every other address unchanged.

For `elsewhen.draw/1`, encode `["elsewhen.draw/1", seed, absolute_index, label]` as compact UTF-8 JSON, take the first 53 bits of SHA-256 in big-endian order and divide by `2**53`. The result lies in `[0, 1)`. A check vector is `Draws(42, 0).uniform("east") == 0.46008348403055055`.

The coupling is a modeling choice. The courier shares traffic by elapsed step and direction. A simulation where traffic belongs to a specific intersection would encode that location in the label as well.

## Evidence and replay

`pair.to_dict()` returns a detached `elsewhen.pair/1` record. It includes the start, seed, horizon, intervention window, intervention, draw scheme, steps, summary and SHA-256. Each step has an absolute index, exposure flag, observations `a` and `b`, a `different` flag, per-arm draw maps and SHA-256 digests of both **post-step** states. Start, observations and interventions are readable in the record. Review their contents before sharing.

| Summary field | Meaning |
|---|---|
| `paired`, `exposed` | Number of paired steps and scheduled intervention steps |
| `changed`, `post_exposure_changed` | Total observation mismatches and the subset after exposure |
| `first`, `last`, `last_lag` | Absolute indices of first and last mismatch, and `last - at`. All are null for identical observations |
| `reappeared`, `first_reappearance` | Whether a mismatch follows a gap of matching steps after an earlier mismatch, and the first such index or null |

These are finite-horizon measurements. A final match gives no general guarantee about future observations. A single pair describes one realization under the chosen coupling.

Core compares observations byte-for-byte after JSON serialization. Python's `json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")` specifies the representation used for equality and hashing. Object key order is immaterial. `true`, `1`, and `1.0` remain distinct. Preserve numeric types when moving records across languages. The record digest excludes its own `sha256` field.

`verify_pair(record)` checks the digest, structure, draw addresses, schedule, internal consistency and measurements. A digest alone cannot authenticate the producer. Supply a trusted local transition to `verify_pair(record, step)` to rerun both trajectories and check the full record. A mismatch raises `ValueError`. Archive the transition code and its dependencies alongside the record. The file contains data and never selects executable code.
