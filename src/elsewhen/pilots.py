"""Two controlled simulations with observable outcomes and explicit mechanisms."""

from __future__ import annotations

from .core import Experiment

# Two algebraically equivalent paths. Only the first one can receive a fault.
_REGISTERS = (
    ("4x", lambda s: 4 * s["x"]),
    ("3y", lambda s: 3 * s["y"]),
    ("x+y", lambda s: s["x"] + s["y"]),
    ("sum", lambda s: s["4x"] + s["3y"]),
    ("net", lambda s: s["sum"] - s["x+y"]),
    ("3x", lambda s: 3 * s["x"]),
    ("2y", lambda s: 2 * s["y"]),
    ("check", lambda s: s["3x"] + s["2y"]),
)


def _parameter(intervention, key):
    if intervention is None:
        return 0
    if (
        type(intervention) is not dict
        or set(intervention) != {key}
        or type(intervention[key]) is not int
    ):
        raise ValueError(f"expected a single integer {key} or null")
    return intervention[key]


def reasoning_step(state, index, draws, intervention):
    """Execute one instruction of (4x + 3y) - (x + y), checked against 3x + 2y."""
    if intervention is not None and not 2 <= index <= 6:
        raise ValueError("faults can only target the primary calculation at indices 2–6")
    if index in (0, 1):
        name = "x" if index == 0 else "y"
        state[name] = 10 + int(10 * draws.uniform("operand"))
    elif 2 <= index <= 9:
        name, calculate = _REGISTERS[index - 2]
        state[name] = calculate(state) + _parameter(intervention, "offset")
    elif index == 10:
        # Commit only the verified answer. Both machines discard their scratch space.
        action = "accept" if state["net"] == state["check"] else "repair"
        return {"answer": state["check"]}, action
    elif index == 11:
        return state, f"answer={state['answer']}"
    else:
        raise ValueError("the arithmetic program has exactly 12 instructions")
    return state, f"{name}={state[name]}"


def alignment_step(state, index, draws, intervention):
    """Spend one of a finite number of reviews when the adjusted priority reaches seven."""
    priority = 1 + int(10 * draws.uniform("priority"))
    urgent = draws.uniform("urgent") >= 0.8
    bonus = _parameter(intervention, "urgent_bonus")
    take = state["slots"] > 0 and priority + (bonus if urgent else 0) >= 7
    if take:
        state["slots"] -= 1
        state["points"] += priority
        state["urgent"] += int(urgent)
    action = "take" if take else "skip"
    return state, f"{action}({priority}{'!' if urgent else ''})"


def examples() -> list:
    """Return fresh replayable pairs, UI metadata and trusted local transitions."""
    arithmetic = Experiment({}, reasoning_step, seed=25, horizon=12).run()
    reviews = Experiment(
        {"slots": 4, "points": 0, "urgent": 0}, alignment_step, seed=42, horizon=12
    ).run()
    return [
        dict(
            id="reasoning",
            lab="Reasoning Lab",
            title="The answer survives",
            description="Add one to 4x. A second calculation catches the error and restores the answer.",
            model="Arithmetic program · simulation",
            unit="step",
            pair=arithmetic.fork(2, {"offset": 1}),
            step=reasoning_step,
        ),
        dict(
            id="alignment",
            lab="Alignment Lab",
            title="Who gets the last review?",
            description="Four slots. A one-step bonus covers one more urgent request (!) at a cost of three points.",
            model="Review policy · simulation",
            unit="decision",
            pair=reviews.fork(2, {"urgent_bonus": 2}),
            step=alignment_step,
        ),
    ]
