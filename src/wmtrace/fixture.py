"""Closed, executable coding tasks. No tool can run arbitrary generated code."""

import random

from .dual import DualTrace
from .trajmark import TrajMark

OWNER = 63
READ_KEY = b"wmtrace/public/fixture/reads/v1"
ARMS = ("dual", "plain", "selection", "tally")
TASKS = (
    "tax fare total balance stock quota credit weight score bonus payout rent "
    "deduct fuel carts miles growth points spend orders stockpile profit rounds cost"
).split()


def trace_key(wrong=False):
    tag = b"control" if wrong else b"fixture"
    return DualTrace(b"wmtrace/public/choices/" + tag, b"wmtrace/public/copies/" + tag)


def action_id(request):
    return " ".join(
        s for s in (request["class"], request.get("subtype"), request.get("target")) if s
    )


class Fixture:
    """A patch selects an integer offset. Tests evaluate the live function at three inputs."""

    def __init__(self, index):
        self.name = TASKS[index]
        self.qid = f"offset-{index:02d}-{self.name}"
        self.offset = index % 9 + 2
        self.current = self.offset + (1, -1, 2)[index % 3]
        self.files = {
            "README.md": f"def {self.name}(x) adds {self.offset} to x.\nfrom app import calculate"
        }
        for i in range(4):
            self.files[f"{self.name}_{i}.py"] = (
                f"from app import calculate\nassert calculate({i}) == {i + self.offset}"
            )
        self.history = [
            f"Debug {self.name}. Current code: def calculate(x): return x + {self.current}."
        ]
        self.observations = []

    def menu(self, stage):
        if stage in (2, 6):
            return [{"class": "RUN_TESTS", "target": self.name}]
        if stage == 5:
            return [
                {"class": "GENERATE_FIX", "target": f"return x + {v}"}
                for v in range(self.offset - 1, self.offset + 2)
            ]
        target = f"{self.name}_{(0, 1, -1, 2, 3)[stage]}.py"
        return [
            {"class": f, "subtype": code, "target": target}
            for f, code in [
                ("LOCATE", "whole"),
                ("LOCATE", "range"),
                ("SEARCH", "content"),
                ("EXPLORE", "meta"),
            ]
        ]

    def execute(self, action):
        family, path, op = action["class"], action["target"], action.get("subtype")
        ok = True
        if family == "RUN_TESTS":
            results = [(x, x + self.current, x + self.offset) for x in (0, 1, 2)]
            ok = all(actual == expected for _, actual, expected in results)
            obs = (
                "3 passed"
                if ok
                else f"3 failed. calculate(0) = {results[0][1]}, expected {results[0][2]}."
            )
        elif family == "GENERATE_FIX":
            self.current = int(path.split()[-1])
            obs = f"Patched calculate(x) to add {self.current}."
        else:
            content = self.files[path]
            lines = content.splitlines()
            listing = sorted(self.files)
            obs = {
                "whole": content,
                "range": lines[1],
                "head": lines[0],
                "tail": lines[-1],
                "name": path,
                "content": next(line for line in lines if "calculate" in line),
                "symbol": "calculate",
                "import": next(s for s in lines if "import" in s),
                "dir": ", ".join(listing),
                "meta": f"{path} ({len(content.encode())} bytes)",
                "tree": "./" + "\n./".join(listing),
                "files": str(listing),
            }[op]
        self.history.append(action_id(action) + " -> " + obs)
        self.observations.append(obs)
        return "success" if ok else "failed"

    def prompt(self, actions):
        return "\n".join(
            self.history
            + ["Choose a tool by number."]
            + [f"{i + 1}. {a}" for i, a in enumerate(actions)]
            + ["Choice:"]
        )


def episode(index, arm, policy):
    env, trace = Fixture(index), trace_key()
    if arm not in (*ARMS, "traj"):
        raise ValueError("unknown fixture arm")
    session = (
        TrajMark(READ_KEY, OWNER) if arm == "traj" else TrajMark(READ_KEY, None, integrity=False)
    )
    rng = random.Random(9100 + index)
    groups, weights, effective, proposals = [], [], [], []
    for stage in range(7):
        actions = {action_id(a): a for a in env.menu(stage)}
        choice = len(actions) > 1
        probs = policy(env.prompt(actions), list(actions)) if choice else {next(iter(actions)): 1.0}
        selected = trace.select(
            probs, groups[-1] if groups else None, selection=arm in ("dual", "selection"), rng=rng
        )
        proposals.append(selected)
        effective.append(choice)
        weights.append(probs)
        session.step(actions[selected], env.execute)
        groups.append(
            trace.group(
                env.qid,
                stage,
                selected,
                env.observations[-1],
                admissible=choice,
                tally=arm in ("dual", "tally"),
            )
        )
    session.finish(env.execute)
    if arm == "traj":
        return dict(
            qid=env.qid,
            events=session.events,
            observations=env.observations,
            proposals=proposals,
            weights=weights,
        )
    return dict(
        qid=env.qid, groups=groups, effective=effective, weights=weights, events=session.events
    )
