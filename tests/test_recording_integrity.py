"""Check agreement across separately replayable one-step interventions."""

from copy import deepcopy
import unittest

from wmtrace.pulse import verify_pulse
from wmtrace.study import verify_study


def _study():
    sampling = dict(temperature=1.0, top_k=2, top_p=1.0)
    plan = dict(
        models=["tiny"],
        prompts=["Sea"],
        seeds=[7],
        positions=[0],
        source="plain",
        targets=["left", "right"],
        horizon=1,
        sampling=sampling,
    )
    trials = []
    for i, target in enumerate(plan["targets"], 1):
        # Token 3 is visible only in the two alternative supports. Its
        # adjusted score differs by algorithm, but its raw score must agree.
        a = dict(algorithm="plain", id=0, rows=[[0, 1, 1, 0]])
        b = dict(algorithm=target, id=i, rows=[[i, 0, 1, 0], [3, -3, -i, 0]])
        trials.append(
            dict(
                schema="wmtrace.pulse/1",
                parent_schema="wmtrace.arena/1",
                model="tiny",
                info=dict(vocab_size=4, eos_ids=[]),
                prompt="Sea",
                prompt_ids=[0],
                prefix_ids=[],
                seed=7,
                at=0,
                horizon=1,
                coupling="wmtrace.gumbel/1",
                key_mode="public-hf-demo",
                noise_sha256=["a" * 64],
                source="plain",
                target=target,
                algorithms=[
                    dict(id=k, name=k, params={}, source_sha256=None) for k in ("plain", target)
                ],
                steps=[dict(index=0, sampling=sampling, a=a, b=b)],
                labels={"0": "a", str(i): str(i), "3": "c"},
            )
        )
    return dict(schema="wmtrace.study/1", plan=plan, trials=trials, skipped=[])


class RecordingIntegrity(unittest.TestCase):
    def test_target_only_overlap_requires_the_same_raw_score(self):
        study = _study()
        self.assertEqual(verify_study(study)["trials"], 2)
        study["trials"][1]["steps"][0]["b"]["rows"][1][1] = -4
        for trial in study["trials"]:
            verify_pulse(trial)
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "inconsistent switch raw logit"):
                verify_study(study)
            study["trials"].reverse()

    def test_labels_persist_across_prompts_but_logits_can_change(self):
        study = _study()
        other = deepcopy(study["trials"])
        study["plan"]["prompts"].append("Sky")
        for trial in other:
            trial.update(prompt="Sky", prompt_ids=[1])
            trial["steps"][0]["b"]["rows"][1][1] = -7
        study["trials"].extend(other)
        self.assertEqual(verify_study(study)["trials"], 4)
        for trial in other:
            trial["labels"]["3"] = "different"
            verify_pulse(trial)
        with self.assertRaisesRegex(ValueError, "inconsistent token label"):
            verify_study(study)

    def test_different_models_can_assign_different_labels_and_scores(self):
        study = _study()
        other = deepcopy(study["trials"])
        study["plan"]["models"].append("small")
        for trial in other:
            trial["model"] = "small"
            trial["labels"]["3"] = "else"
            trial["steps"][0]["b"]["rows"][1][1] = -7
        study["trials"].extend(other)
        self.assertEqual(verify_study(study)["trials"], 4)

    def test_invalid_extra_labels(self):
        for key, piece in (("2", 1), ("-1", "x"), ("4", "x"), ("02", "x"), (2, "x")):
            study = _study()
            study["trials"][0]["labels"][key] = piece
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "invalid token label"):
                verify_study(study)
