"""The public Arena request fixes the inner race and leaves no second draw."""

from importlib.util import find_spec
import math
import unittest

from wmtrace import Arena, Step, builtins, load_plugin, verify_arena, verify_pulse, zkbind
from wmtrace.algorithms import describe, transform
from wmtrace.bind_demo import PublicZKBind, demo


class PublicRequest(unittest.TestCase):
    def test_opt_in_metadata_and_exact_nonce(self):
        self.assertIs(load_plugin("wmtrace.bind_demo:demo"), demo)
        self.assertNotIn(demo, builtins().values())
        params = describe(demo)["params"]
        self.assertIs(params["public_only"], True)
        self.assertEqual(params["coupling"], "fixed_request")
        self.assertEqual((params["slot"], params["nonce"]), (45, "9003"))
        request = PublicZKBind(nonce=2**64 - 1)
        self.assertEqual(describe(request)["params"]["nonce"], str(2**64 - 1))

    def test_invalid_settings(self):
        for opts in (
            {"slot": True},
            {"slot": 64},
            {"nonce": -1},
            {"nonce": 2**64},
            {"temperature": 0},
            {"top_k": 0},
        ):
            with self.assertRaises(ValueError):
                PublicZKBind(**opts)


@unittest.skipUnless(find_spec("torch"), "optional inference dependency")
class RequestReplay(unittest.TestCase):
    def test_direct_sampler_agreement_and_singleton_support(self):
        import torch

        raw = torch.tensor([4, -math.inf, 4, 3.8, 3.8, 3.8, 3.5], dtype=torch.float64)
        original = raw.clone()
        plugin = PublicZKBind(slot=62, nonce=12, temperature=0.7, top_k=4)
        for key in (13, 100, 2**64 - 1):
            for generated in ((), (9, 4)):
                step = Step(len(generated), (7,), generated, key, "test")
                expected = zkbind.sample(
                    range(7), (raw / 0.7).tolist(), step.prefix_ids[-1], key, 62, 12, top_k=4
                )
                out = transform(plugin, step, raw)
                self.assertEqual(torch.isfinite(out).nonzero().tolist(), [[expected]])
                self.assertEqual(float(out[expected]), 0.0)
                self.assertTrue(torch.equal(original, raw))
        with self.assertRaisesRegex(ValueError, "preceding token"):
            transform(demo, Step(0, (), (), 13, "test"), raw)

    def test_outer_noise_and_filters_do_not_redraw_the_request(self):
        import torch

        class Toy:
            info = {"model": "toy"}
            vocab_size = 16
            eos_ids = set()
            context_limit = 32

            def encode(self, prompt):
                return [1]

            def start(self, ids):
                pass

            def logits(self, ids):
                return torch.arange(16).float().roll(ids[-1]) / 8

            def piece(self, token):
                return str(token)

            def decode(self, ids):
                return " ".join(map(str, ids))

        lab = Arena({"toy": Toy}).register("bind", demo)
        reports = []
        for seed, k, p, temp in ((20, 16, 1, 1), (321, 1, 0.5, 0.3)):
            report = lab.compare(
                "prompt",
                steps=5,
                seed=seed,
                algorithms=["plain", "bind"],
                top_k=k,
                top_p=p,
                temperature=temp,
            )
            self.assertTrue(verify_arena(report, check_noise=True)["noise_regenerated"])
            model = report["models"][0]
            for frame in model["frames"]:
                self.assertEqual(len(frame["decisions"][1]["rows"]), 1)
            reports.append(model)
        self.assertNotEqual(reports[0]["noise_sha256"], reports[1]["noise_sha256"])
        self.assertEqual(reports[0]["paths"][1]["ids"], reports[1]["paths"][1]["ids"])
        fork = lab.intervene(report, model="toy", source="plain", target="bind", at=0, horizon=4)
        self.assertTrue(verify_pulse(fork, check_noise=True)["noise_regenerated"])
        self.assertEqual(fork["steps"][0]["b"]["id"], reports[0]["paths"][1]["ids"][0])
        self.assertEqual([s["b"]["algorithm"] for s in fork["steps"]], ["bind"] + ["plain"] * 3)
