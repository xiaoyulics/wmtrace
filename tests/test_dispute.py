"""Check Python policy enforcement and, when installed, real wmprove proofs."""

import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from wmtrace import dispute, zkbind
from wmtrace.poseidon import P

_BINARY = os.environ.get("WMTRACE_WMPROVE") or shutil.which("wmprove")
_POSITIVE = [7, 45, 60, 75, 95, 102, 127]
_NEGATIVE = [7, 46, 56, 76, 88, 103, 113]
_KEY_HASH = hashlib.sha256(b"test-vk").hexdigest()
_PROOF = base64.b64encode(bytes(range(128))).decode()


class DisputePolicy(unittest.TestCase):
    """Subprocess boundary tests. This stub deliberately accepts any proof."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.keys = Path(tmp.name)
        backend = patch.object(subprocess, "run", side_effect=self.backend)
        self.run_cmd = backend.start()
        self.addCleanup(backend.stop)
        self.anchor = dispute.commitment(13, 45)
        self.setup_result = dispute.setup(6, self.keys)
        self.bundle = dispute.prove(iter(_POSITIVE), 13, 45, self.keys)

    def backend(self, argv, *, input, capture_output):
        self.assertTrue(capture_output)
        self.assertEqual(argv, ["wmprove", argv[1], "6", str(self.keys)])
        result = dict(vk_sha256=_KEY_HASH)
        if argv[1] == "setup":
            (self.keys / "6.vk").write_bytes(b"test-vk")
            (self.keys / "6.pk").write_bytes(b"test-pk")
            result.update(n=6, constraints=123)
        elif argv[1] == "prove":
            witness = json.loads(input)
            self.assertEqual(witness["sk"], "13")
            self.assertEqual(witness["blind"], "45")
            self.assertEqual(witness["pairs"], list(map(list, zkbind.windows(_POSITIVE))))
            result.update(n=6, proof=_PROOF, bytes=128, verified=True, secret="redact")
        else:
            self.assertEqual(argv[1], "verify")
            self.assertEqual(
                set(json.loads(input)), {"proof", "commitment", "digest", "threshold", "verdict"}
            )
            result.update(verified=True)
        return subprocess.CompletedProcess(argv, 0, json.dumps(result).encode())

    def test_bundle_is_public_and_verifier_dispatches(self):
        b = self.bundle
        self.assertEqual(
            set(b),
            {
                "n",
                "bytes",
                "commitment",
                "digest",
                "threshold",
                "verdict",
                "proof",
                "verified",
                "vk_sha256",
            },
        )
        self.assertEqual(self.setup_result["constraints"], 123)
        self.assertEqual(b["vk_sha256"], _KEY_HASH)
        self.assertEqual(b["commitment"], self.anchor)
        self.assertEqual(b["digest"], str(zkbind.document_hash(_POSITIVE)))
        self.assertEqual((b["verdict"], b["threshold"]), (1, 1104))
        self.assertTrue(dispute.verify(iter(_POSITIVE), b, self.anchor, self.keys))
        self.assertEqual(self.run_cmd.call_count, 3)
        self.assertFalse(dispute.verify(_POSITIVE, b, "0" + self.anchor, self.keys))
        self.assertFalse(dispute.verify(_POSITIVE, dict(b, commitment=str(P)), str(P), self.keys))

    def test_rejects_untrusted_metadata_before_dispatch(self):
        for k, v in (
            ("bytes", 64),
            ("bytes", 128.0),
            ("threshold", 1103),
            ("threshold", 1104.0),
            ("commitment", self.anchor + "1"),
            ("digest", ""),
            ("n", 5),
            ("n", 6.0),
            ("verified", False),
            ("verified", 1),
            ("verdict", True),
            ("verdict", 2),
            ("proof", _PROOF[:-1]),
            ("proof", "?" * 172),
            ("vk_sha256", "untrusted"),
            ("extra", "field"),
        ):
            with self.subTest(key=k, value=v):
                self.assertFalse(
                    dispute.verify(_POSITIVE, {**self.bundle, k: v}, self.anchor, self.keys)
                )
        for tokens in ([], _NEGATIVE, _POSITIVE[:4], [False, 1]):
            self.assertFalse(dispute.verify(tokens, self.bundle, self.anchor, self.keys))
        (self.keys / "6.vk").write_bytes(b"untrusted")
        self.assertFalse(dispute.verify(_POSITIVE, self.bundle, self.anchor, self.keys))
        self.assertEqual(self.run_cmd.call_count, 2)

    def test_backend_must_verify_against_trusted_key(self):
        for response in (
            subprocess.CompletedProcess([], 1, b"", b"witness"),
            subprocess.CompletedProcess([], 0, b"{}"),
            subprocess.CompletedProcess([], 0, b'{"verified":true,"vk_sha256":"other"}'),
            subprocess.CompletedProcess([], 0, b"not JSON"),
        ):
            self.run_cmd.side_effect = None
            self.run_cmd.return_value = response
            self.assertFalse(dispute.verify(_POSITIVE, self.bundle, self.anchor, self.keys))
            with self.assertRaises(RuntimeError) as err:
                dispute.prove(_POSITIVE, 13, 45, self.keys)
            self.assertNotIn("witness", str(err.exception))

    def test_no_silent_setup_or_overwrite(self):
        for n in (0, True, 1025):
            with self.assertRaises(ValueError):
                dispute.setup(n, self.keys)
        with self.assertRaises(FileExistsError):
            dispute.setup(6, self.keys)
        with self.assertRaises(FileNotFoundError):
            dispute.prove([1, 2], 13, 45, self.keys)
        self.assertEqual(self.run_cmd.call_count, 2)


@unittest.skipUnless(_BINARY, "set WMTRACE_WMPROVE to exercise the Go prover")
class RealDispute(unittest.TestCase):
    def test_both_decisions_and_tamper_rejection(self):
        with TemporaryDirectory() as keys:
            dispute.setup(6, keys, binary=_BINARY)
            anchor = dispute.commitment(13, 45)
            for tokens, bit in ((_POSITIVE, 1), (_NEGATIVE, 0)):
                b = dispute.prove(tokens, 13, 45, keys, binary=_BINARY)
                self.assertEqual(b["verdict"], bit)
                self.assertEqual(b["bytes"], 128)
                self.assertTrue(dispute.verify(tokens, b, anchor, keys, binary=_BINARY))
                wrong = dispute.commitment(13, 46)
                self.assertFalse(
                    dispute.verify(tokens, dict(b, commitment=wrong), wrong, keys, binary=_BINARY)
                )
                self.assertFalse(
                    dispute.verify(tokens, dict(b, verdict=1 - bit), anchor, keys, binary=_BINARY)
                )
                forged = bytearray(base64.b64decode(b["proof"]))
                forged[63] ^= 1
                altered = dict(b, proof=base64.b64encode(forged).decode())
                self.assertFalse(dispute.verify(tokens, altered, anchor, keys, binary=_BINARY))
