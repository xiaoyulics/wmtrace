"""A received report is a claim to recompute, never an instruction stream."""

import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from wmtrace import StudyReader, save_study, verify_brief
from test_integrated import _experiment


class PortableBrief(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        base = Path(directory.name)
        self.source = base / "study.json.gz"
        self.bank = base / "paths.json.gz"
        study, bank = _experiment(prompts=("sky", "ocean"))
        save_study(study, self.source)
        self.bank.write_bytes(gzip.compress(json.dumps(bank).encode()))
        self.reader = StudyReader(self.source, output_dir=base, bank_path=self.bank)
        self.query = dict(target="red", lag=0)

    def check(self, r):
        return verify_brief(r["report"], html=r["html"], study=self.source, bank=self.bank)

    def test_roundtrip(self):
        r = self.reader.call("brief", self.query)
        check = self.check(r)
        self.assertTrue(check["html_verified"])
        self.assertEqual(check["queries"], 7)
        self.assertEqual(check["manifest_sha256"], r["manifest_sha256"])

    def test_inserted_request_and_fake_answer(self):
        r = self.reader.call("brief", self.query)
        file = Path(r["report"])
        original = file.read_text()
        for kind in ("request", "result"):
            fake = json.loads(original)
            if kind == "request":
                fake["calls"][0][kind]["tool"] = "expand"
            else:
                fake["calls"][0][kind]["estimate"] = 123
            file.write_text(json.dumps(fake))
            with self.assertRaisesRegex(ValueError, "brief mismatch"):
                self.check(r)

    def test_render_change(self):
        r = self.reader.call("brief", self.query)
        Path(r["html"]).write_text("edited")
        with self.assertRaisesRegex(ValueError, "rendered brief"):
            self.check(r)

    def test_incomplete_bank(self):
        self.bank.write_bytes(gzip.compress(b"{}"))
        r = self.reader.call("brief", self.query)
        self.assertEqual(self.check(r)["queries"], 6)
