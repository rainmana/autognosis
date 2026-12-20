"""Exercise planned, failed and archived model coverage without GPU calls."""

import hashlib
import json
import lzma
import shutil
import tempfile
import unittest
from pathlib import Path

from check_panel import DEFAULT, MARIN, load_models
from method_check import FIELDS, audit


class PanelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "AG-014"
        self.folder.mkdir()
        self.write(
            "measurement.json", dict.fromkeys(FIELDS, "An example review sentence")
        )
        self.plan = json.loads(DEFAULT.read_text())
        self.rev = self.plan["models"][MARIN]

    def write(self, name, obj):
        (self.folder / name).write_text(json.dumps(obj))

    def test_preflight(self):
        with self.assertRaisesRegex(ValueError, "panel.json"):
            audit(self.root)
        self.write("panel.json", self.plan)
        audit(self.root)
        self.plan["models"][MARIN] = "main"
        self.write("panel.json", self.plan)
        with self.assertRaisesRegex(ValueError, "pinned revision"):
            audit(self.root)
        del self.plan["models"][MARIN]
        self.write("panel.json", self.plan)
        with self.assertRaisesRegex(ValueError, "inference panel"):
            audit(self.root)

    def test_prior_record(self):
        self.folder.rename(self.root / "AG-013")
        audit(self.root)

    def test_analysis_only(self):
        self.write("panel.json", {"kind": "analysis-only", "source": "AG-011"})
        self.write("scores.json", {})
        audit(self.root)
        self.write("panel.json", {"kind": "analysis-only", "source": ""})
        with self.assertRaisesRegex(ValueError, "source"):
            audit(self.root)

    def test_missing_and_failed(self):
        self.write("panel.json", self.plan)
        self.write("scores.json", {})
        with self.assertRaisesRegex(ValueError, "Missing Marin results"):
            audit(self.root)
        failure = {"model": MARIN, "revision": self.rev, "reason": "Out of memory"}
        self.write("marin-failure.json", failure)
        with self.assertRaisesRegex(ValueError, "failure details"):
            audit(self.root)
        failure["attempt"] = "run-1"
        self.write("marin-failure.json", failure)
        audit(self.root)

    def test_wrong_archive(self):
        self.write("panel.json", self.plan)
        with lzma.open(self.folder / "Marin-32B.xz", "wt") as f:
            json.dump([{"model": MARIN, "revision": "0" * 40}, [1]], f)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            audit(self.root)

    def test_historical_run_and_checksums(self):
        self.assertEqual(5, len(load_models()))
        self.write("panel.json", self.plan)
        archive = self.folder / "Marin-32B.xz"
        shutil.copyfile(DEFAULT.parent / "AG-011" / archive.name, archive)
        sums = self.folder / "SHA256SUMS"
        sums.write_text("")
        with self.assertRaisesRegex(ValueError, "checksum"):
            audit(self.root)
        sums.write_text(
            "".join(
                f"{hashlib.sha256(p.read_bytes()).hexdigest()}  research/AG-014/{p.name}\n"
                for p in [self.folder / "panel.json", archive]
            )
        )
        audit(self.root)
