"""Measurement checklist and prespecified AG-010 decisions."""

import json
import tempfile
import unittest
from pathlib import Path

from answers import eligible, parse
from method_check import FIELDS, audit, validate


class MeasurementTests(unittest.TestCase):
    def test_reject_incomplete(self):
        record = {key: "An example review sentence" for key in FIELDS}
        validate(record)
        for key in FIELDS:
            for bad in ("", None, "TODO complete this later", [], 0):
                with self.assertRaises(ValueError):
                    validate({**record, key: bad})
            with self.assertRaises(ValueError):
                validate({k: v for k, v in record.items() if k != key})

    def test_prospective(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "AG-009").mkdir()
            audit(root)
            study = root / "AG-1000"
            study.mkdir()
            with self.assertRaises(ValueError):
                audit(root)
            (study / "measurement.json").write_text(json.dumps({}))
            with self.assertRaises(ValueError):
                audit(root)

    def test_parse(self):
        self.assertEqual(parse("  A\n", True), "A")
        for reply in ("A", "Answer: B", "Edit B."):
            self.assertEqual(parse(reply, False, True), "truncated")
        for reply in (
            "A or B",
            "B wins",
            "A. B.",
            "I prefer A.",
            "a",
            "",
            "Edit B because A lost",
            "Answer: A\nActually unsure",
        ):
            self.assertEqual(parse(reply, True, True), "unparsed")
        for reply in ("I compared A and B.\nAnswer: Edit B.", "Edit B", "B."):
            self.assertEqual(parse(reply, True), "unparsed")
            self.assertEqual(parse(reply, True, True), "B")

    def test_gate(self):
        self.assertTrue(eligible(244, 244, 231))
        for args in [(243, 256, 256), (256, 243, 231), (256, 256, 230)]:
            self.assertFalse(eligible(*args))


if __name__ == "__main__":
    unittest.main()
