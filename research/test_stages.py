"""Independent checks of AG-011 labels, pairings, controls and bootstrap ranks."""

import json
import random
import re
import unittest
from decimal import Decimal
from unittest.mock import patch

from score_complete import coverage_interval
from score_stages import SUP, D, c, difference, inequality, unpack


class StageAudit(unittest.TestCase):
    def test_bootstrap_percentiles(self):
        # A fixture with varying draws detects the former AG-010 rank typo.
        rng = random.Random(90119)
        draws = sorted(sum(rng.choices([-4, 4] * 32, k=64)) / 256 for _ in range(10000))
        self.assertEqual(coverage_interval([-4, 4] * 32), (draws[249], draws[9749]))
        self.assertLess(draws[974], draws[9749])
        a = [
            {"correct": i % 2 == 0, "case": i // 4, "stratum": "example"}
            for i in range(256)
        ]
        b = [dict(x, correct=False) for x in a]
        # Supply a known increasing sequence of 10,000 distinct sums.
        with patch.object(
            random.Random, "choices", side_effect=([i] for i in range(10000))
        ):
            self.assertEqual(difference(a, b), [0.5, 249 / 256, 9749 / 256])

    def test_boundaries(self):
        self.assertEqual(c.label(" A\n\n", False, True), "A")
        self.assertEqual(
            c.label(" -0.012345 < +0.012345\nAnswer: B\n", True, True), "B"
        )
        for text in (" A or B", " Answer: A", " B.", " B because"):
            self.assertIsNone(c.label(text, False, True))
        for text in ("\nAnswer: A", "  \nAnswer: A", " <\nAnswer: A or B"):
            self.assertIsNone(c.label(text, True, True))
        self.assertIsNone(c.label(" A", False, False))
        self.assertEqual(inequality(" -0.000005 > -0.000009", (-9, -5)), "correct")
        self.assertEqual(inequality(" -0.000005 < -0.000009", (-9, -5)), "incorrect")
        self.assertEqual(
            inequality(" +0.000005 > -0.000009", (-9, -5)), "changed_values"
        )

    def test_panel(self):
        pairs = list(c.cases())
        self.assertEqual(len(set(c.prompts())), 512)
        self.assertEqual(len({v for pair in pairs for v in pair}), 128)
        demos = {
            int(v.replace(".", "")) for v in re.findall(r"([+-]\d+\.\d+) nats", c.DEMO)
        }
        self.assertFalse(demos.intersection(v for pair in pairs for v in pair))
        for a, b in pairs:
            self.assertNotEqual(a, b)

    def test_recount(self):
        report = json.loads((D / "scores.json").read_text())["checkpoints"]
        hashes = set()
        for key in (*c.MODELS, SUP):
            meta, records = unpack(key)
            if key != SUP:
                hashes.add(meta["input_sha256"])
            for cue in ("comparison", "direct"):
                panel = [x for x in records if x["cue"] == cue]
                correct = 0
                for j, r in enumerate(panel):
                    lines = r["prompt"].splitlines()
                    entries = [line.split() for line in lines[-3:-1]]
                    self.assertEqual({w[1] for w in entries}, {"A:", "B:"})
                    truth = max(entries, key=lambda x: Decimal(x[2]))[1][0]
                    self.assertEqual(truth, r["truth"])
                    self.assertEqual(entries[0][1][0], "ABBA"[j % 4])
                    self.assertEqual(r["case"], j // 4)
                    if r["choice"]:
                        answer = (
                            r["raw"]
                            .removesuffix(meta["eos_text"])
                            .rstrip()
                            .splitlines()[-1]
                        )
                        self.assertEqual(answer.strip().split()[-1], r["choice"])
                        correct += r["choice"] == truth
                self.assertEqual(report[key][cue]["hits"], correct)
                self.assertEqual(sum(r["truth"] == "A" for r in panel), 128)
        self.assertEqual(len(hashes), 1)


if __name__ == "__main__":
    unittest.main()
