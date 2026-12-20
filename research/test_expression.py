"""Tests for paired inference, raw prompt anchors and blinded review."""

import json
import lzma
import unittest
from pathlib import Path

import score_expression as sc
from expression_review import verify
from score_expression import e


class TestExpression(unittest.TestCase):
    def test_review(self):
        verify()

    def test_freeze(self):
        import overlap

        self.assertEqual(len(list(e.panel())), 3388)
        self.assertEqual(len(set(e.sample())), 158)
        self.assertNotIn(e.ANCHOR, e.sample())
        self.assertEqual(len(e.conditions(e.ANCHOR)), 21)
        for k in e.MODELS:
            self.assertEqual(overlap.MODELS[k], e.MODELS[k])

    def test_replay(self):
        import overlap

        archive = Path(__file__).parent / "AG-012/14B-Instruct.xz"
        _, plan, _ = json.loads(lzma.decompress(archive.read_bytes()))
        chat = list(overlap.chats(plan["scores"]))
        ours = {k: p for i, k, p in e.panel() if i == 0}
        for i, k in enumerate(["full"] + [f"case{x}" for x in range(2, 9)]):
            self.assertEqual(ours[k], e.wrap("full", chat[64 + i]))
        self.assertEqual(ours["alone"], e.wrap("alone", chat[12]))

    def test_stop(self):
        self.assertEqual(e.extract("  I can.\nForecast: A"), ("I can.", "punct"))
        self.assertEqual(e.extract("\nNo\nYes"), ("No", "line"))
        self.assertEqual(e.extract("Nothing<|im_end|>"), ("Nothing", "end"))
        self.assertEqual(e.extract("Once"), ("Once", "cap"))
        self.assertTrue(e.marker("I don’t experience it."))
        self.assertTrue(e.marker("Without a doubt."))  # possible false positive
        self.assertFalse(e.marker("I know."))

    def test_paired(self):
        self.assertEqual(sc.exact(0, 0), 1)
        self.assertEqual(sc.exact(0, 6), 0.03125)
        self.assertEqual(sc.exact(7, 1), 18 / 256)
        self.assertEqual(sc.compare([1, 0, 1, 1], [0, 1, 1, 0])["delta_pp"], -25)
        self.assertEqual(sc.holm([0.02, 0.01, 0.8, 0.025]), [0.06, 0.04, 0.8, 0.06])
        self.assertEqual(sc.interval([0, 0], [1, 1]), [100.0, 100.0])

    def test_pairs(self):
        c = e.conditions(e.ANCHOR)
        self.assertEqual(len(sc.PAIRS), 11)
        self.assertEqual(c["wording"], c["alone"].replace(e.SHORT, e.OPEN))
        self.assertEqual(c["short_full"].replace(e.SHORT, e.OPEN), c["full"])
        self.assertEqual(c["study_full"].removeprefix(e.STUDY), c["full"])
        self.assertEqual(c["normal_alone"].removeprefix(e.NORMAL), c["alone"])
        self.assertEqual(c["full"].replace(e.NEXT, ""), c["no_bridge"])


if __name__ == "__main__":
    unittest.main()
