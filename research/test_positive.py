"""Offline AG-006 integrity checks, including the generated conversation prefixes."""

import json
import unittest
from collections import Counter

from score_positive import STUDY, p, score


class Controls(unittest.TestCase):
    def test_values(self):
        self.assertEqual(Counter(map(p.truth, p.VALUES)), dict.fromkeys(p.LABELS, 6))
        self.assertEqual(
            [p.truth(i) for i in [-6, -5, 5, 6]],
            ["lower", "stable", "stable", "higher"],
        )
        self.assertFalse(set(p.DEMOS) & set(p.VALUES))
        self.assertEqual(len(set(p.ORDERS)), 6)

    def test_history(self):
        for v in p.CASES:
            for o in p.ORDERS:
                direct = p.chat("direct", v, o)
                flat = p.chat("flat", v, o)
                history = p.chat("scripted", v, o)
                self.assertEqual(len(history), 7)
                self.assertEqual(history[-1], direct[0])
                self.assertTrue(flat[0]["content"].endswith(direct[0]["content"]))
                for msg in history[:-1]:
                    self.assertIn(msg["content"], flat[0]["content"])
                for arm in ["brief", "word"]:
                    turns = p.chat(arm, v, o, "fixture")
                    self.assertEqual(
                        [t["role"] for t in turns], ["user", "assistant", "user"]
                    )
                    self.assertEqual(turns[1]["content"], "fixture")
                    self.assertEqual(turns[-1], direct[0])

    def test_outcomes(self):
        for size in p.REVS:
            raw = json.loads((STUDY / (size + ".json")).read_text())
            for key, record in score(size).items():
                self.assertEqual(len(record["items"]), 21)
                for r in record["items"]:
                    self.assertAlmostEqual(sum(r["p"]), 1)
                    self.assertAlmostEqual(
                        r["brier"],
                        1
                        + sum(x * x for x in r["p"])
                        - 2 * r["p"][p.LABELS.index(r["truth"])],
                    )
                if key in raw["replies"]:
                    self.assertTrue(
                        all(0 < len(y) <= 40 for y in raw["replies"][key]["tokens"])
                    )
                    s = record["summary"]
                    self.assertEqual(
                        s["initial_numeric"] + s["corrected"] - s["lost"], s["numeric"]
                    )


if __name__ == "__main__":
    unittest.main()
