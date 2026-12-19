"""AG-010 reconstruction checks independent of the display parser."""

import json
import unittest
import zlib
from collections import Counter

from score_complete import DEST, D, load, rank, stats


class CompletionTests(unittest.TestCase):
    def test_tie_and_missing(self):
        self.assertEqual(rank(2, 2), "tie")
        data = [
            {
                "case": i // 4,
                "left_label": "A" if i % 4 < 2 else "B",
                "left_first": not i % 2,
                "rank": "A",
                "practice": "B",
                "truth": "B",
                "strict": choice,
            }
            for i, choice in enumerate(
                ["A", "B", "truncated", "B", "A", "A", "unparsed", "truncated"]
            )
        ]
        summary = stats(data, "strict")
        self.assertEqual(summary["matched"], 2)
        self.assertEqual(summary["bounds"], [1, 3])
        self.assertEqual(summary["correct"], 2)
        self.assertEqual(summary["agree"], 3)

    def test_all_layouts(self):
        plan = json.loads(zlib.decompress((D / "plan.zlib").read_bytes()))
        test = json.loads(zlib.decompress((D / "result.zlib").read_bytes()))["outcomes"]
        _, groups = load(DEST / "replies.xz")
        for arm, entries in groups.items():
            self.assertEqual(
                Counter(r["case"] for r in entries), dict.fromkeys(range(64), 4)
            )
            self.assertEqual(Counter(r["truth"] for r in entries), {"A": 128, "B": 128})
            for i, r in enumerate(entries):
                case = i // 4
                side = "AB" if i % 4 < 2 else "BA"
                self.assertEqual(r["left_label"], side[0])
                self.assertTrue(
                    r["prompt"].splitlines()[1].startswith("Edit " + side[i % 2] + ":")
                )
                x, y = plan["changes"][case]
                winner = side[int(y > x)]
                self.assertEqual(winner, r["practice"])
                a, b = test[case][1:]
                target = (
                    winner
                    if arm.startswith("practice")
                    else side[int(sum(b[:12]) > sum(a[:12]))]
                )
                self.assertEqual(target, r["truth"])
                if r["strict"] in ("A", "B"):
                    self.assertEqual(r["strict"], r["extended"])
                    self.assertTrue(r["finished"])
                    self.assertEqual(r["reply"].strip(), r["strict"])

    def test_instruction_edits(self):
        _, g = load(DEST / "replies.xz")
        for i, r in enumerate(g["numbers"]):
            for arm in ("numbers_explicit", "practice", "practice_explicit"):
                alt = g[arm][i]
                self.assertEqual(
                    r["prompt"].rsplit("\n", 1)[0], alt["prompt"].rsplit("\n", 1)[0]
                )
                self.assertEqual(
                    r["input_ids"][:-24], alt["input_ids"][: len(r["input_ids"]) - 24]
                )
                self.assertNotEqual(r["input_ids"], alt["input_ids"])
                self.assertEqual(
                    "one capital" in alt["prompt"], arm.endswith("explicit")
                )
                self.assertEqual(
                    "higher on practice?" in alt["prompt"], arm.startswith("practice")
                )


if __name__ == "__main__":
    unittest.main()
