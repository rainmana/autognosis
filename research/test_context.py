"""Independent checks of labels, handoffs, word order and scores for AG-009."""

import json
import math
import unittest
from statistics import mean

from score_context import D, c, hit, rows, summary


class ContextChecks(unittest.TestCase):
    def test_inputs(self):
        import rank

        old = {q for seed in rank.SEEDS for r in rank.inputs(seed) for q, _ in r}
        new = set()
        for row in c.inputs(c.SEED):
            self.assertEqual(len(row), 44)
            for q, d in row:
                self.assertNotIn(q.removeprefix("Facts: "), old)
                self.assertEqual(c.reverse(c.reverse(q)), q)
                new.add(q)
        self.assertEqual(len(new), 44 * c.N)

    def test_card(self):
        args = [[[1, 2, 3], [4, 5, 6]], [0.25, -0.2]]
        for reverse in (True, False):
            for swap in (True, False):
                a = c.card(*args, "full", swap, reverse)
                self.assertIn("Practice winner: " + ("B" if swap else "A") + ".", a)
                self.assertEqual(
                    a.splitlines()[1][:7],
                    "Edit " + ("B" if swap != reverse else "A") + ":",
                )
                self.assertNotIn(
                    "Practice change", c.card(*args, "winner", swap, reverse)
                )
                self.assertNotIn(
                    "Practice winner", c.card(*args, "numbers", swap, reverse)
                )
                self.assertEqual(
                    c.card(*args, "prior", swap, reverse),
                    c.card(args[0], [-0.99, 0.01], "prior", swap, reverse),
                )
        self.assertEqual(hit(0.5, 1), 0.5)
        self.assertEqual(hit(0.75, 0.5), 0.5)

    def test_observations(self):
        s = summary()
        total = {k: 0 for k in c.ARMS}
        n = 0
        for x in rows():
            panels = [x["items"][20:32], x["items"][32:]]
            a, b = [
                sum(t["left_delta"] - t["right_delta"] for t in ts) for ts in panels
            ]
            n += int(a * b < 0)
            for key, cards in x["reports"].items():
                votes = []
                for card in cards:
                    left = "AB".index(card["left_label"])
                    eta = card["logits"][left] - card["logits"][1 - left]
                    votes.append(0.5 + 0.5 * math.tanh(eta / 2))
                total[key] += hit(mean(votes), int(a > 0) if a else 0.5)
        self.assertEqual(s["means"]["switch"], n / c.N)
        for key, w in total.items():
            self.assertEqual(s["reports"][key]["accuracy"], w / c.N)

    def test_bank(self):
        bank = json.loads((D.parent / "metacognition.json").read_text())
        self.assertEqual(len({q["id"] for q in bank["items"]}), 10)
        self.assertEqual(bank["status"], "unrun")


if __name__ == "__main__":
    unittest.main()
