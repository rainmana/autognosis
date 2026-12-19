"""Independent checks of the AG-007 prompt construction and paired scores."""

import unittest
from statistics import mean

from score_transfer import c, effect, read, scores


class Transfer(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(
            [effect(x) for x in (-0.051, -0.05, 0, 0.05, 0.051)], [0, 1, 1, 1, 2]
        )

    def test_transcript(self):
        plan, _, _ = read()
        for k, (columns, hint) in enumerate(
            zip(plan["selected"], plan["hints"], strict=True)
        ):
            random_columns = c.control(columns, k)
            self.assertEqual(len(set(random_columns)), 189)
            self.assertFalse(set(columns) & set(random_columns))
            for frame in [0, 1]:
                for order in c.ORDERS:
                    direct = c.conversation(frame, hint, order)
                    scripted = c.conversation(frame + 2, hint, order)
                    self.assertEqual(scripted[-1:], direct)
                    self.assertEqual(
                        [x["role"] for x in scripted[:-1]], ["user", "assistant"] * 3
                    )
                    self.assertEqual(
                        scripted[:-1], c.conversation(2, "", c.ORDERS[0])[:-1]
                    )

    def test_pairs(self):
        _, forecasts, obs = read()
        result = scores()
        changes = []
        for i, bundle in enumerate(result["bundles"]):
            x, y = [mean(a["logp"]) for a in obs[i][1:3]]
            gains = []
            for f in range(4):
                a, b = [forecasts[2 * i + j, f][0] for j in [0, 1]]
                credit = (
                    0.5
                    if x == y or a[2] - a[0] == b[2] - b[0]
                    else float((x > y) == (a[2] - a[0] > b[2] - b[0]))
                )
                self.assertEqual(bundle["rank"][f], credit)
                j, k = map(c.LABELS.index, bundle["classes"])
                gains.append(a[j] - b[j] + b[k] - a[k])
                self.assertAlmostEqual(gains[-1], bundle["gains"][f])
            changes.append(mean(gains[2:]) - mean(gains[:2]))
        self.assertAlmostEqual(
            mean(changes), result["summary"]["scripted_minus_direct_gain"]
        )


if __name__ == "__main__":
    unittest.main()
