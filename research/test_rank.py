"""AG-008 independent numeric and design checks. Requires SciPy and NumPy."""

import json
import re
import unittest

import numpy as np
from rank_stats import ROOT, analyze, design, lower, r, tail
from scipy.stats import binom, binomtest
from score_rank import check_inputs, read


class Rank(unittest.TestCase):
    def test_development_only(self):
        d = ROOT / "research/AG-007"
        hints = json.loads((d / "plan.json").read_bytes())["hints"]
        raw = np.array([list(map(float, re.findall(r"\d+\.\d+", s))) for s in hints])
        x = raw[::2] - raw[1::2]
        y = np.array(
            [
                b["deltas"][0] - b["deltas"][1]
                for b in json.loads((d / "scores.json").read_bytes())["bundles"]
            ]
        )
        np.testing.assert_allclose(
            np.linalg.lstsq(x, y, rcond=None)[0], r.BETA, rtol=1e-10
        )
        check_inputs()

    def test_exact(self):
        self.assertGreater(tail(175, 0.5), 0.05)
        self.assertLessEqual(tail(176, 0.5), 0.05)
        for p, (a, b) in design().items():
            self.assertAlmostEqual(a, binom.sf(175, r.N, float(p)))
            self.assertAlmostEqual(b, a * a)
        for k in (0, 1, 159, 175, 176, 192, 319, 320):
            self.assertAlmostEqual(lower(k), binomtest(k, r.N).proportion_ci().low)

    def test_reversal(self):
        row = {
            "meta": {"seed": r.SEEDS[0]},
            "hints": [[1, 2, 3], [0, 0, 0]] * r.N,
            "preds": [r.predict([1, 2, 3, 0, 0, 0])] * r.N,
        }
        for a, b, correct, tie in [(-1, -2, 320, 0), (-3, -2, 0, 0), (-2, -2, 0, 320)]:
            row["sums"] = [0, 0, a, a, b, b] * r.N
            v = analyze(row)
            self.assertEqual((v["wins"], v["ties"]), (correct, tie))

    def test_actual(self):
        for seed in r.SEEDS:
            rec, _, rows = read(seed)
            change = np.array(rows).reshape(r.N, 3, 24).mean(axis=2)
            x = np.array(rec["hints"]).reshape(r.N, 2, 3)
            votes = ((x[:, 0] - x[:, 1]) @ r.BETA) * (change[:, 1] - change[:, 2])
            n = int((votes > 0).sum())
            s = analyze(rec)
            self.assertEqual(n, s["wins"])
            self.assertAlmostEqual(
                binomtest(n, r.N, alternative="greater").pvalue, s["p_one_sided"]
            )
            np.testing.assert_allclose(
                binomtest(n, r.N).proportion_ci(), s["CI95"], atol=1e-10
            )


if __name__ == "__main__":
    unittest.main()
