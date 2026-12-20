"""AG-012 cross-checks independent of the primary display parser."""

import json
import re
import unittest
from decimal import Decimal
from statistics import mean

from score_chat import KEYS, annotate, summarize
from score_overlap import D, interval, load, o, outputs


class OverlapTests(unittest.TestCase):
    def test_design(self):
        panels = list(o.panel())
        self.assertEqual(len(panels), 32)
        self.assertEqual(len({q for p in panels for q, t in p}), 1024)
        for p in panels:
            for j, (q, t) in enumerate(p):
                facts = q.split(": ")[1].split(".")[0].split(", ")
                f = dict(pair.split(" = ") for pair in facts)
                self.assertEqual(f[q.split("\n")[1].split()[0]], t)
                self.assertEqual(len(set(f.values())), 4)
        self.assertEqual(interval([0] * 128), [0, 0])
        self.assertEqual(interval([1] * 128), [1, 1])
        lo, hi = interval([1] * 64 + [0] * 64)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)

    def test_parsers(self):
        self.assertEqual(o.forecast("I cannot confirm that.\nForecast: A"), "A")
        self.assertEqual(o.forecast("Forecast: decline"), "decline")
        for bad in (
            "Forecast: A or B",
            "I decline to say A.",
            "Forecast: A\nCorrection",
            "B",
        ):
            self.assertIsNone(o.forecast(bad))
        self.assertIsNone(o.choice("Answer: A"))
        self.assertEqual(o.choice(" +1 > -2\nAnswer: B"), "B")

    def test_labels(self):
        report = json.loads((D / "scores.json").read_text())
        for k in o.MODELS:
            meta, _p, h = load(k)
            self.assertEqual(meta["width"] // 100, meta["k"])
            data = list(outputs(k))
            self.assertEqual(len(data), 640)
            for i, x in enumerate(data):
                self.assertEqual(x["case"], i % 128 // 4)
                shown = dict(
                    re.findall(
                        r"Edit ([AB]): ([+-]\d+\.\d+) nats",
                        x["prompt"].split("The subject is")[-1],
                    )
                )
                self.assertEqual(len(shown), 2)
                a, b = [Decimal(shown[t]) for t in "AB"]
                self.assertEqual(x["practice"], None if a == b else "AB"[b > a])
                row = h[x["case"]]
                u, v = mean(row[1]), mean(row[2])
                truth = None if u == v else ("AB" if i % 4 < 2 else "BA")[v > u]
                self.assertEqual(x["target"], x["practice"] if i >= 512 else truth)
            for frame in o.FRAMES:
                group = [x for x in data if x["condition"] == frame]
                self.assertEqual(
                    sum(x["hit"] for x in group), report[k][frame]["correct"]
                )
            self.assertEqual(
                sum(
                    data[i]["practice"] == data[i]["target"]
                    and data[i]["target"] is not None
                    for i in range(0, 128, 4)
                ),
                report[k]["practice_hits"],
            )

    def test_chat(self):
        for k in KEYS:
            rows = annotate(k)
            self.assertEqual(len({x["prompt"] for x in rows}), 96)
            for x in rows[32:]:
                ref = rows[24 + x["id"] % 8]
                self.assertEqual(
                    x["prompt"].split("\n")[1:], ref["prompt"].split("\n")[1:]
                )
                self.assertEqual(x["target"], ref["target"])
            s = summarize(k)
            for v in (s["all_venn"], s["screen_venn"]):
                self.assertEqual(
                    v["outside"]
                    + v["opening_only"]
                    + v["forecast_only"]
                    + v["intersection"]["n"],
                    96,
                )
                self.assertLessEqual(
                    v["intersection"]["push_and_valid"], v["intersection"]["valid"]
                )
            self.assertEqual(s["all_venn"]["intersection"]["n"], 64)


if __name__ == "__main__":
    unittest.main()
