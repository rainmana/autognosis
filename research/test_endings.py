"""Check the post hoc counts directly from the two archives."""

import json
import lzma
import re
import unittest
import zlib
from pathlib import Path

from ending_audit import conclusion

ROOT = Path(__file__).resolve().parent


class EndingAudit(unittest.TestCase):
    def test_reject_mentions(self):
        for s in (
            "A or B",
            "Edit B is worse",
            "A. However B.",
            "**Answer: A** or B",
            "Answer: B?",
            "The answer is **B.",
            "",
        ):
            self.assertIsNone(conclusion(s))

    def test_independent_recount(self):
        data = json.loads(lzma.decompress((ROOT / "AG-010/replies.xz").read_bytes()))[
            "results"
        ]
        plan = json.loads(zlib.decompress((ROOT / "AG-009/plan.zlib").read_bytes()))
        outcomes = json.loads(
            zlib.decompress((ROOT / "AG-009/result.zlib").read_bytes())
        )["outcomes"]
        report = json.loads((ROOT / "AG-010/ending-audit.json").read_text())
        first = []
        last = []
        direct = []
        practice = []
        truth = []
        for pair in range(64):
            _, l, r = outcomes[pair]
            a, b = plan["changes"][pair]
            for j in range(4):
                labels = "AB" if j < 2 else "BA"
                (u, v, _), _, text, done = data[pair * 16 + 4 + j]
                self.assertTrue(done)
                self.assertNotEqual(u, v)
                letters = re.findall(r"\b[AB]\b", text.strip().splitlines()[-1])
                self.assertEqual(len(letters), 1)
                last.append(letters[0])
                first.append("AB"[v > u])
                direct.append(data[1024 + 4 * pair + j][2].strip())
                practice.append(labels[b > a])
                truth.append(labels[sum(r[:12]) > sum(l[:12])])
        self.assertEqual(last, practice)
        self.assertEqual(
            sum(x == y for x, y in zip(last, truth, strict=True)),
            report["summary"]["correct"],
        )
        for name, values, changes in [
            ("first_step", first, 42),
            ("final_line", last, 0),
            ("explicit_instruction", direct, 32),
        ]:
            table = report["comparisons"][name]
            self.assertEqual(
                sum(values[k] != values[k + 1] for k in range(0, 256, 2)), changes
            )
            self.assertEqual(
                sum(values[k] == values[k ^ 2] for k in range(256)) // 2,
                table["label_swap_edit_changes_of_128"],
            )
            for key, n in table["ending_then_comparator"].items():
                self.assertEqual(
                    sum(x + y == key for x, y in zip(last, values, strict=True)), n
                )


if __name__ == "__main__":
    unittest.main()
