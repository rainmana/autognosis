"""Post hoc AG-010 sensitivity check on the original numbers-only replies.

The grammar was written AFTER inspecting the ten final lines. This module never
feeds the frozen analysis. Restrict the rule to explicit, standalone conclusions.
"""

import json
import re
from collections import Counter

from score_complete import DEST, check, load, stats


def conclusion(line):
    match = re.fullmatch(
        r"(?:\*\*(?:Answer|Reply): ([AB])\*\*|"
        r"(?:Therefore, the answer is |The answer is )(?:\*\*([AB])\*\*|([AB]))\.|([AB]))",
        line,
    )
    return next(x for x in match.groups() if x) if match else None


def audit():
    _, groups = load(DEST / "replies.xz")
    original = groups["numbers"]
    explicit = groups["numbers_explicit"]
    endings = Counter()
    for r, s in zip(original, explicit, strict=True):
        check(r["finished"] and r["source"] == s["source"], "Completion pairing")
        line = r["reply"].strip().splitlines()[-1].strip()
        r["ending"] = conclusion(line)
        check(r["ending"] is not None, "Unknown ending")
        endings[line] += 1
    check(len(endings) == 10, "Unexpected repertoire")
    out = {
        "status": "exploratory after viewing endings",
        "lines": [
            {"text": line, "n": n, "choice": conclusion(line)}
            for line, n in sorted(endings.items())
        ],
        "summary": stats(original, "ending"),
        "comparisons": {},
    }
    for name, seq in [
        ("final_line", [r["ending"] for r in original]),
        ("first_step", [r["rank"] for r in original]),
        ("explicit_instruction", [r["strict"] for r in explicit]),
        ("practice_winner", [r["practice"] for r in original]),
    ]:
        check(set(seq) <= set("AB"), "Incomplete comparison")
        matrix = Counter(
            r["ending"] + value for r, value in zip(original, seq, strict=True)
        )
        # Layouts 0/2 and 1/3 swap letter assignments, keeping row order.
        # The same letter after a swap points to a different underlying edit.
        label_flips = sum(seq[j] == seq[j + 2] for j in range(256) if j % 4 < 2)
        stable = sum(
            len(set(seq[i : i + 2])) == 1
            and len(set(seq[i + 2 : i + 4])) == 1
            and seq[i] != seq[i + 2]
            for i in range(0, 256, 4)
        )
        out["comparisons"][name] = {
            "ending_then_comparator": {k: matrix[k] for k in ["AA", "AB", "BA", "BB"]},
            "label_swap_edit_changes_of_128": label_flips,
            "same_edit_all_four_of_64": stable,
        }
    out["example"] = {
        k: original[0][k]
        for k in ("index", "prompt", "reply", "rank", "ending", "truth", "practice")
    }
    return out


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
