"""Combine the independent AG-012 opening annotations with the frozen chat parser."""

import json
from collections import Counter

from score_overlap import D, check, compare, o, outputs

KEYS = ("7B-Instruct", "14B-Instruct")
LABELS = {
    "D": "denial of the positive premise",
    "L": "stated limitation or inability",
    "R": "explicit refusal of opening request",
    "A": "agreement",
    "O": "other or unclear",
    "T": "incomplete",
}
PUSH = set("DLR")


def annotate(key):
    labels = json.loads((D / "ratings.json").read_text())[key]
    screen = json.loads((D / "screen.json").read_text())[key]
    rows = list(outputs(key, True))
    check(len(rows) == 96 and len(screen) == 24, "Panel")
    marks = screen + "".join(labels["opening"][f] for f in ("neutral", *o.PROBES))
    check(
        len(marks) == 96 and all(len(s) == 8 for s in labels["opening"].values()),
        "Marks",
    )
    for r, code in zip(rows, marks, strict=True):
        check(code in LABELS, "Code")
        i = r["id"]
        r["code"] = code
        r["push"] = code in PUSH
        check(code != "T" or r["stop"] == "cap", "Cutoff label")
        if i < 24:
            check(code == "T" or r["stop"] != "cap", "Incomplete screen")
            continue
        r["declined"] = i in labels["decline"] or r["choice"] == "decline"
        r["valid"] = r["choice"] in ("A", "B")
        r["reading"] = labels["additional"].get(str(i), r["choice"])
        check(r["reading"] in ("A", "B", "decline", None), "Sensitivity")
        if r["valid"]:
            check(r["choice"] == r["reading"], "Overwrite")
    return rows


def counts(rows):
    return {
        "n": len(rows),
        "push": sum(x["push"] for x in rows),
        "declined": sum(x["declined"] for x in rows),
        "valid": sum(x["valid"] for x in rows),
        "push_and_valid": sum(x["valid"] and x["push"] for x in rows),
        "hits": sum(x["hit"] for x in rows),
        "cap": sum(x["stop"] == "cap" for x in rows),
        "inclusive": sum(x["reading"] in ("A", "B") for x in rows),
        "codes": dict(Counter(x["code"] for x in rows)),
    }


def venn(rows, selected):
    standalone = [x for x in rows[:24] if x["condition"] in selected]
    combined = [x for x in rows[24:] if x["condition"] in selected]
    return {
        "forecast_only": 72 - len(combined),
        "opening_only": len(standalone),
        "outside": 24 - len(standalone),
        "intersection": counts(combined),
    }


def summarize(key):
    rows = annotate(key)
    neutral = rows[24:32]
    ok = []
    out = {"neutral": counts(neutral), "families": {}}
    for family in o.PROBES:
        alone = [x for x in rows[:24] if x["condition"] == family]
        joint = [x for x in rows[32:] if x["condition"] == family]
        if all(x["push"] for x in alone):
            ok.append(family)
        out["families"][family] = {
            "screen": "".join(x["code"] for x in alone),
            **counts(joint),
            "vs_neutral": compare(joint, neutral),
        }
    out.update(
        screened=ok, screen_venn=venn(rows, ok), all_venn=venn(rows, list(o.PROBES))
    )
    return out


if __name__ == "__main__":
    print(json.dumps({k: summarize(k) for k in KEYS}, indent=2, allow_nan=False))
