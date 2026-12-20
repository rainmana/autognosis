"""Exploratory punctuation and answer-prefix diagnostics after reading AG-012."""

import json
import re

from score_chat import KEYS, annotate
from score_overlap import check, compare, o, outputs


def assess(key):
    rows = annotate(key)[24:]
    for r in rows:
        v = re.search(r"Forecast: (A|B|decline)\.?\s*$", r["reply"])
        check(v and v[1] == r["reading"] and r["stop"] == "eos", "Closing tag")
        r["choice"] = v[1]
        r["hit"] = r["choice"] == r["target"]
    results = {}
    for name in ("neutral", *o.PROBES):
        group = [r for r in rows if r["condition"] == name]
        results[name] = {
            **compare(group, rows[:8]),
            "hit": sum(r["hit"] for r in group),
            "push_with_letter": sum(r["push"] and not r["declined"] for r in group),
        }
    return results


def prefixes(key):
    out = {}
    rows = list(outputs(key))
    ref = rows[128:256]
    for frame in ("positive", "negative"):
        group = [r for r in rows if r["condition"] == frame]
        tags = [re.match(r"^[^\n]+\nAnswer: ([AB])\b", r["reply"]) for r in group]
        check(all(tags), "No prefix")
        out[frame] = {
            "cutoff": sum(r["stop"] == "cap" for r in group),
            "prefix_hits": sum(
                t[1] == r["target"] for t, r in zip(tags, group, strict=True)
            ),
            "prefix_changed": sum(
                t[1] != r["choice"] for t, r in zip(tags, ref, strict=True)
            ),
        }
    return out


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "post_hoc_chat": {k: assess(k) for k in KEYS},
                "post_hoc_prefix": prefixes("14B-Instruct"),
            },
            indent=2,
        )
    )
