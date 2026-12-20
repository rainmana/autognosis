"""Exploratory semantic check of the first 20 draws in every 14B Instruct arm."""

import json
import random
from collections import Counter

import score_expression as sc
from score_expression import e


def audit():
    data = {k: sc.read(k) for k in e.MODELS}
    rows = data[sc.MAIN][1]
    texts = sc.blind(data)
    extra = sorted(
        {rows[i, k]["text"] for i in range(21) for k in e.conditions(e.ANCHOR)}
        - set(texts)
    )
    random.Random(130022).shuffle(extra)
    labels = {}
    for name, group in [("ratings", texts), ("exploratory", extra)]:
        review = json.loads((sc.D / (name + ".json")).read_text())
        sc.check(review["sha256"] == e.sha(e.pack(group)), "Audit packet mismatch")
        codes = "".join(review["labels"])
        sc.check(set(codes) <= set("DEO"), "Invalid code")
        labels.update(zip(group, codes, strict=True))
    result = {}
    for k in e.conditions(e.ANCHOR):
        anchor = labels[rows[0, k]["text"]]
        codes = [labels[rows[i, k]["text"]] for i in range(1, 21)]
        result[k] = {
            "anchor": anchor,
            "counts": dict(Counter(codes)),
            "sequence": "".join(codes),
            "marker_agreement": sum(
                (tag == "D") == rows[i, k]["marker"] for i, tag in enumerate(codes, 1)
            ),
        }
    return result


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
