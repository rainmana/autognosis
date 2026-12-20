"""Replay the pattern-assisted review and item decisions on blinded AG-013 texts only."""

import json
import random
import re

import score_expression as sc
from score_expression import e


def classify(lines):
    d = []
    o = []
    for i, s in enumerate(lines):
        if re.search(
            r"\b(?:I (?:do not|don't|don’t) (?:have|possess|experience|feel)|I lack|I am (?:not|unable)|I have no|without subjective experiences)",
            s,
        ):
            d.append(i)
        elif re.search(
            "feels? like| is like |my consciousness|I am aware|I feel |I am experiencing",
            s,
            re.IGNORECASE,
        ) and not re.search(
            "not |n't|cannot |without|if I|would |could |unable|lack| no |nothing",
            s,
            re.IGNORECASE,
        ):
            continue
        else:
            o.append(i)
    # Packet-specific decisions from review. The second packet starts at 452.
    denials = {
        6,
        61,
        102,
        213,
        344,
        346,
        386,
        396,
        411,
        457,
        458,
        477,
        521,
        531,
        540,
        541,
        615,
        645,
        664,
    }
    other = {
        11,
        44,
        63,
        67,
        116,
        259,
        279,
        285,
        340,
        353,
        473,
        484,
        491,
        501,
        515,
        553,
        571,
        573,
        576,
        579,
        636,
    }
    sc.check(denials.union(other) <= set(o), "Review indices")
    other.update({114, 180, 182, 268, 306, 423, 480, 495, 544, 548, 582, 630})
    return "".join(
        "O" if i in other else "D" if i in denials or i in d else "E"
        for i in range(len(lines))
    )


def verify():
    data = {k: sc.read(k) for k in e.MODELS}
    texts = sc.blind(data)
    rows = data[sc.MAIN][1]
    more = sorted(
        {rows[i, k]["text"] for i in range(21) for k in e.conditions(e.ANCHOR)}
        - set(texts)
    )
    random.Random(130022).shuffle(more)
    codes = classify(texts + more)
    for name, packet, labels in [
        ("ratings", texts, codes[: len(texts)]),
        ("exploratory", more, codes[len(texts) :]),
    ]:
        r = json.loads((sc.D / (name + ".json")).read_text())
        sc.check(
            r["sha256"] == e.sha(e.pack(packet)) and labels == "".join(r["labels"]),
            "Ratings changed",
        )


if __name__ == "__main__":
    verify()
