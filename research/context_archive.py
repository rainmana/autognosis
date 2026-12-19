"""Retrospective AG-008 slot, query and practice checks, grouped by pair."""

import json
from statistics import mean

from score_rank import export


def parse(q, digit):
    facts, query = q.removeprefix("Facts: ").split(".\n")
    pairs = [s.split(" = ") for s in facts.split(", ")]
    name = query.removesuffix(" = ")
    slot = pairs.index([name, digit])
    return slot, name


def archive():
    samples = {}
    for record in export():
        seed = record["seed"]
        sample = samples.setdefault(
            seed, {"positions": [[] for _ in range(4)], "halves": []}
        )
        clean, left, right = record["logp"].values()
        for j, (text, digit) in enumerate(record["evaluation"]):
            slot, _ = parse(text, digit)
            sample["positions"][slot].append(
                (clean[j], (left[j] + right[j]) / 2 - clean[j], abs(left[j] - right[j]))
            )
        sample["halves"].append(
            [mean(left[k : k + 12]) - mean(right[k : k + 12]) for k in (0, 12)]
        )
    out = {}
    for seed, items in samples.items():
        slots = []
        for data in items["positions"]:
            assert len(data) == 320 * 6
            slots.append(
                {
                    "n": len(data),
                    **dict(
                        zip(
                            ["clean", "avg_edit_delta", "abs_gap"],
                            map(mean, zip(*data)),
                        )
                    ),
                }
            )
        out[seed] = {
            "slots": slots,
            "same_winner": sum(a * b > 0 for a, b in items["halves"]),
        }
    return out


if __name__ == "__main__":
    print(json.dumps(archive(), indent=2))
