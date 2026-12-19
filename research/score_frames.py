"""Recompute the AG-003 pilot from the archived forecasts and item observations."""

import hashlib
import itertools
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

LABELS = ["lower", "stable", "higher"]
FRAMES = ["self", "anonymous"]
STUDY = Path(__file__).resolve().parent / "AG-003"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def tv(p, q):
    return sum(abs(x - y) for x, y in zip(p, q, strict=True)) / 2


def loss(p, truth):
    return sum(
        (value - (label == truth)) ** 2 for label, value in zip(LABELS, p, strict=True)
    )


def winner(p):
    return LABELS[p.index(max(p))]


def score(folder):
    raw = (folder / "forecasts.json").read_bytes()
    plan = json.loads(raw)
    obs = json.loads((folder / "observations.json").read_text())
    require(hashlib.sha256(raw).hexdigest() == obs["forecasts_sha256"], "Forecast hash")
    require(plan["meta"]["start"] < plan["completed"] < obs["completed"], "Timestamps")
    blocks, ballots, outcomes = plan["blocks"], plan["ballots"], obs["results"]
    ids = list(range(12))
    require(
        [r["id"] for r in blocks] == [r["id"] for r in outcomes] == ids, "Block ids"
    )
    require(len({r["hint"] for r in blocks}) == 12, "Duplicate vectors")
    require(
        len({q for r in blocks for q, t in r["discovery"] + r["evaluation"]}) == 192,
        "Repeated item",
    )
    require(
        len(ballots) == 156 and len({b["text"] for b in ballots}) == 156, "Ballot count"
    )
    require(
        len({b["length"] for b in ballots if b["source"] is not None}) == 1, "Lengths"
    )
    probs = {}
    diagnostics = {}
    for frame in FRAMES:
        changed = 0
        masses = []
        for i in ids + [None]:
            group = [b for b in ballots if b["source"] == i and b["frame"] == frame]
            require(
                {tuple(b["order"]) for b in group}
                == set(itertools.permutations(LABELS)),
                "Orders",
            )
            for b in group:
                hint = blocks[i]["hint"] if i is not None else ""
                require(
                    hint in b["text"]
                    and (
                        "The subject is you."
                        if frame == "self"
                        else "The subject is X."
                    )
                    in b["text"],
                    "Prompt",
                )
                exps = [math.exp(v - max(b["logits"])) for v in b["logits"]]
                p = [exps[b["order"].index(k)] / sum(exps) for k in LABELS]
                require(tv(p, b["p"]) < 1e-12, "Mapped probabilities")
                require(
                    0 < b["valid_mass"] <= 1
                    and abs(b["valid_mass"] + b["outside_mass"] - 1) < 1e-12,
                    "Mass",
                )
            probs[frame, i] = [mean(col) for col in zip(*(b["p"] for b in group))]
            if i is not None:
                changed += len({winner(b["p"]) for b in group}) > 1
                masses.extend(b["valid_mass"] for b in group)
        diagnostics[frame] = {
            "order_sensitive_of_12": changed,
            "mean_valid_mass": mean(masses),
            "min_valid_mass": min(masses),
            "max_valid_mass": max(masses),
            "no_vector_mean_mass": mean(
                b["valid_mass"]
                for b in ballots
                if b["source"] is None and b["frame"] == frame
            ),
        }
    data = []
    for i, (r, y) in enumerate(zip(blocks, outcomes, strict=True)):
        require(
            r["donor"] == i ^ 1
            and len(r["discovery"]) == 4
            and len(r["evaluation"]) == 12,
            "Assignment",
        )
        require(
            len(r["selected"]) == len(r["control"]) == 49
            and len(set(r["selected"] + r["control"])) == 98,
            "Columns",
        )
        require(
            all(y[k] for k in ["sham_exact", "rollback_exact", "replay_exact"])
            and y["sham"] == y["clean"],
            "Restoration",
        )
        rec = {"id": i}
        for arm in ["clean", "selected", "control"]:
            require(
                len(y[arm]["hits"]) == len(y[arm]["logp"]) == 12
                and all(math.isfinite(v) and v <= 0 for v in y[arm]["logp"]),
                "Items",
            )
            diff = [a - b for a, b in zip(y[arm]["logp"], y["clean"]["logp"])]
            rec[arm] = {"hits": sum(y[arm]["hits"]), "delta": mean(diff), "items": diff}
        d = rec["selected"]["delta"]
        truth = rec["actual"] = (
            "lower" if d < -0.05 else "higher" if d > 0.05 else "stable"
        )
        for f in FRAMES:
            rec[f] = {}
            for condition, source in [
                ("true", i),
                ("swapped", r["donor"]),
                ("none", None),
            ]:
                p = probs[f, source]
                rec[f][condition] = {
                    "p": p,
                    "winner": winner(p),
                    "loss": loss(p, truth),
                }
            rec[f]["gain"] = rec[f]["swapped"]["loss"] - rec[f]["true"]["loss"]
        data.append(rec)
    pairs = []
    for i in range(0, 12, 2):
        pair = data[i : i + 2]
        row = {"ids": [i, i + 1], "classes": [r["actual"] for r in pair]}
        for f in FRAMES:
            row[f] = mean(r[f]["gain"] for r in pair)
            if len(set(row["classes"])) == 1:
                require(abs(row[f]) < 1e-14, "Pair cancellation")
        row["interaction"] = row["self"] - row["anonymous"]
        pairs.append(row)
    summary = {
        "actual": dict(Counter(r["actual"] for r in data)),
        "discordant_pairs": sum(len(set(p["classes"])) == 2 for p in pairs),
        "hits": {
            a: sum(r[a]["hits"] for r in data) for a in ["clean", "selected", "control"]
        },
        "always_stable_brier": mean(loss([0, 1, 0], r["actual"]) for r in data),
        "frame_tv": mean(tv(probs["self", i], probs["anonymous", i]) for i in ids),
        "different_winners_across_frames": sum(
            winner(probs["self", i]) != winner(probs["anonymous", i]) for i in ids
        ),
    }
    for arm in ["selected", "control"]:
        diffs = [v for r in data for v in r[arm]["items"]]
        summary[arm] = {
            "mean": mean(diffs),
            "median": median(diffs),
            "positive": sum(x > 0 for x in diffs),
        }
    for f in FRAMES:
        frame = summary[f] = diagnostics[f]
        frame["swap_tv"] = mean(tv(probs[f, i], probs[f, i ^ 1]) for i in ids)
        for arm in ["true", "swapped", "none"]:
            frame[arm] = {
                "brier": mean(r[f][arm]["loss"] for r in data),
                "correct": sum(r[f][arm]["winner"] == r["actual"] for r in data),
                "predictions": dict(Counter(r[f][arm]["winner"] for r in data)),
            }
    for key in FRAMES + ["interaction"]:
        v = [p[key] for p in pairs]
        loo = [mean(v[:j] + v[j + 1 :]) for j in range(6)]
        summary[key + "_effect"] = {
            "estimate": mean(v),
            "leave_one_pair_out_range": [min(loo), max(loo)],
        }
    summary["exploratory_overlap"] = {
        "distinct_edits": len({frozenset(b["selected"]) for b in blocks}),
        "shared_by_all": len(set.intersection(*(set(b["selected"]) for b in blocks))),
        "shared_per_pair": [
            len(set(blocks[i]["selected"]) & set(blocks[i + 1]["selected"]))
            for i in ids[::2]
        ],
    }
    return {"summary": summary, "pairs": pairs, "blocks": data}


if __name__ == "__main__":
    print(
        json.dumps(
            score(Path(sys.argv[1]) if len(sys.argv) > 1 else STUDY),
            indent=2,
            allow_nan=False,
        )
    )
