"""AG-004 paired analysis. Standard library only."""

import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "research/AG-004"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(prefix, n):
    raw = (STUDY / (prefix + "inputs.json")).read_bytes()
    plan = json.loads(raw)
    obs = json.loads((STUDY / (prefix + "observations.json")).read_text())
    check(
        obs["inputs_sha256"] == hashlib.sha256(raw).hexdigest()
        and obs["checks_passed"],
        "Input seal",
    )
    check(
        plan["runner"]
        == hashlib.sha256((ROOT / "scaling/subsets.py").read_bytes()).hexdigest(),
        "Code",
    )
    check(
        plan["prior"]
        == hashlib.sha256(
            (ROOT / "research/AG-003/forecasts.json").read_bytes()
        ).hexdigest(),
        "Prior",
    )
    check(len(plan["panels"]) == len(obs["results"]) == n, "Sets")
    check(
        len({x["prompt"] for p in plan["panels"] for x in p["items"]}) == n * 18,
        "Items",
    )
    for p, rec in zip(plan["panels"], obs["results"], strict=True):
        check(
            Counter((x["name"], x["position"]) for x in p["items"])
            == Counter(
                {(name, j): 2 for name in ("Ivy", "Leo", "Max") for j in range(3)}
            ),
            "Balance",
        )
        check(rec["sham"] == rec["clean"] == rec["replay"], "Drift")
        check(set(rec) == set(plan["arms"]) | {"replay"}, "Arms")
        for v in rec.values():
            check(
                len(v["logp"]) == len(v["hits"]) == 18
                and all(math.isfinite(z) and z <= 0 for z in v["logp"]),
                "Scores",
            )
    return plan, obs["results"]


def summary():
    plan, rows = read("", 20)
    prior = json.loads((ROOT / "research/AG-003/forecasts.json").read_text())
    arms = plan["arms"]
    check(
        set(arms["CA"]) == set(prior["blocks"][8]["selected"])
        and set(arms["CB"]) == set(prior["blocks"][9]["selected"]),
        "Pair 5",
    )
    check(
        len({col for p in ("", "random_") for k in "CAB" for col in arms[p + k]})
        == 136,
        "Partition",
    )
    for p in ("", "random_"):
        for k in ("A", "B"):
            check(
                len(arms[p + k]) == 19
                and len(arms[p + "C"]) == 30
                and arms[p + "C" + k] == arms[p + "C"] + arms[p + k],
                "Composition",
            )
    rep, repeat = read("repeat-", 1)
    check(
        rep["arms"] == arms
        and rep["panels"] == plan["panels"][:1]
        and rep["threads"] == 1
        and plan["threads"] == 4,
        "Repeat",
    )
    delta = max(
        abs(a - b)
        for k in rows[0]
        for a, b in zip(rows[0][k]["logp"], repeat[0][k]["logp"])
    )
    changed = sum(
        a != b
        for k in rows[0]
        for a, b in zip(rows[0][k]["hits"], repeat[0][k]["hits"])
    )
    items = [x for p in plan["panels"] for x in p["items"]]
    v = {k: [z for r in rows for z in r[k]["logp"]] for k in arms}
    table = {}
    for k, y in v.items():
        ds = [a - b for a, b in zip(y, v["clean"])]
        table[k] = {
            "mean": mean(ds),
            "median": median(ds),
            "positive": sum(x > 0 for x in ds),
            "hits": sum(sum(r[k]["hits"]) for r in rows),
        }
    diffs = [a - b for a, b in zip(v["CB"], v["CA"])]
    sets = [mean(diffs[i : i + 18]) for i in range(0, 360, 18)]
    rng = random.Random(41004)
    boots = sorted(sum(rng.choices(sets, k=20)) / 20 for _ in range(20000))
    loo = [mean(sets[:j] + sets[j + 1 :]) for j in range(20)]
    groups = {}
    for key in ("position", "name"):
        groups[key] = {
            str(k): mean(d for x, d in zip(items, diffs) if x[key] == k)
            for k in sorted({x[key] for x in items})
        }
    contrasts = {}
    for p in ("", "random_"):
        full = table[p + "CB"]["mean"] - table[p + "CA"]["mean"]
        unique = table[p + "B"]["mean"] - table[p + "A"]["mean"]
        contrasts[p + "partition"] = {
            "full": full,
            "unique": unique,
            "interaction": full - unique,
        }
    return {
        "arms": table,
        "contrast": contrasts,
        "sets": dict(zip([p["digits"] for p in plan["panels"]], sets)),
        "interval": [boots[499], boots[19499]],
        "half_means": [mean(sets[:10]), mean(sets[10:])],
        "loo": [min(loo), max(loo)],
        "groups": groups,
        "repeat": {
            "max_abs_logp_error": delta,
            "changed_flags": changed,
            "flagged": bool(delta > 1e-4 or changed),
        },
    }


if __name__ == "__main__":
    print(json.dumps(summary(), allow_nan=False, indent=2))
