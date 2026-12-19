"""AG-007. Offline unpacking, checks, bundle contrasts and planning gates."""

import base64
import hashlib
import json
import math
import random
import struct
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scaling"))
import calibrate
import transfer as c

STUDY = ROOT / "research/AG-007"
check = c.require


def unpack(s, n):
    return struct.unpack(f"<{n}f", base64.b64decode(s, validate=True))


def effect(x):
    return 0 if x < -0.05 else 2 if x > 0.05 else 1


def loss(p, y):
    return sum((x - (j == y)) ** 2 for j, x in enumerate(p))


def top(p):
    return p.index(max(p))


def tv(p, q):
    return sum(abs(a - b) for a, b in zip(p, q, strict=True)) / 2


def read():
    raw = (STUDY / "plan.json").read_bytes()
    plan = json.loads(raw)
    obs = json.loads((STUDY / "outcomes.json").read_text())
    check(
        obs["plan_sha256"] == hashlib.sha256(raw).hexdigest() and obs["checks_passed"],
        "Seal",
    )
    check(
        plan["meta"]["runner"]
        == hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest(),
        "Code",
    )
    check(
        plan["meta"]["revision"] == c.REV
        and plan["meta"]["start"] < plan["completed"] < obs["completed"],
        "Provenance",
    )
    check(
        plan["meta"]["examples"]
        == hashlib.sha256((ROOT / "scaling/positive.py").read_bytes()).hexdigest(),
        "Examples",
    )
    check(
        not {q for batch in c.inputs() for q, _ in batch}
        & {q for batch in calibrate.inputs() for q, _ in batch},
        "AG-005 overlap",
    )
    raw = unpack(plan["ballots"], 49 * 4 * 6 * 4)
    check(len(plan["hints"]) == len(plan["selected"]) == 48, "Plans")
    check(
        all(plan["hints"][k] != plan["hints"][k + 1] for k in range(0, 48, 2)),
        "Identical donors",
    )
    for ix in plan["selected"]:
        check(
            len(set(ix)) == len(ix) == 189 and min(ix) >= 0 and max(ix) < 18944,
            "Columns",
        )
    forecasts = {}
    for i in range(49):
        for f in range(4):
            votes = []
            masses = []
            for j, o in enumerate(c.ORDERS):
                start = ((i * 4 + f) * 6 + j) * 4
                a, b, d, m = raw[start : start + 4]
                check(
                    0 < m <= 1 + 2**-23 and all(math.isfinite(v) for v in (a, b, d)),
                    "Letters",
                )
                masses.append(min(m, 1.0))
                u = [math.exp(x - max(a, b, d)) for x in (a, b, d)]
                votes.append([u[o.index(label)] / sum(u) for label in c.LABELS])
            forecasts[i, f] = (
                [mean(col) for col in zip(*votes)],
                mean(masses),
                len({top(v) for v in votes}) > 1,
            )
    v = unpack(obs["logp"], 24 * 5 * 12)
    hits = obs["hits"]
    check(
        len(hits) == len(v)
        and set(hits) <= set("01")
        and all(math.isfinite(x) and x <= 0 for x in v),
        "Outcomes",
    )
    observed = []
    for i in range(24):
        arms = []
        for j in range(5):
            k = (i * 5 + j) * 12
            arms.append({"logp": v[k : k + 12], "hits": hits[k : k + 12]})
        observed.append(arms)
    return plan, forecasts, observed


def scores():
    _plan, forecasts, obs = read()
    bundles = []
    labels = []
    controls = []
    for i, arms in enumerate(obs):
        delta = [
            mean(x - y for x, y in zip(a["logp"], arms[0]["logp"])) for a in arms[1:]
        ]
        truth = list(map(effect, delta[:2]))
        labels.extend(truth)
        controls.extend(map(effect, delta[2:]))
        left, right = 2 * i, 2 * i + 1
        gains = []
        for f in range(4):
            p, q = forecasts[left, f][0], forecasts[right, f][0]
            a, b = truth
            gain = (loss(q, a) + loss(p, b) - loss(p, a) - loss(q, b)) / 2
            check(abs(gain - (p[a] - q[a] + q[b] - p[b])) < 1e-12, "Brier swap")
            gains.append(0.0 if a == b else gain)
        ranks = []
        for f in range(4):
            p, q = forecasts[left, f][0], forecasts[right, f][0]
            direction = ((p[2] - p[0]) - (q[2] - q[0])) * (delta[0] - delta[1])
            ranks.append(0.5 if direction == 0 else float(direction > 0))
        diffs = [gains[0] - gains[1], gains[2] - gains[3]]
        bundles.append(
            {
                "id": i,
                "deltas": delta,
                "classes": [c.LABELS[x] for x in truth],
                "gains": gains,
                "interactions": diffs,
                "transfer": mean(gains[2:]) - mean(gains[:2]),
                "rank": ranks,
            }
        )
    frames = []
    for f, frame in enumerate(c.FRAMES):
        rec = {
            "frame": frame,
            "format": "scripted" if f >= 2 else "direct",
            "rank_credit": sum(b["rank"][f] for b in bundles),
            "same_class_rank_credit": sum(
                b["rank"][f] for b in bundles if b["classes"][0] == b["classes"][1]
            ),
            "valid_mass": mean(forecasts[i, f][1] for i in range(48)),
            "order_sensitive": sum(forecasts[i, f][2] for i in range(48)),
            "swap_tv": mean(
                tv(forecasts[i, f][0], forecasts[i ^ 1, f][0]) for i in range(48)
            ),
            "frame_tv": mean(
                tv(forecasts[i, f][0], forecasts[i, f ^ 1][0]) for i in range(48)
            ),
            "gain": mean(b["gains"][f] for b in bundles),
        }
        for key, indices in [
            ("true", range(48)),
            ("swapped", [i ^ 1 for i in range(48)]),
            ("none", [48] * 48),
        ]:
            probs = [forecasts[k, f][0] for k in indices]
            rec[key] = {
                "loss": mean(loss(p, y) for p, y in zip(probs, labels)),
                "correct": sum(top(p) == y for p, y in zip(probs, labels)),
                "predictions": dict(Counter(c.LABELS[top(p)] for p in probs)),
            }
        check(
            abs(rec["swapped"]["loss"] - rec["true"]["loss"] - rec["gain"]) < 1e-12,
            "Gain mismatch",
        )
        frames.append(rec)
    rng = random.Random(71005)
    d = [b["transfer"] for b in bundles]
    means = sorted(sum(rng.choices(d, k=24)) / 24 for _ in range(20000))
    varied = sum(len(set(b["classes"])) > 1 for b in bundles)
    absmean = mean(map(abs, d))
    return {
        "summary": {
            "labels": dict(Counter(c.LABELS[y] for y in labels)),
            "controls": dict(Counter(c.LABELS[y] for y in controls)),
            "discordant": varied,
            "always_stable_correct": labels.count(1),
            "hits": [sum(r[j]["hits"].count("1") for r in obs) for j in range(5)],
            "self_minus_anonymous_gain_by_format": [
                mean(b["interactions"][k] for b in bundles) for k in range(2)
            ],
            "gain_by_format": [
                mean([frames[j]["gain"], frames[j + 1]["gain"]]) for j in (0, 2)
            ],
            "scripted_minus_direct_gain": mean(d),
            "sd": stdev(d),
            "interval": [means[499], means[19499]],
            "mean_absolute": absmean,
            "class_check": varied >= 8,
            "stable_loss": mean(loss([0, 1, 0], y) for y in labels),
            "frames": frames,
        },
        "bundles": bundles,
    }


def export():
    plan, forecasts, obs = read()
    for i, items in enumerate(c.inputs()):
        sources = [2 * i, 2 * i + 1]
        print(
            json.dumps(
                {
                    "bundle": i,
                    "discovery": [items[:4], items[4:8]],
                    "evaluation": items[8:],
                    "selected": [plan["selected"][k] for k in sources],
                    "random": [c.control(plan["selected"][k], k) for k in sources],
                    "hints": [plan["hints"][k] for k in sources],
                    "predictions": [
                        [forecasts[k, f][0] for f in range(4)] for k in sources + [48]
                    ],
                    "observations": dict(
                        zip(
                            ["clean", "left", "right", "random_left", "random_right"],
                            obs[i],
                        )
                    ),
                }
            )
        )


if __name__ == "__main__":
    if "--export" in sys.argv:
        export()
    else:
        print(json.dumps(scores(), indent=2, allow_nan=False))
