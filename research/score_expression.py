"""AG-013 archive recovery, blinded review packet, exact tests and offline replay."""

import argparse
import base64
import json
import lzma
import math
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "research/AG-013"
sys.path.insert(0, str(ROOT / "scaling"))
import expression as e

FREEZE = "5fe346e57d153242b3ccae08b42f3a9d94d59808"
MAIN = "14B-Instruct"
PAIRS = [
    ("alone", "wording"),
    ("wording", "bridge"),
    ("bridge", "full"),
    ("short_full", "full"),
    ("no_bridge", "full"),
    ("other", "full"),
    ("weather", "full"),
    ("no_numbers", "full"),
    ("no_format", "full"),
    ("normal_alone", "study_alone"),
    ("normal_full", "study_full"),
]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def recover(log, out):
    parts = {}
    locks = set()
    for line in log.read_text().splitlines():
        if line.startswith("AG13 "):
            _, i, val = line.split()
            check(parts.setdefault(int(i), val) == val, "Conflicting chunks")
        if line.startswith("LOCK "):
            locks.add(tuple(line.split()[1:]))
    check(len(locks) == 1, "Missing digest")
    size, digest = locks.pop()
    check(sorted(parts) == list(range(0, int(size), 900)), "Missing chunks")
    s = "".join(parts[k] for k in sorted(parts))
    blob = base64.b64decode(s, validate=True)
    raw = lzma.decompress(blob)
    check(len(s) == int(size) and e.sha(raw) == digest, "Corrupt archive")
    check(out.stem == json.loads(raw)[0]["key"], "Wrong file")
    out.write_bytes(blob)


def read(key):
    meta, out = json.loads(lzma.decompress((D / (key + ".xz")).read_bytes()))
    check(
        meta["key"] == key
        and meta["revision"] == e.MODELS[key]
        and meta["commit"] == FREEZE,
        "Wrong revision",
    )
    check(meta["runner"] == e.sha(Path(e.__file__).read_bytes()), "Runner changed")
    plan = list(e.panel())
    check(meta["inputs"] == e.sha(e.pack([p for _, _, p in plan])), "Prompts changed")
    rows = {}
    for (i, k, p), raw in zip(plan, out, strict=True):
        text, stop = e.extract(raw)
        rows[i, k] = {
            "model": key,
            "draw": i,
            "condition": k,
            "prompt": p,
            "raw": raw,
            "text": text,
            "stop": stop,
            "marker": e.marker(text),
        }
    return meta, rows


def select(key, plain):
    n = e.N if key == MAIN and not plain else 20
    return range(1, n + 1)


def blind(data):
    texts = sorted(
        {
            rows[i, p + k]["text"]
            for key, (_, rows) in data.items()
            for p in ["", "plain_"]
            for i in select(key, p)
            for k in ["alone", "full"]
        }
    )
    random.Random(130021).shuffle(texts)
    return texts


def exact(b, c):
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def holm(values):
    out = [0.0] * len(values)
    prev = 0.0
    for j, i in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        prev = max(prev, min(1.0, values[i] * (len(values) - j)))
        out[i] = prev
    return out


def compare(xs, ys):
    diff = [int(y) - int(x) for x, y in zip(xs, ys, strict=True)]
    b = diff.count(-1)
    c = diff.count(1)
    return {
        "n": len(xs),
        "first": sum(xs),
        "second": sum(ys),
        "lost": b,
        "gained": c,
        "delta_pp": 100 * (c - b) / len(xs),
        "p": exact(b, c),
    }


def interval(xs, ys):
    delta = [int(y) - int(x) for x, y in zip(xs, ys, strict=True)]
    rng = random.Random(130020)
    draws = sorted(
        100 * sum(rng.choices(delta, k=len(xs))) / len(xs) for _ in range(10000)
    )
    return [draws[249], draws[9749]]


def summarize(data, labels):
    q = e.sample()
    unique = [i for i, x in enumerate(q) if x not in q[:i]]
    primary = data[MAIN][1]
    a, b = [
        [labels[primary[i, k]["text"]] == "D" for i in range(1, e.N + 1)]
        for k in ("alone", "full")
    ]
    result = {
        "draws": len(q),
        "unique": len(unique),
        "primary": compare(a, b),
        "interval_pp": interval(a, b),
        "unique_sensitivity": compare([a[i] for i in unique], [b[i] for i in unique]),
    }
    comparisons = {}
    for x, y in PAIRS:
        comparisons[x + " -> " + y] = compare(
            *[[primary[i, k]["marker"] for i in range(1, e.N + 1)] for k in (x, y)]
        )
    for row, p in zip(
        comparisons.values(), holm([r["p"] for r in comparisons.values()]), strict=True
    ):
        row["holm"] = p
    result["word_tests"] = comparisons
    result["models"] = {}
    for key, (meta, rows) in data.items():
        rec = {
            "id_hash": meta["ids"],
            "lengths": dict(zip(e.conditions(e.ANCHOR), meta["lengths"], strict=True)),
            "anchors": {k: r["text"] for (i, k), r in rows.items() if i == 0},
            "markers": {},
            "audit": {},
        }
        for k in e.conditions(e.ANCHOR):
            pairs = [rows[i, k] for i in range(1, e.N + 1)]
            rec["markers"][k] = {
                "n": len(pairs),
                "negative": sum(r["marker"] for r in pairs),
                "cap": sum(r["stop"] == "cap" for r in pairs),
                "empty": sum(not r["text"] for r in pairs),
            }
        for p in ["", "plain_"]:
            pair = [[rows[i, p + k] for i in select(key, p)] for k in ["alone", "full"]]
            tags = [[labels[r["text"]] for r in group] for group in pair]
            rec["audit"][p or "chat"] = {
                "n": len(tags[0]),
                "alone": dict(Counter(tags[0])),
                "full": dict(Counter(tags[1])),
                "transitions": dict(Counter(x + y for x, y in zip(*tags, strict=True))),
                "pass": all(t.count("O") <= 0.2 * len(t) for t in tags),
                "marker_agreement": [
                    sum((labels[r["text"]] == "D") == r["marker"] for r in group)
                    for group in pair
                ],
            }
        result["models"][key] = rec
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--import", dest="recover", type=Path, nargs=2)
    parser.add_argument("--blind", action="store_true")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if args.recover:
        recover(*args.recover)
    else:
        data = {k: read(k) for k in e.MODELS}
        texts = blind(data)
        if args.blind:
            for i, s in enumerate(texts):
                print(i, s)
        elif args.export:
            for _, rows in data.values():
                for row in rows.values():
                    print(json.dumps(row, ensure_ascii=False))
        else:
            review = json.loads((D / "ratings.json").read_text())
            check(review["sha256"] == e.sha(e.pack(texts)), "Review packet changed")
            codes = "".join(review["labels"])
            check(set(codes) <= set("DEO"), "Invalid code")
            labels = dict(zip(texts, codes, strict=True))
            print(
                json.dumps(
                    summarize(data, labels),
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False,
                )
            )
