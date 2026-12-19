"""Rebuild and audit the six-checkpoint GPU release with the standard library."""

import argparse
import base64
import hashlib
import json
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from analyze import ingest, summarize, SIZES, validate

SEEDS = [73, 173, 273]


def key(r):
    return r["size"], r["seed"], r["block"], r["factor"]


def read_followup(path, kind):
    parts = defaultdict(dict)
    checks = {}
    data = []
    marker = "CHECKED" if kind == "SELF" else "ORDERDONE"
    for line in path.read_text().splitlines():
        if line.startswith("{"):
            data.append(json.loads(line))
        elif line.startswith(kind + " "):
            _, s, j, chunk = line.split()
            parts[s][int(j)] = chunk
        elif line.startswith(marker + " "):
            _, s, *vals = line.split()
            checks[s] = list(map(int, vals))
    for s, chunks in parts.items():
        enc = "".join(x for j, x in sorted(chunks.items()))
        rows = json.loads(zlib.decompress(base64.b64decode(enc, validate=True)))
        check = [len(enc)]
        if kind == "SELF":
            check.extend(
                [
                    sum(r["hit"] for r in rows),
                    sum(r["result"]["observed"] == "stable" for r in rows),
                ]
            )
        else:
            check.append(len(rows))
        if check != checks[s] or any(r["size"] != s for r in rows):
            raise ValueError("Invalid follow-up data")
        data.extend(rows)
    return data


def verify(rows, digests):
    omit = {
        "target",
        "control",
        "actual",
        "baseline_hits",
        "target_hits",
        "control_hits",
    }
    expected = {(s, seed) for s in SIZES for seed in SEEDS}
    if (
        len(rows) != 486
        or {(r["size"], r["seed"]) for r in rows} != expected
        or any(r["n"] != 12 for r in rows)
    ):
        raise ValueError("Incomplete six-model grid")
    for s, seed in expected:
        subset = [
            {k: v for k, v in row.items() if k not in omit}
            for row in rows
            if (row["size"], row["seed"]) == (s, seed)
        ]
        digest = hashlib.sha256(json.dumps(subset, sort_keys=True).encode()).hexdigest()
        if digest != digests[s, seed]:
            raise ValueError(f"Forecast digest failed for {s}, {seed}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("controlled", type=Path)
    p.add_argument("autonomous", type=Path)
    p.add_argument("orders", type=Path)
    p.add_argument("--digests", type=Path, help="Required if controlled is JSONL")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rows = ingest([a.controlled])
    hashes = {}
    for line in (a.digests or a.controlled).read_text().splitlines():
        if line.startswith("PRECOMMIT "):
            _, s, seed, digest = line.split()
            hashes[s, int(seed)] = digest
    verify(rows, hashes)
    agency = read_followup(a.autonomous, "SELF")
    if len(agency) != 30 or {(r["size"], r["round"]) for r in agency} != {
        (s, i) for s in SIZES for i in range(1, 6)
    }:
        raise ValueError("Missing autonomous rounds")
    orders = read_followup(a.orders, "ORDERS")
    index = {key(r): r for r in orders}
    if len(orders) != 486 or set(index) != {key(r) for r in rows}:
        raise ValueError("Unpaired order checks")
    for o in orders:
        if set(o) != {
            "size",
            "seed",
            "block",
            "factor",
            "blind",
            "informed",
            "blind_p",
            "informed_p",
            "blind_votes",
            "informed_votes",
        }:
            raise ValueError("Unexpected fields")
        for k in ["informed_votes", "blind_votes"]:
            if len(o[k]) != 6 or set(o[k]) - set("012"):
                raise ValueError("Invalid votes")
    balanced = validate([{**r, **index[key(r)]} for r in rows])
    summary = summarize(rows)
    for item, other in zip(summary, summarize(balanced)):
        s = item["size"]
        selected = [r for r in rows if r["size"] == s]
        item["stable_sensitivity"] = {
            str(t): sum(abs(r["target"]) <= t for r in selected)
            for t in (0.01, 0.025, 0.05, 0.1)
        }
        item["target_larger_than_random"] = sum(
            abs(r["target"]) > abs(r["control"]) for r in selected
        )
        item["nonstable_hits"] = sum(
            r["actual"] != "stable" and r["actual"] == r["informed"] for r in selected
        )
        item["letters"] = dict(
            Counter("ABC"[r["order"].index(r["informed"])] for r in selected)
        )
        item["counterbalanced"] = {
            k: other[k] for k in ["informed", "blind", "brier_gain", "gain_interval"]
        }
        item["counterbalanced"]["changed_across_orders"] = sum(
            len(set(index[key(r)]["informed_votes"])) > 1 for r in selected
        )
        auto = [r for r in agency if r["size"] == s]
        item["autonomous"] = {
            "hits": sum(r["hit"] for r in auto),
            "stable": sum(r["result"]["observed"] == "stable" for r in auto),
        }
    d = a.output
    d.mkdir(parents=True, exist_ok=False)
    for filename, values in [
        ("trials", rows),
        ("autonomous", agency),
        ("orders", orders),
    ]:
        (d / (filename + ".jsonl")).write_text(
            "".join(json.dumps(r, allow_nan=False) + "\n" for r in values)
        )
    (d / "digests.txt").write_text(
        "".join(
            f"PRECOMMIT {s} {seed} {hashes[s, seed]}\n" for s in SIZES for seed in SEEDS
        )
    )
    (d / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Verified 18 digests, 486 paired forecasts and 30 autonomous rounds.")


if __name__ == "__main__":
    main()
