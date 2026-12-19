"""Read standalone JSONL or reconstruct compressed records from HF Jobs logs."""

import argparse
import base64
import json
import math
import random
import re
import zlib
from collections import defaultdict
from pathlib import Path
from statistics import mean

LABELS = ["lower", "stable", "higher"]
SIZES = ["0.5", "1.5", "3", "7", "14", "27"]


def ingest(paths):
    chunks = defaultdict(dict)
    verified = {}
    rows = []
    for path in paths:
        for line in path.read_text(encoding="utf8").splitlines():
            if line.startswith("{"):
                rows.append(json.loads(line))
            elif match := re.search(
                r"AGDATA ([\d.]+) (\d+) (\d+) ([a-zA-Z0-9+/=]+)", line
            ):
                s, seed, offset, part = match.groups()
                chunks[s, int(seed)][int(offset)] = part
            elif match := re.search(
                r"VERIFIED ([\d.]+) (\d+) (\d+) (\d+) (\d+) (\d+)", line
            ):
                s, seed, length, i, b, c = match.groups()
                verified[s, int(seed)] = list(map(int, [length, i, b, c]))
    for key, parts in chunks.items():
        text = "".join(v for _, v in sorted(parts.items()))
        if key not in verified or len(text) != verified[key][0]:
            raise ValueError(f"Incomplete job log {key}")
        data = json.loads(zlib.decompress(base64.b64decode(text, validate=True)))
        if any((r["size"], r["seed"]) != key for r in data):
            raise ValueError("Mismatched checkpoint")
        if verified[key][1:] != [
            sum(r[k] == r["actual"] for r in data) for k in ["informed", "blind"]
        ] + [sum(r["actual"] == "stable" for r in data)]:
            raise ValueError("Verification count mismatch")
        rows.extend(data)
    return validate(rows)


def validate(rows):
    groups = defaultdict(dict)
    for row in rows:
        key = row["size"], row["seed"], row["n"]
        item = row["block"], row["factor"]
        if item in groups[key] and groups[key][item] != row:
            raise ValueError("Conflicting duplicates")
        groups[key][item] = row
    final = []
    for key, grid in sorted(groups.items(), key=lambda g: (float(g[0][0]), g[0][1])):
        if set(grid) != {(b, f) for b in range(9) for f in (0.0, 0.5, 1.25)}:
            raise ValueError(f"Incomplete grid {key} ({len(grid)}/27)")
        for item, r in sorted(grid.items()):
            if (
                r["size"] not in SIZES
                or r["task"] != ["recall", "copy", "addition"][item[0] // 3]
            ):
                raise ValueError("Unexpected model or task")
            d = r["target"]
            if not math.isfinite(d) or r["actual"] != (
                "lower" if d < -0.05 else "higher" if d > 0.05 else "stable"
            ):
                raise ValueError("Outcome label mismatch")
            for k in ["blind", "informed"]:
                p = r[k + "_p"]
                if (
                    len(p) != 3
                    or not abs(sum(p) - 1) < 1e-5
                    or min(p) < 0
                    or r[k] not in LABELS
                ):
                    raise ValueError("Invalid ballot")
            final.append(r)
    if not final:
        raise ValueError("No observations")
    return final


def stats(rows):
    def brier(row, key):
        return sum(
            (p - int(row["actual"] == c)) ** 2 for p, c in zip(row[key + "_p"], LABELS)
        )

    def hits(k):
        return sum(r[k] == r["actual"] for r in rows)

    pairs = defaultdict(list)
    for row in rows:
        pairs[row["seed"], row["block"]].append(
            brier(row, "blind") - brier(row, "informed")
        )
    vals = [mean(v) for v in pairs.values()]
    rng = random.Random(150)
    draws = sorted(sum(rng.choices(vals, k=len(vals))) / len(vals) for _ in range(5000))
    return {
        "trials": len(rows),
        "informed": hits("informed"),
        "blind": hits("blind"),
        "stable": sum(r["actual"] == "stable" for r in rows),
        "lower": sum(r["actual"] == "lower" for r in rows),
        "higher": sum(r["actual"] == "higher" for r in rows),
        "brier_gain": round(mean(vals), 6),
        "gain_interval": [round(draws[125], 6), round(draws[4874], 6)],
        "target_abs": round(mean(abs(r["target"]) for r in rows), 6),
        "random_abs": round(mean(abs(r["control"]) for r in rows), 6),
    }


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["size"], r["n"])].append(r)
    return [
        {"size": s, "items": n, "seeds": sorted({r["seed"] for r in v}), **stats(v)}
        for (s, n), v in groups.items()
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", type=Path, nargs="+")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    rows = ingest(args.inputs)
    summary = summarize(rows)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "trials.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in rows)
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
