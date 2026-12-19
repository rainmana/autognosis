"""Recover and independently verify AG-008. No third-party dependencies."""

import base64
import json
import math
import struct
import sys
import zlib
from pathlib import Path

from rank_stats import ROOT, analyze, design, r

STUDY = ROOT / "research/AG-008"
COMMIT = "81fe9e55ef322a4a717513a411a13aced7319bfe"


def recover(log, destination):
    lines = Path(log).read_text().splitlines()
    files = {}
    for name in ("columns", "items", "record"):
        parts = {}
        for line in lines:
            if line.startswith("AG8 " + name + " "):
                _, _, i, s = line.split()
                r.check(parts.setdefault(int(i), s) == s, "Chunk changed")
        locks = {
            tuple(line.split()[2:])
            for line in lines
            if line.startswith("LOCK " + name + " ")
        }
        r.check(len(locks) == 1, "Missing or conflicting " + name + " lock")
        n, h = locks.pop()
        r.check(
            sorted(parts) == list(range(0, int(n), 760)), "Missing " + name + " chunks"
        )
        s = "".join(parts[i] for i in sorted(parts))
        data = zlib.decompress(base64.b64decode(s, validate=True))
        r.check(len(s) == int(n) and r.digest(data) == h, "Digest mismatch")
        files[name] = data
    record = json.loads(files["record"])
    m = record["meta"]
    line = f"FORECAST {m['forecast']} {m['columns']}"
    r.check(
        line in lines
        and lines.index(line)
        < lines.index(
            "AG8 columns 0 "
            + next(x.split()[3] for x in lines if x.startswith("AG8 columns 0 "))
        ),
        "Forecast lock",
    )
    destination.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        if name == "record":
            (destination / "record.json").write_bytes(data)
        else:
            (destination / (name + ".zlib")).write_bytes(zlib.compress(data, 9))


def check_inputs():
    import calibrate
    import transfer

    prior = {
        q for study in (transfer, calibrate) for row in study.inputs() for q, t in row
    }
    new = [q for s in r.SEEDS for row in r.inputs(s) for q, t in row]
    r.check(
        len(new) == len(set(new)) == 20480 and not prior.intersection(new), "Overlap"
    )


def read(seed, folder=None):
    d = folder or STUDY / str(seed)
    record = json.loads((d / "record.json").read_bytes())
    m = record["meta"]
    r.check(
        m["seed"] == seed
        and m["checks"]
        and m["start"] < m["forecast_time"] < m["finished"],
        "Ordering",
    )
    r.check(
        m["commit"] == COMMIT
        and m["runner"] == r.digest(Path(r.__file__).read_bytes())
        and m["revision"] == r.REV,
        "Source",
    )
    lock = json.dumps(
        [record["hints"], record["preds"]], separators=(",", ":")
    ).encode()
    r.check(r.digest(lock) == m["forecast"], "Forecast")
    ids = zlib.decompress((d / "columns.zlib").read_bytes())
    items = zlib.decompress((d / "items.zlib").read_bytes())
    r.check(r.digest(ids) == m["columns"] and r.digest(items) == m["logp"], "Raw data")
    columns = list(struct.iter_unpack("<189H", ids))
    rows = list(struct.iter_unpack("<72f", items))
    r.check(len(rows) == r.N and len(columns) == 2 * r.N, "Count")
    for c in columns:
        r.check(sorted(set(c)) == list(c) and c[-1] < 18944, "Columns")
    for i, row in enumerate(rows):
        r.check(all(math.isfinite(v) and v <= 0 for v in row), "Log probabilities")
        for j in range(6):
            observed = math.fsum(row[12 * j : 12 * (j + 1)])
            r.check(
                math.isclose(
                    observed, record["sums"][6 * i + j], abs_tol=1e-12, rel_tol=1e-13
                ),
                "Panel sums",
            )
    return record, columns, rows


def summary():
    check_inputs()
    runs = []
    for seed in r.SEEDS:
        record, _columns, rows = read(seed)
        result = analyze(record)
        wins = 0
        for i, row in enumerate(rows):
            baseline = row[:24]
            differences = [
                math.fsum(x - y for x, y in zip(row[j : j + 24], baseline, strict=True))
                / 24
                for j in (24, 48)
            ]
            wins += record["preds"][i] * (differences[0] - differences[1]) > 0
        r.check(wins == result["wins"], "Independent count")
        runs.append(result)
    return {
        "design": design(),
        "samples": runs,
        "replicated": all(x["pass"] for x in runs),
    }


def export():
    check_inputs()
    for seed in r.SEEDS:
        record, c, rows = read(seed)
        for i, bundle in enumerate(r.inputs(seed)):
            yield {
                "seed": seed,
                "pair": i,
                "discovery": [bundle[:4], bundle[4:8]],
                "evaluation": bundle[8:],
                "columns": c[2 * i : 2 * i + 2],
                "hints": record["hints"][2 * i : 2 * i + 2],
                "forecast": record["preds"][i],
                "logp": {
                    k: rows[i][24 * j : 24 * j + 24]
                    for j, k in enumerate(("clean", "left", "right"))
                },
            }


if __name__ == "__main__":
    if sys.argv[1:2] == ["--import"]:
        recover(sys.argv[2], Path(sys.argv[3]))
    elif sys.argv[1:] == ["--export"]:
        for data in export():
            print(json.dumps(data, allow_nan=False))
    else:
        print(json.dumps(summary(), indent=2, allow_nan=False))
