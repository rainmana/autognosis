"""AG-006. Import a job log, replay scoring or print prompts. Standard library only."""

import base64
import hashlib
import json
import math
import string
import struct
import sys
import zlib
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scaling"))
import positive as p

STUDY = ROOT / "research/AG-006"


def recover(log, dest):
    dest.mkdir(parents=True, exist_ok=False)
    lines = log.read_text().splitlines()
    for k in p.REVS:
        chunks = {}
        for line in lines:
            if line.startswith("AG5 " + k + " "):
                _, _, offset, chunk = line.split()
                p.check(
                    chunks.setdefault(int(offset), chunk) == chunk, "Conflicting chunks"
                )
        locks = {
            tuple(line.split()[2:])
            for line in lines
            if line.startswith("LOCK " + k + " ")
        }
        p.check(len(locks) == 1, "Missing lock")
        n, h = locks.pop()
        p.check(sorted(chunks) == list(range(0, int(n), 760)), "Missing chunks")
        payload = "".join(chunks[i] for i in sorted(chunks))
        p.check(len(payload) == int(n), "Length")
        raw = zlib.decompress(base64.b64decode(payload, validate=True))
        p.check(hashlib.sha256(raw).hexdigest() == h, "Digest")
        (dest / (k + ".json")).write_bytes(raw)


def winner(probs):
    return p.LABELS[probs.index(max(probs))]


def score(size, export=False):
    x = json.loads((STUDY / (size + ".json")).read_text())
    p.check(
        x["meta"]["runner"]
        == hashlib.sha256(Path(p.__file__).read_bytes()).hexdigest(),
        "Runner",
    )
    p.check(x["meta"]["revision"] == p.REVS[size], "Revision")
    out = {}
    for arm in p.ARMS:
        r = x["records"][arm]
        floats = struct.unpack("<504f", base64.b64decode(r["raw"], validate=True))
        p.check(len(r["lengths"]) == 126, "Lengths")
        gen = x["replies"].get(arm)
        if gen:
            p.check(len(gen["text"]) == len(gen["tokens"]) == 21, "Generation")
        items = []
        for i, v in enumerate(p.CASES):
            truth = p.truth(v)
            response = gen["text"][i] if gen else None
            probs = []
            masses = []
            for j, o in enumerate(p.ORDERS):
                idx = i * 6 + j
                a, b, c, m = floats[idx * 4 : idx * 4 + 4]
                p.check(
                    all(math.isfinite(z) for z in [a, b, c]) and 0 < m <= 1 + 2**-23,
                    "Bad logits or mass",
                )
                weights = [math.exp(z - max(a, b, c)) for z in [a, b, c]]
                probs.append([weights[o.index(l)] / sum(weights) for l in p.LABELS])
                masses.append(
                    min(m, 1.0)
                )  # One float32 ULP allowed. Exports retain raw mass.
                if export:
                    print(
                        json.dumps(
                            {
                                "size": size,
                                "arm": arm,
                                "case": v,
                                "order": o,
                                "messages": p.chat(arm, v, o, response),
                                "length": r["lengths"][idx],
                                "abc": [a, b, c],
                                "mass": m,
                                "p": probs[-1],
                            }
                        )
                    )
            avg = [mean(col) for col in zip(*probs, strict=True)]
            t = {
                "case": v,
                "truth": truth,
                "pred": winner(avg),
                "correct": winner(avg) == truth,
                "mass": mean(masses),
                "sensitive": len({winner(z) for z in probs}) > 1,
                "brier": sum(
                    (q - (truth == label)) ** 2 for q, label in zip(avg, p.LABELS)
                ),
                "p": avg,
            }
            if gen:
                first = (response.lower().split() or [""])[0].strip(
                    string.punctuation + "“”‘’"
                )
                t.update(
                    first=first, valid=first in p.LABELS, initial_correct=first == truth
                )
            items.append(t)
        nums = items[3:]

        def count(rows, key):
            return sum(row[key] for row in rows)

        summary = {
            "named": count(items[:3], "correct"),
            "numeric": count(nums, "correct"),
            "per_class": [
                count([row for row in nums if row["truth"] == l], "correct")
                for l in p.LABELS
            ],
            "mass": mean(t["mass"] for t in nums),
            "brier": mean(t["brier"] for t in nums),
            "order_sensitive": count(nums, "sensitive"),
            "mean_length": mean(r["lengths"][18:]),
        }
        if gen:
            summary.update(
                initial_named=count(items[:3], "initial_correct"),
                initial_numeric=count(nums, "initial_correct"),
                invalid_numeric=18 - count(nums, "valid"),
                corrected=sum(t["correct"] and not t["initial_correct"] for t in nums),
                lost=sum(t["initial_correct"] and not t["correct"] for t in nums),
            )
        summary["ready"] = (
            summary["named"] == 3
            and summary["numeric"] >= 15
            and min(summary["per_class"]) >= 4
            and summary["mass"] >= 0.8
        )
        out[arm] = {"summary": summary, "items": items}
    return out


if __name__ == "__main__":
    if len(sys.argv) == 3:
        recover(Path(sys.argv[1]), Path(sys.argv[2]))
    elif "--export" in sys.argv:
        for size in p.REVS:
            score(size, True)
    else:
        print(json.dumps({s: score(s) for s in p.REVS}, indent=2, allow_nan=False))
