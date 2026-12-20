"""AG-011. Offline paired scoring, complete-case diagnostics and JSONL export."""

import argparse
import base64
import json
import lzma
import random
import re
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "research/AG-011"
sys.path.insert(0, str(ROOT / "scaling"))
import compare_stages as c
import marin_control as m

QWEN = "2e4ccfd8775bccee7d3b5b8679ff04e7b900556a"
MARIN = "70a95225af8288d5ca932e83da9aa4a5250bcc60"
SUP = "Marin-32B"
CUES = ("direct", "comparison")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def recover(log, out):
    parts = {}
    locks = set()
    for line in log.read_text().splitlines():
        if line.startswith("AG11 "):
            _, j, part = line.split()
            check(parts.setdefault(int(j), part) == part, "Conflicting chunks")
        if line.startswith("LOCK "):
            locks.add(tuple(line.split()[1:]))
    check(len(locks) == 1, "Missing seal")
    n, digest = locks.pop()
    check(sorted(parts) == list(range(0, int(n), 760)), "Missing bytes")
    raw = "".join(parts[k] for k in sorted(parts))
    packed = base64.b64decode(raw, validate=True)
    check(len(raw) == int(n) and c.digest(lzma.decompress(packed)) == digest, "Digest")
    with out.open("xb") as f:
        f.write(packed)


def stratum(a, b):
    if a * b < 0:
        return "mixed"
    return ("positive" if a > 0 else "negative") + (
        "_close" if abs(a - b) < 1000 else "_wide"
    )


def weaker(text, complete):
    # Independently inspect the last nonblank line. A bare letter also qualifies.
    if not complete or not text.strip():
        return None
    token = text.strip().splitlines()[-1].strip().removeprefix("Answer:").strip()
    return token if token in ("A", "B") else None


def inequality(line, values):
    match = re.fullmatch(r"\s*([+-]?\d+\.\d{6})\s*([<>])\s*([+-]?\d+\.\d{6})\s*", line)
    if not match:
        return "unrecognized"
    a, b = [int(match[i].replace(".", "")) for i in (1, 3)]
    if sorted([a, b]) != sorted(values):
        return "changed_values"
    return "correct" if (a > b) == (match[2] == ">") else "incorrect"


def unpack(key):
    d = json.loads(lzma.decompress((D / (key + ".xz")).read_bytes()))
    supp = key == SUP
    name = "marin-community/marin-32b-base" if supp else "Qwen/Qwen2.5-" + key
    source = m.build().encode() if supp else Path(c.__file__).read_bytes()
    check(
        d["key"] == key
        and d["name"] == name
        and d["revision"] == (m.REV if supp else c.MODELS[key]),
        "Model",
    )
    check(
        d["runner"] == c.digest(source) and d["commit"] == (MARIN if supp else QWEN),
        "Code",
    )
    ins, outputs = d.pop("inputs"), d.pop("results")
    check(len(ins) == len(outputs) == 512 and d["start"] < d["end"], "Coverage")
    d["input_sha256"] = c.digest(json.dumps(ins, separators=(",", ":")).encode())
    pairs = list(c.cases())
    records = []
    for i, (prompt, ids, (seq, raw, reason)) in enumerate(
        zip(c.prompts(), ins, outputs, strict=True)
    ):
        compare = i >= 256
        case = (i % 256) // 4
        a, b = pairs[case]
        layout = i % 4
        truth = ("AB" if layout < 2 else "BA")[int(b > a)]
        check(
            0 < len(seq) <= c.LIMIT and reason in ("cap", "eos", "line"), "Generation"
        )
        check(
            (reason == "eos") == (seq[-1] == d["eos"]) and d["eos"] not in seq[:-1],
            "Stop",
        )
        check(
            (reason == "line") == (raw.count("\n") >= 1 + int(compare))
            and (reason != "cap" or len(seq) == c.LIMIT),
            "Boundary",
        )
        reply = raw.removesuffix(d["eos_text"]) if reason == "eos" else raw
        result = c.label(reply, compare, reason != "cap")
        relaxed = weaker(reply, reason != "cap")
        records.append(
            {
                "model": key,
                "index": i,
                "case": case,
                "layout": layout,
                "cue": CUES[int(compare)],
                "values": [a, b],
                "stratum": stratum(a, b),
                "prompt": prompt,
                "inputs": ids,
                "output": seq,
                "raw": raw,
                "reason": reason,
                "truth": truth,
                "choice": result,
                "correct": result == truth,
                "relaxed": relaxed,
                "comparison": inequality(reply.split("\n")[0], (a, b))
                if compare
                else None,
            }
        )
    return d, records


def swaps(group, mask):
    changes = valid = 0
    for i, x in enumerate(group):
        if i & mask:
            continue
        y = group[i ^ mask]
        check(x["case"] == y["case"], "Pair")
        if x["choice"] and y["choice"]:
            valid += 1
            changes += x["correct"] != y["correct"]
    return {"changes": changes, "comparable": valid, "missing": 128 - valid}


def summarize(g):
    hits = sum(r["correct"] for r in g)
    valid = sum(r["choice"] is not None for r in g)
    out = {
        "valid": valid,
        "hits": hits,
        "eligible": hits >= 231 and valid >= 244,
        "all_four": sum(
            all(r["correct"] for r in g[j : j + 4]) for j in range(0, 256, 4)
        ),
        "A": sum(r["choice"] == "A" for r in g),
        "cap": sum(r["reason"] == "cap" for r in g),
        "relaxed_hits": sum(r["relaxed"] == r["truth"] for r in g),
        "disagree": sum(r["relaxed"] != r["choice"] for r in g),
        "row": swaps(g, 1),
        "label": swaps(g, 2),
        "by_stratum": {
            s: {
                "hits": sum(r["correct"] for r in g if r["stratum"] == s),
                "n": sum(r["stratum"] == s for r in g),
            }
            for s in sorted({r["stratum"] for r in g})
        },
    }
    if g[0]["cue"] == "comparison":
        out["inequality"] = {
            name: sum(r["comparison"] == name for r in g)
            for name in ["correct", "incorrect", "changed_values", "unrecognized"]
        }
        out["right_inequality_wrong_answer"] = sum(
            r["comparison"] == "correct" and not r["correct"] for r in g
        )
    return out


def difference(g, h):
    bins = {}
    for i in range(0, 256, 4):
        k = g[i]["stratum"]
        check(
            g[i]["case"] == h[i]["case"] and k == h[i]["stratum"], "Bootstrap alignment"
        )
        bins.setdefault(k, []).append(
            sum(g[j]["correct"] - h[j]["correct"] for j in range(i, i + 4))
        )
    rng = random.Random(c.SEED)
    draws = sorted(
        sum(sum(rng.choices(v, k=len(v))) for v in bins.values()) / 256
        for _ in range(10000)
    )
    return [
        mean(int(a["correct"]) - int(b["correct"]) for a, b in zip(g, h, strict=True)),
        draws[249],
        draws[9749],
    ]


def score(export=False):
    groups = {}
    report = {"checkpoints": {}, "contrasts": {}}
    for key in (*c.MODELS, SUP):
        meta, data = unpack(key)
        if export:
            for r in data:
                print(json.dumps(r, ensure_ascii=False))
            continue
        a, b = data[:256], data[256:]
        groups[key] = [a, b]
        report["checkpoints"][key] = {
            "meta": meta,
            "direct": summarize(a),
            "comparison": summarize(b),
            "comparison_minus_direct": difference(b, a),
        }
    if export:
        return
    for key, control in [
        ("7B-Instruct", "7B"),
        ("14B-Instruct", "14B"),
        ("14B", "7B"),
        ("14B-Instruct", "7B-Instruct"),
    ]:
        report["contrasts"][key + " minus " + control] = {
            cue: difference(groups[key][i], groups[control][i])
            for i, cue in enumerate(CUES)
        }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--import", dest="recover", type=Path, nargs=2)
    cli.add_argument("--export", action="store_true")
    args = cli.parse_args()
    if args.recover:
        recover(*args.recover)
    else:
        score(args.export)
