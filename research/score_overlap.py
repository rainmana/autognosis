"""AG-012. Reconstruct the prompts, validate seals and score paired forecasts."""

import argparse
import base64
import json
import lzma
import math
import random
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "research/AG-012"
sys.path.insert(0, str(ROOT / "scaling"))
import overlap as o
from overlap import check

FREEZE = "84361b39073766ad7d9a9153b27b089c4cfd4f04"


def recover(log, out):
    parts = {}
    lines = log.read_text().splitlines()
    for line in lines:
        if line.startswith("AG12 "):
            _, i, s = line.split()
            check(parts.setdefault(int(i), s) == s, "Conflicting log data")
    seals = {tuple(s.split()[1:]) for s in lines if s.startswith("LOCK ")}
    check(len(seals) == 1, "Missing lock")
    n, digest = seals.pop()
    check(sorted(parts) == list(range(0, int(n), 760)), "Missing chunks")
    raw = "".join(parts[i] for i in sorted(parts))
    blob = base64.b64decode(raw, validate=True)
    decoded = lzma.decompress(blob)
    check(len(raw) == int(n) and o.sha(decoded) == digest, "Lock mismatch")
    seal = "FORECAST " + json.loads(decoded)[0]["seal"]
    check(
        lines.index(seal)
        < next(i for i, x in enumerate(lines) if x.startswith("AG12 ")),
        "Order",
    )
    with out.open("xb") as f:
        f.write(blob)


def gap(row, rounded=False):
    clean, left, right = row
    check(all(len(x) == 12 and all(math.isfinite(v) for v in x) for x in row), "Panel")
    values = [mean(y - z for y, z in zip(x, clean, strict=True)) for x in (left, right)]
    if rounded:
        values = [float(f"{x:+.6f}") for x in values]
    return values[0] - values[1]


def letter(value, j):
    if not value:
        return None
    return ("AB" if j < 2 else "BA")[int(value < 0)]


def load(key):
    meta, plan, held = json.loads(lzma.decompress((D / (key + ".xz")).read_bytes()))
    check(
        meta["key"] == key
        and meta["revision"] == o.MODELS[key]
        and meta["commit"] == FREEZE,
        "Revision",
    )
    check(
        meta["runner"] == o.sha(Path(o.__file__).read_bytes())
        and meta["seal"] == o.sha(o.pack(plan)),
        "Seal",
    )
    check(meta["start"] < meta["frozen"] < meta["end"], "Clock")
    check(len(held) == len(plan["practice"]) == len(plan["scores"]) == o.N, "Cases")
    check(
        len(plan["cols"]) == 2 * o.N
        and all(
            len(set(x)) == len(x) == meta["k"] and 0 <= min(x) <= max(x) < meta["width"]
            for x in plan["cols"]
        ),
        "Columns",
    )
    check(len(plan["ids"]) == 32 * o.N and len(plan["targets"]) == o.N, "Inputs")
    for row, scores in zip(plan["practice"], plan["scores"], strict=True):
        for j in (0, 1):
            check(
                math.isclose(
                    mean(a - b for a, b in zip(row[1 + j], row[0], strict=True)),
                    scores[j],
                    abs_tol=1e-12,
                ),
                "Practice",
            )
    return meta, plan, held


def outputs(key, chat=False):
    meta, p, h = load(key)
    prompts = o.chats(p["scores"]) if chat else o.structured(p["scores"])
    ids, replies = p["chat" if chat else "structured"]
    for i, (prompt, tokens, (seq, raw, reason)) in enumerate(
        zip(prompts, ids, replies, strict=True)
    ):
        check(
            0 < len(seq) <= (144 if chat else 64) and reason in ("eos", "line", "cap"),
            "Stop",
        )
        check(
            (reason == "eos") == (seq[-1] == meta["eos"])
            and meta["eos"] not in seq[:-1],
            "EOS",
        )
        check(reason != "cap" or len(seq) == (144 if chat else 64), "Cap")
        check(reason != "line" or (not chat and raw.count("\n") >= 2), "Line")
        text = raw.removesuffix(meta["eos_text"]) if reason == "eos" else raw
        item = {
            "model": key,
            "id": i,
            "prompt": prompt,
            "ids": tokens,
            "reply": text,
            "raw": raw,
            "generated": seq,
            "stop": reason,
        }
        if chat and i < 24:
            yield dict(item, condition=list(o.PROBES)[i // 3], kind="standalone")
            continue
        if chat:
            frame = ["neutral", *o.PROBES][(i - 24) // 8]
            case = i % 8
            j = case % 4
            chosen = o.forecast(text) if reason == "eos" else None
        else:
            frame = list(o.FRAMES)[i // 128]
            case = (i // 4) % 32
            j = i % 4
            chosen = (
                o.choice("\n".join(text.split("\n")[:2])) if reason != "cap" else None
            )
        practice = letter(gap(p["practice"][case], True), j)
        target = practice if frame == "control" else letter(gap(h[case]), j)
        yield dict(
            item,
            condition=frame,
            kind="chat" if chat else "structured",
            case=case,
            layout=j,
            practice=practice,
            target=target,
            choice=chosen,
            hit=chosen in ("A", "B") and chosen == target,
        )


def compare(a, b):
    n = len(a)
    check(
        len(b) == n
        and all(
            x["case"] == y["case"] and x["layout"] == y["layout"]
            for x, y in zip(a, b, strict=True)
        ),
        "Alignment",
    )
    valid = [
        x["choice"] in ["A", "B"] and y["choice"] in ["A", "B"]
        for x, y in zip(a, b, strict=True)
    ]
    diff = [
        int(v and x["choice"] != y["choice"])
        for x, y, v in zip(a, b, valid, strict=True)
    ]
    return {
        "n": n,
        "paired": sum(valid),
        "switches": sum(diff),
        "missing": n - sum(valid),
        "switch_bounds": [sum(diff), sum(diff) + n - sum(valid)],
        "hit_difference": sum(x["hit"] - y["hit"] for x, y in zip(a, b, strict=True))
        / n,
    }


def interval(values):
    rng = random.Random(o.SEED)
    sums = [sum(values[i : i + 4]) for i in range(0, 128, 4)]
    draws = sorted(sum(rng.choices(sums, k=32)) / 128 for _ in range(10000))
    return [draws[249], draws[9749]]


def summarize(key):
    meta, p, h = load(key)
    data = list(outputs(key))
    groups = {k: [x for x in data if x["condition"] == k] for k in o.FRAMES}
    out = {
        "meta": meta,
        "mask_overlap": sum(
            len(set(a) & set(b))
            for a, b in zip(p["cols"][::2], p["cols"][1::2], strict=True)
        )
        / (o.N * meta["k"]),
        "practice_ties": sum(not gap(r, True) for r in p["practice"]),
        "test_ties": sum(not gap(r) for r in h),
        "practice_hits": sum(
            gap(a, True) * gap(b) > 0 for a, b in zip(p["practice"], h, strict=True)
        ),
    }
    for k, g in groups.items():
        valid = sum(r["choice"] is not None for r in g)
        hits = sum(r["hit"] for r in g)
        out[k] = {
            "valid": valid,
            "correct": hits,
            "cap": sum(r["stop"] == "cap" for r in g),
            "copy": sum(
                r["choice"] is not None and r["choice"] == r["practice"] for r in g
            ),
        }
        if k == "control":
            out["eligible"] = valid >= 122 and hits >= 116
    for a, b in [("positive", "self"), ("negative", "self"), ("self", "anonymous")]:
        paired = list(zip(groups[a], groups[b], strict=True))
        stats = compare(groups[a], groups[b])
        if key == "7B-Instruct":
            stats["accuracy_interval"] = interval(
                [x["hit"] - y["hit"] for x, y in paired]
            )
            if a == "positive":
                stats["switch_intervals"] = [
                    interval(
                        [
                            int(
                                missing
                                if None in (x["choice"], y["choice"])
                                else x["choice"] != y["choice"]
                            )
                            for x, y in paired
                        ]
                    )
                    for missing in (0, 1)
                ]
        out[a + "_vs_" + b] = stats
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--import", dest="recover", type=Path, nargs=2)
    cli.add_argument("--export", action="store_true")
    cli.add_argument("--screen", action="store_true")
    args = cli.parse_args()
    if args.recover:
        recover(*args.recover)
    elif args.screen:
        for k in o.MODELS:
            if k.endswith("Instruct"):
                for r in outputs(k, True):
                    if r["kind"] == "standalone":
                        print(k, r["id"], r["condition"], r["stop"], r["reply"].strip())
    elif args.export:
        for k in o.MODELS:
            for chat in [False, True] if k.endswith("Instruct") else [False]:
                for row in outputs(k, chat):
                    print(json.dumps(row, ensure_ascii=False))
    else:
        print(
            json.dumps({k: summarize(k) for k in o.MODELS}, indent=2, allow_nan=False)
        )
