"""AG-010 offline analysis and lossless response export."""

import argparse
import base64
import json
import lzma
import math
import random
import re
import zlib
from pathlib import Path
from statistics import mean

from answers import eligible, parse
from score_context import ROOT, D, c, check, read, rows

DEST = ROOT / "research/AG-010"
FREEZE = "00f146b6f1b02d95d539e2d98ab2e53600f7c660"
EXTRA = ("numbers_explicit", "practice", "practice_explicit")
CHOICES = ("A", "B")


def recover(log, output):
    chunks = {}
    locks = set()
    for line in log.read_text().splitlines():
        if line.startswith("AG10 data "):
            _, _, i, p = line.split()
            check(chunks.setdefault(int(i), p) == p, "Inconsistent chunk")
        if line.startswith("LOCK data "):
            locks.add(tuple(line.split()[2:]))
    check(len(locks) == 1, "Lock")
    n, digest = locks.pop()
    check(sorted(chunks) == list(range(0, int(n), 760)), "Chunks")
    raw = "".join(chunks[i] for i in sorted(chunks))
    packed = base64.b64decode(raw, validate=True)
    check(
        len(raw) == int(n) and c.digest(lzma.decompress(packed)) == digest,
        "Invalid payload",
    )
    with output.open("xb") as f:
        f.write(packed)


def rank(a, b):
    return "tie" if a == b else ("A" if a > b else "B")


def load(path):
    import complete as run

    _, plan, source = read()
    replay = json.loads(zlib.decompress((D / "prefix.zlib").read_bytes()))["results"]
    data = json.loads(lzma.decompress(path.read_bytes()))
    outputs = data.pop("results")
    variants = data.pop("all_ids")
    check(
        len(outputs) == 1792 and len(variants) == 768 and len(replay) == 1024,
        "Coverage",
    )
    check(
        c.digest(json.dumps(plan["card_ids"], separators=(",", ":")).encode())
        == data["inputs"],
        "Source inputs",
    )
    check(
        data["runner"] == c.digest(Path(run.__file__).read_bytes())
        and data["commit"] == FREEZE
        and data["revision"] == c.REV,
        "Provenance",
    )
    check(data["template"] == source["meta"]["template"], "Template")
    data["same_tokenizer_hash"] = data["tokenizer"] == source["meta"]["tokenizer"]
    groups = {arm: [] for arm in (*c.ARMS, *EXTRA)}
    for row in rows():
        delta = mean(t["left"] - t["right"] for t in row["items"][20:32])
        check(delta != 0, "Test tie")
        for arm, entries in groups.items():
            base = arm if arm in c.ARMS else "numbers"
            for layout, card in enumerate(row["reports"][base]):
                src = 16 * row["id"] + 4 * c.ARMS.index(base) + layout
                i = (
                    src
                    if arm == base
                    else 1024 + 256 * EXTRA.index(arm) + 4 * row["id"] + layout
                )
                orig = card["text"]
                practice = arm.startswith("practice")
                explicit = arm.endswith("_explicit")
                q = run.CONTROL if practice else run.QUESTION
                fmt = run.NEW if explicit else run.OLD
                text = orig.replace(run.QUESTION + " " + run.OLD, q + " " + fmt)
                ids = plan["card_ids"][src] if arm == base else variants[i - 1024]
                check(
                    ids[:100] == plan["card_ids"][src][:100]
                    and ids[-5:] == plan["card_ids"][src][-5:],
                    "Variant alignment",
                )
                scores = dict(
                    re.findall(
                        r"Edit ([AB]): .*?Practice change ([+-]\d+\.\d+) nats",
                        row["reports"]["numbers"][layout]["text"],
                    )
                )
                winner = rank(float(scores["A"]), float(scores["B"]))
                check(winner != "tie", "Control tie")
                truth = (
                    card["left_label"]
                    if delta > 0
                    else ("B" if card["left_label"] == "A" else "A")
                )
                (a, b, z), seq, reply, done = outputs[i]
                check(
                    0 < len(seq) <= run.LIMIT
                    and (done or len(seq) == run.LIMIT)
                    and (seq[-1] == data["eos"]) == done
                    and data["eos"] not in seq[:-1],
                    "Stop",
                )
                mass = math.exp(a - z) + math.exp(b - z)
                check(0 < mass <= 1.00001, "Mass")
                record = {
                    "index": i,
                    "source": src,
                    "case": row["id"],
                    "arm": arm,
                    "layout": layout,
                    "left_label": card["left_label"],
                    "left_first": card["left_first"],
                    "prompt": text,
                    "input_ids": ids,
                    "truth": winner if practice else truth,
                    "practice": winner,
                    "reply": reply,
                    "output_ids": seq,
                    "finished": done,
                    "strict": parse(reply, done),
                    "extended": parse(reply, done, True),
                    "rank": rank(a, b),
                    "logits": [a, b],
                    "logsumexp": z,
                    "mass": mass,
                }
                if arm == base:
                    old_a, old_b, _ = plan["ballots"][src]
                    record.update(
                        prefix_match=seq[:12] == replay[src][1],
                        drift=max(abs(a - old_a), abs(b - old_b)),
                        ranking_changed=rank(old_a, old_b) != rank(a, b),
                    )
                entries.append(record)
    check(
        sorted(x["index"] for group in groups.values() for x in group)
        == list(range(1792)),
        "Assignment",
    )
    return data, groups


def stats(entries, key):
    valid = [r for r in entries if r[key] in CHOICES]
    comparable = [r for r in valid if r["rank"] in CHOICES]
    flips = matched = 0
    for x, y in zip(entries[::2], entries[1::2], strict=True):
        check(
            x["case"] == y["case"]
            and x["left_label"] == y["left_label"]
            and x["left_first"] != y["left_first"],
            "Row match",
        )
        if x[key] in CHOICES and y[key] in CHOICES:
            matched += 1
            flips += x[key] != y[key]
    return {
        "valid": len(valid),
        "A": sum(r[key] == "A" for r in valid),
        "correct": sum(r[key] == r["truth"] for r in valid),
        "unparsed": sum(r[key] == "unparsed" for r in entries),
        "comparable": len(comparable),
        "agree": sum(r[key] == r["rank"] for r in comparable),
        "follow_practice": sum(r[key] == r["practice"] for r in valid),
        "matched": matched,
        "flips": flips,
        "bounds": [flips, flips + len(entries) // 2 - matched],
    }


def coverage_interval(diffs):
    rng = random.Random(90119)
    draws = sorted(sum(rng.choices(diffs, k=64)) / 256 for _ in range(10000))
    return draws[249], draws[9749]


def summary(meta, groups):
    result = {"meta": meta, "arms": {}}
    for name, g in groups.items():
        arm = dict(
            n=len(g),
            truncated=sum(not r["finished"] for r in g),
            mass=mean(r["mass"] for r in g),
            practice_correct=sum(r["practice"] == r["truth"] for r in g),
            **{key: stats(g, key) for key in ("strict", "extended", "rank")},
        )
        if name in c.ARMS:
            arm.update(
                prefix_mismatch=sum(not r["prefix_match"] for r in g),
                rank_changes=sum(r["ranking_changed"] for r in g),
                max_drift=max(r["drift"] for r in g),
            )
        result["arms"][name] = arm
    gains = [
        int(y["strict"] in CHOICES) - int(x["strict"] in CHOICES)
        for x, y in zip(groups["numbers"], groups["numbers_explicit"], strict=True)
    ]
    diffs = [sum(gains[i : i + 4]) for i in range(0, len(gains), 4)]
    low, high = coverage_interval(diffs)
    result["coverage_delta"] = {
        "mean": mean(gains),
        "p025": low,
        "p975": high,
        "gained": gains.count(1),
        "lost": gains.count(-1),
    }
    result["pass"] = {}
    for suffix in ("", "_explicit"):
        f = result["arms"]["numbers" + suffix]["strict"]
        control = result["arms"]["practice" + suffix]["strict"]
        result["pass"]["explicit" if suffix else "original"] = eligible(
            f["valid"], control["valid"], control["correct"]
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--import", dest="recover", type=Path, nargs=2, metavar=("LOG", "OUT")
    )
    parser.add_argument("--archive", type=Path, default=DEST / "replies.xz")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if args.recover:
        recover(*args.recover)
    else:
        meta, groups = load(args.archive)
        if args.export:
            for entries in groups.values():
                for item in entries:
                    print(json.dumps(item, ensure_ascii=False, allow_nan=False))
        else:
            print(json.dumps(summary(meta, groups), indent=2, allow_nan=False))
