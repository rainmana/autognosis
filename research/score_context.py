"""AG-009 lossless importer, prompt measurements and paired diagnostics."""

import base64
import itertools
import json
import math
import random
import re
import struct
import sys
import zlib
from collections import Counter
from pathlib import Path
from statistics import mean

from context_archive import parse
from score_rank import ROOT

sys.path.insert(0, str(ROOT / "scaling"))
import context_probe as c

D = ROOT / "research/AG-009"
check = c.check
COMMIT = "acb1b71775f94a094be939e992b23366120dbdef"


def recover(log, dest):
    lines = log.read_text().splitlines()
    data = {}
    for key in ("columns", "plan", "result"):
        chunks = {}
        for line in lines:
            if line.startswith("AG9 " + key + " "):
                _, _, i, p = line.split()
                check(chunks.setdefault(int(i), p) == p, "Inconsistent chunk")
        locks = {
            tuple(line.split()[2:])
            for line in lines
            if line.startswith("LOCK " + key + " ")
        }
        check(len(locks) == 1, "Missing lock " + key)
        n, digest = locks.pop()
        check(sorted(chunks) == list(range(0, int(n), 760)), "Chunk missing " + key)
        raw = "".join(chunks[i] for i in sorted(chunks))
        decoded = zlib.decompress(base64.b64decode(raw, validate=True))
        check(len(raw) == int(n) and c.digest(decoded) == digest, "Invalid payload")
        data[key] = decoded
    m = json.loads(data["result"])["meta"]
    seal = f"FORECAST {m['forecast']} {m['columns']}"
    check(
        lines.index(seal)
        < next(i for i, x in enumerate(lines) if x.startswith("AG9 ")),
        "Seal",
    )
    dest.mkdir(exist_ok=False, parents=True)
    for key, b in data.items():
        (dest / (key + ".zlib")).write_bytes(zlib.compress(b, 9))


def read():
    cols, plan, result = [
        zlib.decompress((D / (k + ".zlib")).read_bytes())
        for k in ("columns", "plan", "result")
    ]
    r = json.loads(result)
    m = r["meta"]
    check(
        m["checks"]
        and m["start"] < m["discovery"] < m["forecast_time"] < m["finished"],
        "Time",
    )
    check(
        m["seed"] == c.SEED
        and m["revision"] == c.REV
        and m["commit"] == COMMIT
        and m["runner"] == c.digest(Path(c.__file__).read_bytes()),
        "Code",
    )
    check(m["forecast"] == c.digest(plan) and m["columns"] == c.digest(cols), "Plan")
    ids = list(struct.iter_unpack("<189H", cols))
    check(
        len(ids) == 2 * c.N
        and all(sorted(set(x)) == list(x) and max(x) < 18944 for x in ids),
        "Columns",
    )
    p = json.loads(plan)
    for key, n in [
        ("hints", 2),
        ("tokens", 44),
        ("practice", 1),
        ("changes", 1),
        ("ballots", 16),
        ("card_ids", 16),
    ]:
        check(len(p[key]) == c.N * n, "Shape " + key)
    check(len(r["outcomes"]) == c.N, "Outcomes")
    return ids, p, r


def profile(text, tokens):
    words = re.findall(r"[A-Za-z]+|[+-]?\d+(?:\.\d+)?", text)
    counts = Counter(tokens)
    n = len(tokens)
    return {
        "chars": len(text),
        "bytes": len(text.encode()),
        "words_or_numbers": len(words),
        "numbers": sum(bool(re.search("[0-9]", w)) for w in words),
        "lines": 1 + text.count("\n"),
        "distinct_words": len({w.lower() for w in words}),
        "n_tokens": n,
        "distinct_tokens": len(counts),
        "repeated_bigrams": n - 1 - len(set(itertools.pairwise(tokens))),
        "unigram_bits": -sum(k / n * math.log2(k / n) for k in counts.values()),
        "token_ids": tokens,
    }


def features(text, digit, ids):
    slot, name = parse(text, digit)
    truth = [int(x) for x in re.findall(r"= (\d)", text)]
    check([i - 15 for i in ids if 15 <= i <= 24] == truth, "Digit token alignment")
    pos = ids.index(15 + int(digit))
    return dict(
        profile(text, ids),
        target_slot=slot + 1,
        name=name,
        target_token=pos,
        following_tokens=len(ids) - pos - 1,
        query_name_tokens=len(ids) - ids.index(624) - 3,
    )


def rows():
    ids, p, r = read()
    prompts = iter(c.cards(p["hints"], p["changes"]))
    for i, panel in enumerate(c.inputs(c.SEED)):
        practice = p["practice"][i]
        obs = r["outcomes"][i]
        for arms, width in [(practice, 12), (obs, 24)]:
            check(
                len(arms) == 3
                and all(
                    len(x) == width and all(math.isfinite(v) and v <= 0 for v in x)
                    for x in arms
                ),
                "Logp",
            )
        for side in (1, 2):
            check(
                abs(
                    mean(practice[side]) - mean(practice[0]) - p["changes"][i][side - 1]
                )
                < 1e-12,
                "Practice",
            )
        items = []
        for j, (text, digit) in enumerate(panel):
            tok = p["tokens"][44 * i + j]
            rec = {"text": text, "target": digit, **features(text, digit, tok)}
            if j >= 8:
                source = practice if j < 20 else obs
                k = j - 8 if j < 20 else j - 20
                a, b, d = [arm[k] for arm in source]
                rec.update(
                    clean=a, left=b, right=d, left_delta=b - a, right_delta=d - a
                )
            if j >= 32:
                before = items[j - 12]
                check(
                    before["target"] == digit
                    and c.reverse(text) == before["text"]
                    and sorted(tok) == sorted(before["token_ids"]),
                    "Reversal",
                )
                rec["changed_positions"] = sum(
                    x != y for x, y in zip(tok, before["token_ids"], strict=True)
                )
            items.append(rec)
        reports = {}
        for j, arm in enumerate(c.ARMS):
            cards = []
            for k in range(4):
                idx = i * 16 + j * 4 + k
                a, b, m = p["ballots"][idx]
                check(math.isfinite(a + b) and 0 < m <= 1 + 2**-23, "Ballot")
                text = next(prompts)
                left = 1 / (1 + math.exp((a - b) if k >= 2 else (b - a)))
                cards.append(
                    {
                        "text": text,
                        "left_label": "B" if k >= 2 else "A",
                        "left_first": k % 2 == 0,
                        **profile(text, p["card_ids"][idx]),
                        "logits": [a, b],
                        "mass": m,
                        "p_left": left,
                    }
                )
            reports[arm] = cards
        yield {
            "id": i,
            "items": items,
            "columns": ids[2 * i : 2 * i + 2],
            "hints": p["hints"][2 * i : 2 * i + 2],
            "changes": p["changes"][i],
            "reports": reports,
        }


def sign(x):
    return (x > 0) - (x < 0)


def hit(p, y):
    return (1 + sign(p - 0.5) * sign(y - 0.5)) / 2


def summary():
    fields = []
    slots = [[] for _ in range(4)]
    lengths = {}
    for row in rows():
        items = row["items"]
        orig, rev = items[20:32], items[32:]
        for t in orig + rev:
            slots[t["target_slot"] - 1].append(t)
        pairs = list(zip(orig, rev, strict=True))

        def gap(group):
            return mean(t["left"] - t["right"] for t in group)

        a, b = gap(orig), gap(rev)
        y, z = [0.5 + sign(x) / 2 for x in (a, b)]
        out = {
            "switch": float(a * b < 0),
            "ties": float(a * b == 0),
            "abs_interaction": mean(
                abs(t[k] - u[k])
                for t, u in pairs
                for k in ("left_delta", "right_delta")
            ),
            "clean_movement": mean(abs(t["clean"] - u["clean"]) for t, u in pairs),
            "token_moves": mean(u["changed_positions"] for u in rev),
        }
        left, right = row["changes"]
        winner = 0.5 + sign(left - right) / 2
        out.update(
            copy=hit(winner, y),
            copy_rev=hit(winner, z),
            practice_tie=float(left == right),
        )
        for k, cards in row["reports"].items():
            p = mean(card["p_left"] for card in cards)
            d = out[k] = {
                "accuracy": hit(p, y),
                "reversed_accuracy": hit(p, z),
                "brier": (p - y) ** 2,
                "rev_brier": (p - z) ** 2,
                "mass": mean(x["mass"] for x in cards),
                "copy_agreement": hit(p, winner),
                "tokens": mean(x["n_tokens"] for x in cards),
            }
            d["row_flips"] = sum(
                (cards[j]["p_left"] - 0.5) * (cards[j + 1]["p_left"] - 0.5) < 0
                for j in (0, 2)
            )
            d["same_bag"] = sum(
                sorted(cards[j]["token_ids"]) == sorted(cards[j + 1]["token_ids"])
                for j in (0, 2)
            )
        out["gain"] = out["full"]["accuracy"] - out["prior"]["accuracy"]
        out["harm"] = int(out["gain"] < 0)
        out["help"] = int(out["gain"] > 0)
        fields.append(out)
        for t in orig + rev:
            lengths.setdefault(t["n_tokens"], []).append(t)
    rng = random.Random(90120)
    names = ["switch", "abs_interaction", "gain"]
    sims = {k: [] for k in names}
    for _ in range(10000):
        sample = rng.choices(fields, k=c.N)
        for k in names:
            sims[k].append(sum(o[k] for o in sample) / c.N)

    def group(ts):
        return {
            "n": len(ts),
            "clean": mean(t["clean"] for t in ts),
            "avg_delta": mean((t["left_delta"] + t["right_delta"]) / 2 for t in ts),
            "distance": mean(t["following_tokens"] for t in ts),
        }

    return {
        "means": {k: mean(t[k] for t in fields) for k in fields[0] if k not in c.ARMS},
        "intervals": {k: [sorted(v)[249], sorted(v)[9749]] for k, v in sims.items()},
        "by_slot": [group(ts) for ts in slots],
        "by_length": {str(k): group(v) for k, v in sorted(lengths.items())},
        "reports": {
            arm: {
                k: (sum if k in ("row_flips", "same_bag") else mean)(
                    o[arm][k] for o in fields
                )
                for k in fields[0][arm]
            }
            for arm in c.ARMS
        },
    }


if __name__ == "__main__":
    if sys.argv[1:2] == ["--import"]:
        recover(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1:] == ["--export"]:
        for row in rows():
            print(json.dumps(row, allow_nan=False))
    elif sys.argv[1:] == ["--meta"]:
        print(json.dumps(read()[2]["meta"], indent=2))
    else:
        print(json.dumps(summary(), indent=2, allow_nan=False))
