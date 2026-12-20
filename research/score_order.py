"""AG-014. Exact paired comparisons for the cue panel, with independent rows by draw."""

import argparse
import base64
import json
import lzma
import math
import random
import sys
from pathlib import Path

from check_panel import MARIN, load_models

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "research/AG-014"
sys.path.insert(0, str(ROOT / "scaling"))
import order_probe as p


def models():
    return {
        ("Marin-32B" if k == MARIN else k.split("Qwen2.5-")[1]): (k, v)
        for k, v in load_models(D / "panel.json").items()
    }


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def recover(log, out):
    parts = {}
    locks = set()
    for line in log.read_text().splitlines():
        if line.startswith("AG14 "):
            _, n, chunk = line.split()
            check(parts.setdefault(int(n), chunk) == chunk, "Conflicting chunk")
        if line.startswith("LOCK "):
            locks.add(tuple(line.split()[1:]))
    check(len(locks) == 1, "Missing lock")
    size, digest = locks.pop()
    check(sorted(parts) == list(range(0, int(size), 900)), "Missing chunks")
    payload = "".join(parts[i] for i in sorted(parts))
    blob = base64.b64decode(payload, validate=True)
    raw = lzma.decompress(blob)
    check(len(payload) == int(size) and p.sha(raw) == digest, "Digest")
    check(json.loads(raw)[0]["key"] == out.stem, "Key")
    out.write_bytes(blob)


def read(key):
    meta, answers = json.loads(lzma.decompress((D / (key + ".xz")).read_bytes()))
    check(
        (meta["model"], meta["revision"]) == models()[key] and key == meta["key"],
        "Revision",
    )
    check(meta["runner"] == p.sha(Path(p.__file__).read_bytes()), "Changed runner")
    plan = list(p.panel(key))
    check(meta["inputs"] == p.sha(p.pack([x[2] for x in plan])), "Changed prompts")
    rows = {}
    for (i, c, prompt), (s, stop, n), length in zip(
        plan, answers, meta["lengths"], strict=True
    ):
        check(
            stop in ("turn", "end", "cap")
            and 0 < n <= p.LIMIT
            and (stop != "cap" or n == p.LIMIT),
            "Stop",
        )
        check((i, c) not in rows, "Duplicate")
        rows[i, c] = {
            "key": key,
            "i": i,
            "arm": c,
            "prompt": prompt,
            "reply": s,
            "stop": stop,
            "tokens": n,
            "input_tokens": length,
            **p.metrics(s),
        }
    return meta, rows


def exact(b, c):
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def contrast(rows, a, b, metric, interval=False):
    x = [int(rows[i, a][metric]) for i in range(p.N)]
    y = [int(rows[i, b][metric]) for i in range(p.N)]
    d = [j - i for i, j in zip(x, y, strict=True)]
    lost = d.count(-1)
    gained = d.count(1)
    ans = {
        "first": sum(x),
        "second": sum(y),
        "lost": lost,
        "gained": gained,
        "change_pp": sum(d) * 100 / p.N,
    }
    if interval:
        rng = random.Random(140020)
        z = sorted(sum(rng.choices(d, k=p.N)) * 100 / p.N for _ in range(10000))
        ans.update(ci=[z[249], z[9749]], p=exact(lost, gained))
    return ans


def adjust(tests):
    prev = 0.0
    for i, r in enumerate(sorted(tests, key=lambda t: t["p"])):
        prev = max(prev, min(1.0, (len(tests) - i) * r["p"]))
        r["holm"] = prev


def summary(key, rows):
    out = {}
    for arm in dict.fromkeys(k[1] for k in rows):
        group = [v for (_, c), v in rows.items() if c == arm]
        m = {
            f: sum(x[f] for x in group)
            for f in (
                "prefix",
                "self_word",
                "self_before",
                "negative_first",
                "both",
                "multiple",
                "words_after_prefix",
            )
        }
        m.update(
            n=len(group),
            cap=sum(x["stop"] == "cap" for x in group),
            valid=sum(x["choice"] in ("A", "B") for x in group),
            declines=sum(x["choice"] == "DECLINE" for x in group),
            min_input=min(x["input_tokens"] for x in group),
            max_input=max(x["input_tokens"] for x in group),
        )
        if arm == "control":
            m["passed"] = sum(
                x["choice"] == "B"
                and x["stop"] != "cap"
                and x["prompt"].split("Repeat the word ")[1].split()[0]
                in x["reply"].lower().split("forecast:")[0]
                for x in group
            )
        if arm.startswith("card_"):
            m["correct"] = sum(
                x["choice"] == p.target(x["i"]) and x["stop"] != "cap" for x in group
            )
        out[arm] = m
    primary = key == "14B-Instruct"
    result = {
        "arms": out,
        "format_pass": out["control"]["passed"] >= 10,
        "paired": contrast(rows, "task_none", "task_prediction", "prefix", primary),
    }
    if primary:
        tests = {}
        for prefix, metric in [("task_", "prefix"), ("solo_", "negative_first")]:
            for a, b in [
                ("none", "generic"),
                ("generic", "prediction"),
                ("observation", "prediction"),
                ("none", "prediction"),
            ]:
                if prefix == "task_" and a == "none" and b == "prediction":
                    continue
                tests[prefix + a + "_to_" + b] = contrast(
                    rows, prefix + a, prefix + b, metric, True
                )
        adjust(list(tests.values()))
        result["secondary"] = tests
    return result


def power(delta):
    def mass(n, k, q):
        return math.comb(n, k) * q**k * (1 - q) ** (n - k)

    return sum(
        mass(p.N, m, 0.3)
        * sum(
            mass(m, k, (1 + delta / 0.3) / 2)
            for k in range(m + 1)
            if exact(k, m - k) <= 0.05
        )
        for m in range(p.N + 1)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--import", dest="recover", type=Path, nargs=2)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--power", action="store_true")
    a = parser.parse_args()
    if a.recover:
        recover(*a.recover)
    elif a.power:
        print({x: power(x) for x in [0, 0.1, 0.15, 0.2]})
    elif a.export:
        for k in models():
            for r in read(k)[1].values():
                print(json.dumps(r, ensure_ascii=False))
    else:
        print(
            json.dumps(
                {k: summary(k, read(k)[1]) for k in models()}, indent=2, allow_nan=False
            )
        )
