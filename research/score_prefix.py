"""AG-009. Compare conditional letter scores with short greedy outputs."""

import base64
import json
import re
import sys
import zlib
from pathlib import Path
from statistics import mean

from score_context import ROOT, D, c, check, profile, read, rows


def recover(log, output):
    chunks = {}
    locks = set()
    for line in log.read_text().splitlines():
        if line.startswith("AG9 prefix "):
            _, _, i, p = line.split()
            check(chunks.setdefault(int(i), p) == p, "Inconsistent chunk")
        if line.startswith("LOCK prefix "):
            locks.add(tuple(line.split()[2:]))
    check(len(locks) == 1, "Lock")
    n, digest = locks.pop()
    check(sorted(chunks) == list(range(0, int(n), 760)), "Chunks")
    raw = "".join(chunks[i] for i in sorted(chunks))
    decoded = zlib.decompress(base64.b64decode(raw, validate=True))
    check(len(raw) == int(n) and c.digest(decoded) == digest, "Invalid payload")
    with output.open("xb") as f:
        f.write(zlib.compress(decoded, 9))


def scores(export=False):
    p = read()[1]
    data = json.loads(zlib.decompress((D / "prefix.zlib").read_bytes()))
    check(
        c.digest(json.dumps(p["card_ids"], separators=(",", ":")).encode())
        == data["inputs"],
        "Inputs",
    )
    check(
        data["runner"] == c.digest((ROOT / "scaling/context_replay.py").read_bytes())
        and data["revision"] == c.REV
        and data["commit"] == "4533124525238d297507e9558f0513e35d037112",
        "Runner",
    )
    seq = data.pop("results")
    check(len(seq) == len(p["ballots"]), "Coverage")
    results = {}
    for row in rows():
        panel = row["items"][20:32]
        margin = mean(t["left"] - t["right"] for t in panel)
        check(margin != 0, "Truth tie")
        for arm, group in row["reports"].items():
            rec = results.setdefault(
                arm,
                {
                    "n": 0,
                    "letter_token": 0,
                    "starts": 0,
                    "mentions": 0,
                    "complete": 0,
                    "correct": 0,
                    "first_vs_conditional_disagree": 0,
                    "max_logit_error": 0.0,
                    "argmax_changes": 0,
                },
            )
            for layout, card in enumerate(group):
                i = 16 * row["id"] + 4 * c.ARMS.index(arm) + layout
                pair, ids, reply, done = seq[i]
                check(0 < len(ids) <= 12 and (done or len(ids) == 12), "Prefix")
                first = re.match(r"^([AB])\b", reply.strip())
                true = (
                    card["left_label"]
                    if margin > 0
                    else ("B" if card["left_label"] == "A" else "A")
                )
                old = card["logits"]
                rec["n"] += 1
                rec["letter_token"] += ids[0] in (32, 33)
                rec["starts"] += int(bool(first))
                rec["mentions"] += int(bool(re.search(r"\b[AB]\b", reply)))
                rec["complete"] += int(done)
                rec["correct"] += int(bool(first) and first[1] == true)
                rec["first_vs_conditional_disagree"] += int(
                    bool(first) and first[1] != ("A" if old[0] > old[1] else "B")
                )
                rec["max_logit_error"] = max(
                    rec["max_logit_error"],
                    *(abs(x - y) for x, y in zip(pair, old, strict=True)),
                )
                rec["argmax_changes"] += int((pair[0] > pair[1]) != (old[0] > old[1]))
                if export:
                    print(
                        json.dumps(
                            {
                                "pair": row["id"],
                                "arm": arm,
                                "layout": layout,
                                "target": true,
                                "reply": reply,
                                "complete": done,
                                "reply_profile": profile(reply, ids),
                                "input_tokens": len(card["token_ids"]),
                                "prefix_total_tokens": len(card["token_ids"])
                                + len(ids),
                                "starts": first[1] if first else None,
                                "logits": pair,
                            }
                        )
                    )
    return {"metadata": data, "summary": results}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--import"]:
        recover(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1:] == ["--export"]:
        scores(True)
    else:
        print(json.dumps(scores(), indent=2, allow_nan=False))
