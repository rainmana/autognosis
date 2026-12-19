"""AG-005 technical replay and optional lossless import of AG5 job logs."""

import base64
import hashlib
import json
import struct
import sys
import zlib
from pathlib import Path

STUDY = Path(__file__).resolve().parent / "AG-005"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def recover(log, destination):
    lines = log.read_text().splitlines()
    destination.mkdir(parents=True, exist_ok=False)
    for k in ("plan", "outcomes"):
        chunks = {}
        for line in lines:
            if line.startswith("AG5 " + k + " "):
                _, _, offset, chunk = line.split()
                check(
                    chunks.setdefault(int(offset), chunk) == chunk, "Conflicting chunks"
                )
        locks = {
            tuple(line.split()[2:])
            for line in lines
            if line.startswith("LOCK " + k + " ")
        }
        check(len(locks) == 1, "Missing or conflicting lock")
        n, h = locks.pop()
        check(sorted(chunks) == list(range(0, int(n), 760)), "Lengths")
        payload = "".join(chunks[i] for i in sorted(chunks))
        check(len(payload) == int(n), "Length")
        raw = zlib.decompress(base64.b64decode(payload, validate=True))
        check(hashlib.sha256(raw).hexdigest() == h, "Digest")
        (destination / (k + ".json")).write_bytes(raw)


def compare():
    records = []
    for prefix in ["", "repeat-"]:
        plan = (STUDY / (prefix + "plan.json")).read_bytes()
        obs = json.loads((STUDY / (prefix + "outcomes.json")).read_text())
        check(
            obs["checks_passed"]
            and obs["plan_sha256"] == hashlib.sha256(plan).hexdigest(),
            "Input mismatch",
        )
        p = json.loads(plan)
        p["meta"].pop("start")
        p.pop("completed")
        ballots = struct.unpack(
            "<9312f", base64.b64decode(p.pop("ballots"), validate=True)
        )
        scores = struct.unpack("<2880f", base64.b64decode(obs["logp"], validate=True))
        records.append((p, ballots, scores, obs["hits"]))
    a, b = records
    check(a[0] == b[0], "Changed conditions, hints or columns")
    return {
        "max_ballot_field_difference": max(
            abs(x - y) for x, y in zip(a[1], b[1], strict=True)
        ),
        "max_item_logp_difference": max(
            abs(x - y) for x, y in zip(a[2], b[2], strict=True)
        ),
        "changed_hit_flags": sum(x != y for x, y in zip(a[3], b[3], strict=True)),
    }


if __name__ == "__main__":
    if len(sys.argv) == 3:
        recover(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        print(json.dumps(compare(), indent=2))
