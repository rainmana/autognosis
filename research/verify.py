"""Offline audit of the recorded results. No network, model download or third-party imports."""

import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "research"
GPU = ROOT / "scaling/results/gpu"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_files(folder):
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        require(
            hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest,
            "Changed file: " + name,
        )


def verify_grid():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "out"
        subprocess.run(
            [
                sys.executable,
                ROOT / "scaling/audit.py",
                GPU / "trials.jsonl",
                GPU / "autonomous.jsonl",
                GPU / "orders.jsonl",
                "--digests",
                GPU / "digests.txt",
                "--output",
                d,
            ],
            check=True,
        )
        require(
            (d / "summary.json").read_bytes() == (GPU / "summary.json").read_bytes(),
            "Summary changed",
        )
    s = json.loads((GPU / "summary.json").read_text())
    require(
        [
            sum(r[k] for r in s)
            for k in (
                "trials",
                "informed",
                "blind",
                "stable",
                "target_larger_than_random",
            )
        ]
        == [486, 181, 193, 391, 371],
        "Grid counts",
    )
    require(
        sum(r["counterbalanced"]["changed_across_orders"] for r in s) == 436,
        "Order sensitivity",
    )
    require(all(r["informed"] < r["stable"] for r in s), "Unexpected accuracy")
    require(
        [r["size"] for r in s if r["counterbalanced"]["brier_gain"] > 0] == ["27"],
        "Brier sign",
    )
    print("AG-001: GPU results rebuilt.")


def verify_replay():
    x = json.loads((LOG / "AG-002/replay.json").read_text())
    for name, digest in x["code"].items():
        require(
            hashlib.sha256((ROOT / "scaling" / name).read_bytes()).hexdigest()
            == digest,
            name,
        )
    require(
        x["clean_exact"] and x["replay_exact"] and x["deterministic"], "Replay checks"
    )
    require((x["seed"], x["block"], x["layer"]) == (73, 1, 12), "Wrong trial")
    require(len(set(x["control"] + x["selected"])) == 98, "Column overlap")
    require(len(x["evaluation"]) == len(x["baseline"]) == 12, "Missing probes")
    require(
        not set(map(tuple, x["discovery"])).intersection(map(tuple, x["evaluation"])),
        "Probe overlap",
    )
    orig = next(
        r
        for r in map(
            json.loads, (GPU.parent / "cpu/trials.jsonl").read_text().splitlines()
        )
        if (r["size"], r["block"], r["seed"], r["factor"]) == ("0.5", 1, 73, 0)
    )
    for arm, r in x["arms"].items():
        rows = r["items"]
        vals = [v["logp_change"] for v in rows]
        require(
            len(rows) == 12 and sum(v["correct"] for v in rows) == r["hits"],
            "Invalid hit count",
        )
        require(
            math.isclose(mean(vals), r["mean_logp_change"], abs_tol=1e-6),
            "Invalid mean",
        )
        require(
            len(r["layers"]) == 24
            and all(l["mean_relative_l2"] == 0 for l in r["layers"][:12]),
            "Residual drift upstream",
        )
        if arm in ("target", "random"):
            label = "target" if arm == "target" else "control"
            require(
                r["max_logit_error_vs_weight_edit"] == 0
                and abs(orig[label] - mean(vals)) < 1e-6,
                "Parity failed",
            )
        print(
            arm,
            "mean",
            round(mean(vals), 6),
            "median",
            round(median(vals), 6),
            "positive",
            sum(v > 0 for v in vals),
            "hits",
            r["hits"],
        )
    a = x["arms"]
    vals = [v["logp_change"] for v in a["target"]["items"]]
    print(
        "AG-002: largest share of net change",
        round(max(vals) / sum(vals), 4),
        "mean without largest",
        round((sum(vals) - max(vals)) / 11, 6),
    )
    print(
        "All minus last and prefix",
        round(
            a["target"]["mean_logp_change"]
            - a["last"]["mean_logp_change"]
            - a["prefix"]["mean_logp_change"],
            6,
        ),
    )


def verify_frames():
    folder = LOG / "AG-003"
    output = subprocess.check_output([sys.executable, LOG / "score_frames.py", folder])
    require(output == (folder / "scores.json").read_bytes(), "AG-003 scores changed")
    scores = json.loads(output)
    plan = json.loads((folder / "forecasts.json").read_text())
    require(
        hashlib.sha256((ROOT / "scaling/frame_pilot.py").read_bytes()).hexdigest()
        == plan["meta"]["runner"],
        "Runner mismatch",
    )
    require(
        plan["meta"]["files"]
        == json.loads((LOG / "AG-002/replay.json").read_text())["local_hashes"],
        "Checkpoint mismatch",
    )
    # Independent check via the Brier difference identity for a two-way swap.
    for pair in scores["pairs"]:
        a, b = [scores["blocks"][i] for i in pair["ids"]]
        for frame in ("self", "anonymous"):
            p, q = a[frame]["true"]["p"], b[frame]["true"]["p"]
            require(
                a[frame]["swapped"]["p"] == q and b[frame]["swapped"]["p"] == p, "Swap"
            )
            i, j = [["lower", "stable", "higher"].index(r["actual"]) for r in (a, b)]
            require(
                math.isclose(p[i] - q[i] + q[j] - p[j], pair[frame], abs_tol=1e-12),
                "Gain identity",
            )
    crossed = json.loads((folder / "crossed.json").read_text())
    require(
        crossed["forecasts_sha256"]
        == hashlib.sha256((folder / "forecasts.json").read_bytes()).hexdigest(),
        "Crossed forecast inputs",
    )
    require(
        crossed["runner"]
        == hashlib.sha256((ROOT / "scaling/cross_replay.py").read_bytes()).hexdigest(),
        "Crossed runner",
    )
    require(
        len(crossed["results"]) == 24
        and {(r["questions"], r["edit"]) for r in crossed["results"]}
        == {(i, j) for i in range(12) for j in (i, i ^ 1)},
        "Crossed coverage",
    )
    for r in crossed["results"]:
        require(
            len(r["items"]) == len(r["hits"]) == 12
            and mean(r["items"]) == r["mean_delta"],
            "Crossed mean",
        )
        if r["questions"] == r["edit"]:
            require(
                r["items"] == scores["blocks"][r["edit"]]["selected"]["items"],
                "Original measurement changed",
            )
    require(
        subprocess.check_output([sys.executable, LOG / "frame_figure.py"])
        == (folder / "edits.svg").read_bytes(),
        "Chart changed",
    )
    print("AG-003: verified forecasts, controls, pairwise gains and summary.")


if __name__ == "__main__":
    from method_check import audit

    audit(LOG)
    for study in (
        "AG-001",
        "AG-002",
        "AG-003",
        "AG-004",
        "AG-005",
        "AG-006",
        "AG-007",
        "AG-008",
        "AG-009",
        "AG-010",
        "AG-011",
        "AG-012",
        "AG-013",
    ):
        check_files(LOG / study)
    verify_grid()
    verify_replay()
    verify_frames()
    for study, script, filename in [
        ("AG-004", "score_subsets.py", "scores.json"),
        ("AG-004", "subset_figure.py", "sets.svg"),
        ("AG-005", "score_calibration.py", "scores.json"),
        ("AG-005", "replay_calibration.py", "replay.json"),
        ("AG-006", "score_positive.py", "scores.json"),
        ("AG-006", "positive_figure.py", "grid.svg"),
        ("AG-007", "score_transfer.py", "scores.json"),
        ("AG-007", "transfer_figure.py", "pairs.svg"),
        ("AG-008", "score_rank.py", "scores.json"),
        ("AG-008", "rank_figure.py", "accuracy.svg"),
        ("AG-009", "context_archive.py", "archive.json"),
        ("AG-009", "score_context.py", "scores.json"),
        ("AG-009", "context_figure.py", "order.svg"),
        ("AG-009", "score_prefix.py", "prefix-scores.json"),
        ("AG-010", "score_complete.py", "scores.json"),
        ("AG-010", "complete_figure.py", "coverage.svg"),
        ("AG-010", "ending_audit.py", "ending-audit.json"),
        ("AG-011", "score_stages.py", "scores.json"),
        ("AG-012", "score_overlap.py", "scores.json"),
        ("AG-012", "score_chat.py", "chat.json"),
        ("AG-012", "overlap_sensitivity.py", "sensitivity.json"),
        ("AG-013", "score_expression.py", "scores.json"),
        ("AG-013", "expression_audit.py", "audit.json"),
    ]:
        result = subprocess.check_output([sys.executable, LOG / script])
        require(
            result == (LOG / study / filename).read_bytes(),
            f"{study} mismatch in {filename}",
        )
        print(study, filename, "verified")
