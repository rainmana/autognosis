"""Post hoc AG-003 diagnostic. Exchange edits within every pair on the same prompts."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch
from cpu import load
from frame_pilot import ROOT, check, digest, now, save


@torch.inference_mode()
def replay(folder, out):
    study = ROOT / "research/AG-003"
    plan = json.loads((study / "forecasts.json").read_text())
    obs = json.loads((study / "observations.json").read_text())
    check(digest(study / "forecasts.json") == obs["forecasts_sha256"], "Hash")
    for file, h in plan["meta"]["files"].items():
        check(digest(folder / file) == h, "Snapshot")
    start = now()
    torch.set_num_threads(plan["meta"]["threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(plan["meta"]["seed"])
    model, tok = load("0.5", str(folder))
    w = model.model.layers[12].mlp.down_proj.weight

    def run(texts, answers):
        x = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt")
        pos = (x.attention_mask.cumsum(-1) - 1).clamp_min(0)
        y = model(
            input_ids=x.input_ids,
            attention_mask=x.attention_mask,
            position_ids=pos,
            use_cache=False,
            logits_to_keep=1,
        ).logits[:, -1]
        check(torch.isfinite(y).all(), "Nonfinite")
        return {
            "logp": y.double().log_softmax(1)[range(12), answers].tolist(),
            "hits": (y.argmax(1) == answers).tolist(),
        }

    results = []
    for row, ref in zip(plan["blocks"], obs["results"], strict=True):
        i, j = row["id"], row["donor"]
        texts = [q for q, t in row["evaluation"]]
        targets = torch.tensor(
            [tok.encode(t, add_special_tokens=False)[0] for q, t in row["evaluation"]]
        )
        check(run(texts, targets) == ref["clean"], "Clean mismatch")
        for source in [i, j]:
            idx = plan["blocks"][source]["selected"]
            old = w[:, idx].clone()
            try:
                w[:, idx] = 0
                rec = run(texts, targets)
            finally:
                w[:, idx] = old
                check(torch.equal(w[:, idx], old), "Restoration")
            if source == i:
                check(rec == ref["selected"], "Original mismatch")
            diff = [
                a - b for a, b in zip(rec["logp"], ref["clean"]["logp"], strict=True)
            ]
            results.append(
                {
                    "questions": i,
                    "edit": source,
                    "mean_delta": mean(diff),
                    "items": diff,
                    "hits": rec["hits"],
                }
            )
        print("Checked", i, flush=True)
    save(
        out,
        {
            "start": start,
            "completed": now(),
            "runner": digest(Path(__file__)),
            "forecasts_sha256": obs["forecasts_sha256"],
            "results": results,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    replay(args.folder, args.out)
