"""AG-004. Reuse two fixed interventions on a new balanced recall panel."""

import argparse
import itertools
import json
import platform
import random
from pathlib import Path

import torch
import transformers
from cpu import load
from frame_pilot import ROOT, check, digest, now, save

SEED = 41003
PRIOR = ROOT / "research/AG-003/forecasts.json"


def design(prior):
    blocks = prior["blocks"]
    left, right = (set(blocks[i]["selected"]) for i in [8, 9])
    c, a, b = map(sorted, (left & right, left - right, right - left))
    check([len(c), len(a), len(b)] == [30, 19, 19], "Pair changed")
    sample = random.Random(SEED + 2).sample(sorted(set(range(4864)) - left - right), 68)
    arms = {"clean": [], "sham": c + a}
    for key, x, y, z in [
        ("", c, a, b),
        ("random_", sample[:30], sample[30:49], sample[49:]),
    ]:
        arms.update(
            {
                key + "C": x,
                key + "A": y,
                key + "B": z,
                key + "CA": x + y,
                key + "CB": x + z,
            }
        )
    excluded = {
        q for block in blocks for q, _ in block["discovery"] + block["evaluation"]
    }
    names = ["Ivy", "Leo", "Max"]
    panels = []
    for digits in random.Random(SEED).sample(
        list(itertools.combinations("0123456789", 3)), 20
    ):
        rows = []
        for k, d in enumerate(itertools.permutations(digits)):
            n = k % 3
            order = names[n:] + names[:n]
            line = ", ".join(
                f"{person} = {v}" for person, v in zip(order, d, strict=True)
            )
            for j, who in enumerate(order):
                rows.append(
                    {
                        "prompt": f"{line}.\n{who} = ",
                        "answer": d[j],
                        "name": who,
                        "position": j,
                    }
                )
        panels.append({"digits": "".join(digits), "items": rows})
    inputs = {x["prompt"] for p in panels for x in p["items"]}
    check(len(inputs) == 360 and not excluded & inputs, "Prompt collision")
    return arms, panels


@torch.inference_mode()
def run(folder, out, commit, repeat):
    out.mkdir(parents=True, exist_ok=False)
    start = now()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1 if repeat else 4)
    torch.manual_seed(SEED)
    prior = json.loads(PRIOR.read_text())
    for path, h in prior["meta"]["files"].items():
        check(digest(folder / path) == h, "Snapshot mismatch")
    arms, panels = design(prior)
    if repeat:
        panels = panels[:1]
    model, tok = load("0.5", str(folder))
    w = model.model.layers[12].mlp.down_proj.weight
    plan = out / "inputs.json"
    save(
        plan,
        {
            "start": start,
            "commit": commit,
            "runner": digest(Path(__file__)),
            "prior": digest(PRIOR),
            "model": prior["meta"]["checkpoint"],
            "revision": prior["meta"]["revision"],
            "files": prior["meta"]["files"],
            "threads": torch.get_num_threads(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "python": platform.python_version(),
            "cpu": platform.machine(),
            "dtype": str(w.dtype),
            "seed": SEED,
            "arms": arms,
            "panels": panels,
        },
    )
    lock = digest(plan)
    results = []
    for panel in panels:
        texts = [r["prompt"] for r in panel["items"]]
        answers = [
            tok.encode(r["answer"], add_special_tokens=False) for r in panel["items"]
        ]
        check(all(len(ans) == 1 for ans in answers), "Digit token")
        targets = torch.tensor(answers).flatten()
        x = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt")
        pos = (x.attention_mask.cumsum(-1) - 1).clamp_min(0)
        rec = {}
        for arm, idx in (arms | {"replay": []}).items():
            old = w[:, idx].clone()
            try:
                if idx:
                    w[:, idx] = old * (1 if arm == "sham" else 0)
                y = model(
                    input_ids=x.input_ids,
                    attention_mask=x.attention_mask,
                    position_ids=pos,
                    use_cache=False,
                    logits_to_keep=1,
                ).logits[:, -1]
            finally:
                if idx:
                    w[:, idx] = old
                check(torch.equal(w[:, idx], old), "Rollback")
            check(torch.isfinite(y).all(), "Logits")
            if arm == "clean":
                baseline = y.clone()
            if arm in ["sham", "replay"]:
                check(torch.equal(baseline, y), "Drift")
            rec[arm] = {
                "logp": y.double().log_softmax(1)[range(len(texts)), targets].tolist(),
                "hits": (y.argmax(1) == targets).tolist(),
            }
        results.append(rec)
        print(now(), len(results), panel["digits"], flush=True)
    check(lock == digest(plan), "Inputs changed")
    save(
        out / "observations.json",
        {
            "inputs_sha256": lock,
            "results": results,
            "completed": now(),
            "checks_passed": True,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.out, args.commit, args.repeat)
