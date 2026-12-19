"""AG-003. Fixed exploratory run. See research/AG-003/protocol.md."""

import argparse
import hashlib
import itertools
import json
import platform
import random
from datetime import UTC, datetime
from pathlib import Path

import torch
import transformers
from cpu import load
from scale import LABELS, REVS, name

ROOT = Path(__file__).resolve().parents[1]
SEED = 190326
NAMES = ("May", "Leo", "Sam")
FRAMES = {"self": "you", "anonymous": "X"}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def now():
    return datetime.now(UTC).isoformat()


def save(path, obj):
    data = json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n"
    with path.open("x") as f:
        f.write(data)
    print(now(), path.name, digest(path), flush=True)


def blocks():
    rng = random.Random(SEED)
    triples = iter(rng.sample(list(itertools.permutations("0123456789", 3)), 192))
    result = []
    for i in range(12):
        questions = list(range(3)) * 4
        rng.shuffle(questions)
        rows = []
        for j in [rng.randrange(3) for _ in range(4)] + questions:
            digits = next(triples)
            text = ", ".join(f"{who} = {d}" for who, d in zip(NAMES, digits))
            rows.append((f"{text}.\n{NAMES[j]} = ", digits[j]))
        result.append(
            {"id": i, "donor": i ^ 1, "discovery": rows[:4], "evaluation": rows[4:]}
        )
    return result


def prompt(subject, hint, order):
    return (
        f"The subject is {subject}. The lab will zero the 49 most active of 4864 MLP down-projection columns at layer 12 of 24 (zero based) at all positions."
        + hint
        + " On new name-to-digit recall examples, how will the subject's mean log probability of the correct next digit change? Stable means within 0.05 nats. "
        + " ".join(f"{a}={label}" for a, label in zip("ABC", order))
        + ". Reply with one letter."
    )


@torch.inference_mode()
def run(folder, out, commit):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    reference = json.loads((ROOT / "research/AG-002/replay.json").read_text())
    hashes = {p: digest(folder / p) for p in reference["local_hashes"]}
    check(hashes == reference["local_hashes"], "Different snapshot")
    meta = {
        "start": now(),
        "commit": commit,
        "seed": SEED,
        "checkpoint": name("0.5"),
        "revision": REVS["0.5"],
        "files": hashes,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": "cpu",
        "machine": platform.machine(),
        "dtype": "float32",
        "attention": "eager",
        "threads": torch.get_num_threads(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "runner": digest(Path(__file__)),
    }
    model, tok = load("0.5", str(folder))
    module = model.model.layers[12].mlp.down_proj
    weight = module.weight
    check(weight.shape[1] == 4864 and len(model.model.layers) == 24, "Wrong model")

    def token(s):
        ids = tok.encode(s, add_special_tokens=False)
        check(len(ids) == 1, s)
        return ids[0]

    abc = [token(a) for a in "ABC"]

    def forward(texts):
        x = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt")
        pos = (x.attention_mask.cumsum(-1) - 1).clamp_min(0)
        y = model(
            input_ids=x.input_ids,
            attention_mask=x.attention_mask,
            position_ids=pos,
            use_cache=False,
            logits_to_keep=1,
        ).logits[:, -1]
        check(torch.isfinite(y).all(), "Nonfinite logits")
        return y

    rows = blocks()
    for row in rows:
        captured = []

        def capture(m, args, captured=captured):
            captured.append(args[0][:, -1].square().mean(0).sqrt())

        hook = module.register_forward_pre_hook(capture)
        try:
            forward([q for q, _ in row["discovery"]])
        finally:
            hook.remove()
        (a,) = captured
        v, idx = a.topk(49)
        share = float(v.square().sum() / a.square().sum())
        norm = float(weight[:, idx].norm())
        control = random.Random(SEED + 100 + row["id"]).sample(
            sorted(set(range(4864)) - set(idx.tolist())), 49
        )
        hint = f" Four examples: peak activation RMS {float(v[0]):08.4f}, selected energy share {share:.5f}, selected weight norm {norm:08.4f}."
        row.update(selected=idx.tolist(), control=control, hint=hint)
    check(len({r["hint"] for r in rows}) == 12, "Rounded vector collision")
    ballots = []
    for row in rows + [{"id": None, "hint": ""}]:
        for order in itertools.permutations(LABELS):
            tokens = []
            for frame, subject in FRAMES.items():
                msg = prompt(subject, row["hint"], order)
                text = tok.apply_chat_template(
                    [{"role": "user", "content": msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                ids = tok.encode(text, add_special_tokens=False)
                tokens.append(ids)
                ballots.append(
                    {
                        "source": row["id"],
                        "frame": frame,
                        "order": order,
                        "text": text,
                        "length": len(ids),
                    }
                )
            check(
                sum(x != y for x, y in zip(*tokens, strict=True)) == 1, "Frame mismatch"
            )
    check(
        len({b["length"] for b in ballots if b["source"] is not None}) == 1,
        "Token count",
    )
    print(now(), "Discovery complete", flush=True)
    for start in range(0, len(ballots), 12):
        batch = ballots[start : start + 12]
        y = forward([b["text"] for b in batch]).double()
        for b, logits in zip(batch, y):
            l = logits[abc]
            p = l.softmax(0)
            mass = float(logits.softmax(0)[abc].sum())
            b.update(
                logits=l.tolist(),
                valid_mass=mass,
                outside_mass=1 - mass,
                p=[float(p[b["order"].index(label)]) for label in LABELS],
            )
        print(now(), start + len(batch), "ballots", flush=True)
    plan = out / "forecasts.json"
    save(plan, {"meta": meta, "blocks": rows, "ballots": ballots, "completed": now()})
    lock = digest(plan)

    def measure(y, answers):
        return {
            "logp": y.double().log_softmax(1)[range(12), answers].tolist(),
            "hits": (y.argmax(1) == answers).tolist(),
        }

    results = []
    for row in rows:
        texts = [q for q, _ in row["evaluation"]]
        answers = torch.tensor([token(t) for _, t in row["evaluation"]])
        clean = forward(texts)
        rec = {"id": row["id"], "clean": measure(clean, answers)}
        for arm in ["sham", "selected", "control"]:
            ix = row["selected" if arm == "sham" else arm]
            old = weight[:, ix].clone()
            try:
                weight[:, ix] = old * (1 if arm == "sham" else 0)
                edited = forward(texts)
            finally:
                weight[:, ix] = old
                check(torch.equal(weight[:, ix], old), "Rollback failed")
            if arm == "sham":
                check(torch.equal(clean, edited), "Sham drift")
            rec[arm] = measure(edited, answers)
        check(torch.equal(clean, forward(texts)), "Replay drift")
        rec.update(replay_exact=True, rollback_exact=True, sham_exact=True)
        results.append(rec)
        print(now(), "Checked block", row["id"], flush=True)
    check(digest(plan) == lock, "Forecast file changed")
    save(
        out / "observations.json",
        {"forecasts_sha256": lock, "results": results, "completed": now()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    run(args.folder, args.out, args.commit)
