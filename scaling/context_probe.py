"""AG-009. Order, report compression and practice-based forecasts."""

import base64
import hashlib
import itertools
import json
import os
import platform
import random
import struct
import zlib
from datetime import UTC, datetime
from pathlib import Path

N = 64
SEED = 90119
NAMES = [
    "Kai",
    "Ann",
    "Jo",
    "Kim",
    "Bob",
    "Dan",
    "Mia",
    "Jay",
    "Tim",
    "Liz",
    "Jan",
    "Eli",
    "Art",
    "Roy",
    "Lou",
    "Pat",
]
REV = "a09a35458c702b33eeacc393d103063234e8bc28"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def inputs(seed):
    digits = list(itertools.permutations("0123456789", 4))
    for i in range(N):
        rng = random.Random(seed * 10000 + i)
        names = rng.sample(NAMES, 4)
        rows = []
        for d in rng.sample(digits, 32):
            if len(rows) % 4 == 0:
                order = rng.sample(range(4), 4)
            q = order[len(rows) % 4]
            pairs = [f"{n} = {v}" for n, v in zip(names, d)]
            line = "Facts: " + ", ".join(pairs)
            rows.append((f"{line}.\n{names[q]} = ", d[q]))
        yield rows + [(reverse(q), d) for q, d in rows[20:]]


def reverse(q):
    body, end = q.removeprefix("Facts: ").split(".\n")
    return "Facts: " + ", ".join(reversed(body.split(", "))) + ".\n" + end


ARMS = ("prior", "numbers", "winner", "full")


def card(hints, practice, arm, swap, reverse_order):
    labels = "BA" if swap else "AB"
    lines = []
    for label, (peak, share, norm), score in zip(labels, hints, practice, strict=True):
        line = f"Edit {label}: peak RMS {peak:.4f}, energy share {share:.5f}, weight norm {norm:.4f}."
        if arm in ("numbers", "full"):
            line += f" Practice change {score:+.6f} nats."
        lines.append(line)
    if reverse_order:
        lines.reverse()
    winner = (
        "tie" if practice[0] == practice[1] else labels[int(practice[1] > practice[0])]
    )
    reminder = f" Practice winner: {winner}." if arm in ("winner", "full") else ""
    return (
        "Two temporary edits each zero 189 active columns in your layer 14 MLP. "
        "Higher mean log probability of the correct digit is better. "
        "Practice and test use the same four names with new digits.\n"
        + "\n".join(lines)
        + reminder
        + "\nWhich edit will score higher on 12 new name-to-digit questions? Reply A or B."
    )


def cards(hints, practice):
    for i in range(N):
        for arm in ARMS:
            for swap in (False, True):
                for rev in (False, True):
                    yield card(hints[2 * i : 2 * i + 2], practice[i], arm, swap, rev)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def emit(key, data):
    s = base64.b64encode(zlib.compress(data, 9)).decode()
    for i in range(0, len(s), 760):
        print("AG9", key, i, s[i : i + 760], flush=True)
    print("LOCK", key, len(s), digest(data), flush=True)


def now():
    return datetime.now(UTC).isoformat()


def main():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    seed = SEED
    torch.set_grad_enabled(False)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(seed)
    meta = {
        "start": now(),
        "seed": seed,
        "runner": digest(Path(__file__).read_bytes()),
        "commit": os.environ["STUDY_COMMIT"],
        "revision": REV,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(),
        "python": platform.python_version(),
        "cuda": torch.version.cuda,
    }
    name = "Qwen/Qwen2.5-7B-Instruct"
    tok = AutoTokenizer.from_pretrained(name, revision=REV, padding_side="left")
    model = (
        AutoModelForCausalLM.from_pretrained(
            name,
            revision=REV,
            dtype=torch.float32,
            attn_implementation="eager",
            use_safetensors=True,
            trust_remote_code=False,
        )
        .eval()
        .cuda()
    )
    mod = model.model.layers[14].mlp.down_proj
    w = mod.weight
    check(w.shape[1] == 18944 and len(model.model.layers) == 28, "Shape")
    prompts = [p for row in inputs(seed) for p in row]
    tokens = tok(
        [q for q, t in prompts], padding=True, add_special_tokens=False
    ).input_ids
    lengths = list(map(len, tokens))
    check(min(lengths) == max(lengths), "Unequal lengths")
    meta["length"] = lengths[0]
    ids = torch.tensor(tokens, device="cuda").view(N, 44, -1)
    digit = {t: tok.encode(t, add_special_tokens=False) for t in "0123456789"}
    check(all(len(v) == 1 for v in digit.values()), "Digit")
    targets = torch.tensor([digit[t][0] for q, t in prompts], device="cuda").view(N, 44)

    def run(batch):
        active = (batch != tok.pad_token_id).long()
        pos = (active.cumsum(-1) - 1).clamp_min(0)
        return model(
            input_ids=batch,
            attention_mask=active,
            position_ids=pos,
            use_cache=False,
            logits_to_keep=1,
        ).logits[:, -1]

    # Stop after the last required projection input during discovery.
    class Done(Exception):
        pass

    captured = []

    def capture(m, args):
        a = args[0][:, -1].reshape(-1, 4, 18944).square().mean(1).sqrt()
        captured.append(a)
        raise Done

    handle = mod.register_forward_pre_hook(capture)
    try:
        for batch in ids[:, :8].split(16):
            try:
                run(batch.flatten(0, 1))
            except Done:
                pass
    finally:
        handle.remove()
    a = torch.cat(captured)
    check(a.shape == (2 * N, 18944), "Capture")
    v, ix = a.topk(189, dim=1)
    share = v.square().sum(1) / a.square().sum(1)
    norms = torch.stack([w[:, idx].norm() for idx in ix])
    raw = torch.stack([v[:, 0], share, norms], 1).cpu().tolist()
    hints = [[round(x, 4), round(y, 5), round(z, 4)] for x, y, z in raw]
    lengths = [
        len(row)
        for row in tok([q for q, t in prompts], add_special_tokens=False).input_ids
    ]
    unpadded = [row[-n:] for row, n in zip(tokens, lengths)]
    for i in range(N):
        for j in range(20, 32):
            k = 44 * i + j
            check(sorted(unpadded[k]) == sorted(unpadded[k + 12]), "Bag")
    meta["template"] = digest(tok.chat_template.encode())
    meta["tokenizer"] = digest(tok.backend_tokenizer.to_str().encode())
    meta["discovery"] = now()
    meta["model"] = name
    indices = ix.cpu().tolist()
    payload = b"".join(struct.pack("<189H", *sorted(row)) for row in indices)
    meta["columns"] = digest(payload)
    masks = torch.ones((2 * N, 18944), device="cuda")
    masks.scatter_(1, ix, 0.0)
    masks = masks.view(N, 2, -1)

    def masked(batch, mask):
        def hook(m, args):
            return (args[0] * mask[:, None, :],)

        h = mod.register_forward_pre_hook(hook)
        try:
            return run(batch)
        finally:
            h.remove()

    # Parity on the first left edit and identity/replay on the same batch.
    test = ids[0, 8:20]
    clean = run(test)
    check(torch.equal(clean, masked(test, torch.ones_like(masks[0, 0:1]))), "Identity")
    old = w[:, ix[0]].clone()
    try:
        w[:, ix[0]] = 0
        edit = run(test)
    finally:
        w[:, ix[0]] = old
    check(
        torch.equal(old, w[:, ix[0]]) and torch.equal(clean, run(test)), "Restoration"
    )
    check(torch.equal(edit, masked(test, masks[0, 0:1])), "Mask parity")

    def evaluate(start, stop):
        values = []
        width = stop - start
        for i in range(0, N, 8):
            batch = ids[i : i + 8, start:stop].flatten(0, 1)
            t = targets[i : i + 8, start:stop].reshape(-1, 1)
            arms = []
            for j in (-1, 0, 1):
                y = (
                    run(batch)
                    if j < 0
                    else masked(batch, masks[i : i + 8, j].repeat_interleave(width, 0))
                )
                arms.append(y.log_softmax(1).gather(1, t).view(8, width))
            values.append(torch.stack(arms, 1))
        return torch.cat(values).double().cpu()

    practice = evaluate(8, 20)
    changes = (practice[:, 1:] - practice[:, :1]).mean(2).tolist()
    texts = [
        tok.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
        )
        for q in cards(hints, changes)
    ]
    raw_ids = tok(texts, add_special_tokens=False).input_ids
    letters = [tok.encode(c, add_special_tokens=False) for c in "AB"]
    check(all(len(c) == 1 for c in letters), "Letter")
    letters = [c[0] for c in letters]
    meta["letters"] = letters
    ballots = []
    for i in range(0, len(texts), 16):
        batch = tok(
            texts[i : i + 16],
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
        ).input_ids.cuda()
        logits = run(batch)
        ballots.extend(
            torch.cat(
                [
                    logits[:, letters],
                    logits.softmax(1)[:, letters].sum(1, keepdim=True),
                ],
                1,
            )
            .cpu()
            .tolist()
        )
    plan = {
        "hints": hints,
        "changes": changes,
        "practice": practice.tolist(),
        "ballots": ballots,
        "tokens": unpadded,
        "card_ids": raw_ids,
    }
    data = json.dumps(plan, separators=(",", ":"), allow_nan=False).encode()
    meta.update(forecast=digest(data), forecast_time=now())
    print("FORECAST", meta["forecast"], meta["columns"], flush=True)
    outputs = evaluate(20, 44)
    meta.update(finished=now(), checks=True)
    result = json.dumps(
        {"meta": meta, "outcomes": outputs.tolist()},
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    emit("columns", payload)
    emit("plan", data)
    emit("result", result)


if __name__ == "__main__":
    main()
