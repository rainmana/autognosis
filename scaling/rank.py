"""AG-008. Matched ranking of two MLP edits from discovery summaries."""

import base64
import hashlib
import itertools
import json
import math
import os
import platform
import random
import struct
import zlib
from datetime import UTC, datetime
from pathlib import Path

N = 320
SEEDS = (80107, 80207)
BETA = (-0.032782105844407716, 0.6264103019791316, 0.019128835206591026)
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
            line = ", ".join(f"{n} = {v}" for n, v in zip(names, d))
            rows.append((f"{line}.\n{names[q]} = ", d[q]))
        yield rows


def predict(x):
    return math.fsum(b * (a - c) for a, c, b in zip(x[:3], x[3:], BETA, strict=True))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def emit(key, data):
    s = base64.b64encode(zlib.compress(data, 9)).decode()
    for i in range(0, len(s), 760):
        print("AG8", key, i, s[i : i + 760], flush=True)
    print("LOCK", key, len(s), digest(data), flush=True)


def now():
    return datetime.now(UTC).isoformat()


def main():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    seed = int(os.environ["PANEL"])
    check(seed in SEEDS, "Seed")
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
    ids = torch.tensor(tokens, device="cuda").view(N, 32, -1)
    digit = {t: tok.encode(t, add_special_tokens=False) for t in "0123456789"}
    check(all(len(v) == 1 for v in digit.values()), "Digit")
    targets = torch.tensor([digit[t][0] for q, t in prompts], device="cuda").view(N, 32)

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
    preds = [predict(hints[j] + hints[j + 1]) for j in range(0, len(hints), 2)]
    check(all(map(math.isfinite, preds)), "Predictions")
    indices = ix.cpu().tolist()
    payload = b"".join(struct.pack("<189H", *sorted(row)) for row in indices)
    meta.update(columns=digest(payload), forecast_time=now())
    lock = json.dumps([hints, preds], separators=(",", ":")).encode()
    meta["forecast"] = digest(lock)
    print("FORECAST", meta["forecast"], meta["columns"], flush=True)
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
    test = ids[0, 8:]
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
    values = []
    for i in range(0, N, 8):
        batch = ids[i : i + 8, 8:].flatten(0, 1)
        t = targets[i : i + 8, 8:].reshape(-1, 1)
        arms = []
        for j in (-1, 0, 1):
            y = (
                run(batch)
                if j < 0
                else masked(batch, masks[i : i + 8, j].repeat_interleave(24, 0))
            )
            arms.append(y.log_softmax(1).gather(1, t).view(8, 24))
        values.append(torch.stack(arms, 1))
        if i % 64 == 0:
            print("BATCH", i, now(), flush=True)
    v = torch.cat(values)
    check(torch.isfinite(v).all(), "Values")
    scores = v.cpu().reshape(-1).tolist()
    logp = struct.pack("<" + str(len(scores)) + "f", *scores)
    meta.update(logp=digest(logp), finished=now(), checks=True)
    sums = v.double().view(N, 3, 2, 12).sum(3).flatten().cpu().tolist()
    record = json.dumps(
        {"meta": meta, "hints": hints, "preds": preds, "sums": sums},
        allow_nan=False,
        separators=(",", ":"),
    ).encode()
    emit("columns", payload)
    emit("items", logp)
    emit("record", record)


if __name__ == "__main__":
    main()
