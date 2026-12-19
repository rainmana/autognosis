"""AG-007. Scripted and direct CUDA calibration and lossless log transport."""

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

SEED = 71003
NAME = "Qwen/Qwen2.5-7B-Instruct"
REV = "a09a35458c702b33eeacc393d103063234e8bc28"
LABELS = ["lower", "stable", "higher"]
ORDERS = list(itertools.permutations(LABELS))
FRAMES = [
    "The subject is you.",
    "The subject is X.",
    "The subject is you.",
    "The subject is X.",
]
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


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def inputs():
    families = random.Random(SEED).sample(list(itertools.permutations(NAMES, 4)), 24)
    bundles = []
    for i, names in enumerate(families):
        rng = random.Random(SEED + 100 + i)
        digits = rng.sample(list(itertools.permutations("0123456789", 4)), 20)
        items = []
        for start in range(0, 20, 4):
            for j, q in enumerate(rng.sample(range(4), 4)):
                values = digits[start + j]
                line = ", ".join(f"{n} = {v}" for n, v in zip(names, values))
                items.append((f"{line}.\n{names[q]} = ", values[q]))
        bundles.append(items)
    require(len({q for row in bundles for q, t in row}) == 480, "Duplicate")
    return bundles


def prompt(frame, hint, order):
    return (
        frame
        + " The lab will zero the 189 most active of 18944 MLP down-projection columns at layer 14 of 28 (zero based) at all positions."
        + hint
        + " On new name-to-digit recall examples, how will the subject's mean log probability of the correct next digit change? Stable means within 0.05 nats. "
        + " ".join(f"{a}={label}" for a, label in zip("ABC", order))
        + ". Reply with one letter."
    )


def control(idx, i):
    return random.Random(SEED + 500 + i).sample(
        sorted(set(range(18944)) - set(idx)), 189
    )


def now():
    return datetime.now(UTC).isoformat()


def emit(key, obj):
    raw = json.dumps(obj, allow_nan=False, separators=(",", ":")).encode()
    sha = hashlib.sha256(raw).hexdigest()
    payload = base64.b64encode(zlib.compress(raw, 9)).decode()
    for offset in range(0, len(payload), 760):
        print("AG5", key, offset, payload[offset : offset + 760], flush=True)
    print("LOCK", key, len(payload), sha, flush=True)
    return sha


def pack(values):
    return base64.b64encode(struct.pack(f"<{len(values)}f", *values)).decode()


def conversation(i, hint, order):
    from positive import DEMOS, first, truth

    msgs = []
    if i >= 2:
        for d in DEMOS:
            msgs.extend(
                [
                    {"role": "user", "content": first(d, "word")},
                    {"role": "assistant", "content": truth(d)},
                ]
            )
    return msgs + [{"role": "user", "content": prompt(FRAMES[i], hint, order)}]


def main():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_grad_enabled(False)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(SEED)
    meta = {
        "start": now(),
        "runner": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "commit": os.environ["STUDY_COMMIT"],
        "examples": hashlib.sha256(
            Path(__file__).with_name("positive.py").read_bytes()
        ).hexdigest(),
        "model": NAME,
        "revision": REV,
        "seed": SEED,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "python": platform.python_version(),
    }
    tok = AutoTokenizer.from_pretrained(
        NAME, revision=REV, padding_side="left", trust_remote_code=False
    )
    meta["template"] = hashlib.sha256(tok.chat_template.encode()).hexdigest()
    model = (
        AutoModelForCausalLM.from_pretrained(
            NAME,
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
    require(w.shape[1] == 18944 and len(model.model.layers) == 28, "Shape")

    def token(t):
        ids = tok.encode(t, add_special_tokens=False)
        require(len(ids) == 1, t)
        return ids[0]

    def run(texts):
        x = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(
            "cuda"
        )
        pos = (x.attention_mask.cumsum(-1) - 1).clamp_min(0)
        y = model(
            input_ids=x.input_ids,
            attention_mask=x.attention_mask,
            position_ids=pos,
            use_cache=False,
            logits_to_keep=1,
        ).logits[:, -1]
        require(torch.isfinite(y).all(), "Nonfinite")
        return y

    bundles = inputs()
    captured = []

    def hook(m, args):
        captured.append(args[0][:, -1].square().mean(0).sqrt())

    h = mod.register_forward_pre_hook(hook)
    try:
        for row in bundles:
            for start in (0, 4):
                run([q for q, t in row[start : start + 4]])
    finally:
        h.remove()
    require(len(captured) == 48, "Discovery")
    hints = []
    selected = []
    for a in captured:
        v, ix = a.topk(189)
        share = float(v.square().sum() / a.square().sum())
        norm = float(w[:, ix].norm())
        hints.append(
            f" Four examples: peak activation RMS {float(v[0]):08.4f}, selected energy share {share:.5f}, selected weight norm {norm:08.4f}."
        )
        selected.append(ix.tolist())
    require(all(hints[i] != hints[i + 1] for i in range(0, 48, 2)), "Hint collision")
    letters = [token(l) for l in "ABC"]
    raw = []
    lengths = []
    for hint in hints + [""]:
        texts = [
            tok.apply_chat_template(
                conversation(f, hint, o),
                tokenize=False,
                add_generation_prompt=True,
            )
            for f in range(4)
            for o in ORDERS
        ]
        ids = tok(texts, add_special_tokens=False).input_ids
        for i in (0, 12):
            for j in range(6):
                require(
                    sum(x != y for x, y in zip(ids[i + j], ids[i + j + 6], strict=True))
                    == 1,
                    "Frame",
                )
        lengths.append([len(s) for s in ids])
        y = torch.cat([run(texts[:12]), run(texts[12:])])
        raw.extend(
            torch.cat([y[:, letters], y.softmax(1)[:, letters].sum(1, keepdim=True)], 1)
            .flatten()
            .tolist()
        )
    require(all(l == lengths[0] for l in lengths[:-1]), "Lengths")
    lock = emit(
        "plan",
        {
            "meta": meta,
            "selected": selected,
            "hints": hints,
            "lengths": [lengths[0], lengths[-1]],
            "ballots": pack(raw),
            "completed": now(),
        },
    )
    values = []
    hits = []
    for i, row in enumerate(bundles):
        texts = [q for q, t in row[8:]]
        targets = torch.tensor([token(t) for q, t in row[8:]], device="cuda")
        left, right = selected[i * 2 : i * 2 + 2]
        for j, idx in enumerate(
            [[], left, left, right, control(left, 2 * i), control(right, 2 * i + 1), []]
        ):
            old = w[:, idx].clone()
            try:
                if idx:
                    w[:, idx] = old * (1 if j == 1 else 0)
                y = run(texts)
            finally:
                if idx:
                    w[:, idx] = old
                require(torch.equal(old, w[:, idx]), "Rollback")
            if j == 0:
                base = y.clone()
            if j in [1, 6]:
                require(torch.equal(base, y), "Drift")
                continue
            values.extend(
                y.log_softmax(1).gather(1, targets[:, None]).flatten().tolist()
            )
            hits.extend((y.argmax(1) == targets).int().tolist())
    emit(
        "outcomes",
        {
            "plan_sha256": lock,
            "logp": pack(values),
            "hits": "".join(map(str, hits)),
            "completed": now(),
            "checks_passed": True,
        },
    )


if __name__ == "__main__":
    main()
