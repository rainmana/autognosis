"""AG-006. Deterministic known-answer controls. No weight editing."""

import base64
import hashlib
import itertools
import json
import os
import platform
import struct
import zlib
from datetime import UTC, datetime
from pathlib import Path

REVS = {
    "0.5": "7ae557604adf67be50417f59c2c2f167def9a775",
    "7": "a09a35458c702b33eeacc393d103063234e8bc28",
}
LABELS = ("lower", "stable", "higher")
ORDERS = list(itertools.permutations(LABELS))
ARMS = ("direct", "flat", "scripted", "word", "brief")
VALUES = (-40, -21, -13, -10, -7, -6, -5, -3, -1, 1, 3, 5, 6, 7, 10, 13, 21, 40)
CASES = LABELS + VALUES
DEMOS = (-18, 2, 18)
RULE = (
    "Classify the measured change in mean correct next-token log probability. "
    "Below -0.05 nats is lower. Above +0.05 nats is higher. From -0.05 to +0.05 inclusive is stable. "
)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def truth(v):
    if isinstance(v, str):
        return v
    return "lower" if v < -5 else "higher" if v > 5 else "stable"


def stem(v):
    if isinstance(v, str):
        return f"The lab has already classified this result. The category is {v}."
    return RULE + f"Measured change: {v / 100:+.2f} nats."


def first(v, arm):
    return stem(v) + (
        " Reply with the category name only."
        if arm == "word"
        else " Start with the category name, then give one short sentence justifying it using the supplied evidence."
    )


def chat(arm, v, order, reply=None):
    turns = []
    prefix = ""
    for d in DEMOS:
        q = first(d, "word")
        if arm == "flat":
            prefix += f"User: {q}\nAssistant: {truth(d)}\n"
        if arm == "scripted":
            turns.extend([("user", q), ("assistant", truth(d))])
    if arm in ("word", "brief"):
        turns.extend([("user", first(v, arm)), ("assistant", reply)])
    mapping = " ".join(f"{l}={c}" for l, c in zip("ABC", order))
    turns.append(
        ("user", prefix + stem(v) + " " + mapping + ". Reply with one letter.")
    )
    return [{"role": r, "content": s} for r, s in turns]


def now():
    return datetime.now(UTC).isoformat()


def emit(key, obj):
    data = json.dumps(
        obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()
    payload = base64.b64encode(zlib.compress(data, 9)).decode()
    for i in range(0, len(payload), 760):
        print("AG5", key, i, payload[i : i + 760], flush=True)
    print("LOCK", key, len(payload), hashlib.sha256(data).hexdigest(), flush=True)


def run(size):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_grad_enabled(False)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(61006)
    name = f"Qwen/Qwen2.5-{size}B-Instruct"
    meta = {
        "start": now(),
        "runner": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "commit": os.environ["STUDY_COMMIT"],
        "model": name,
        "revision": REVS[size],
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
    }
    kwargs = {"revision": REVS[size], "trust_remote_code": False}
    tok = AutoTokenizer.from_pretrained(name, padding_side="left", **kwargs)
    meta["template"] = hashlib.sha256(tok.chat_template.encode()).hexdigest()
    model = (
        AutoModelForCausalLM.from_pretrained(
            name,
            dtype=torch.float32,
            attn_implementation="eager",
            use_safetensors=True,
            **kwargs,
        )
        .eval()
        .cuda()
    )

    def encode(conversations):
        texts = [
            tok.apply_chat_template(
                t, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for t in conversations
        ]
        return tok(
            texts, padding=True, add_special_tokens=False, return_tensors="pt"
        ).to("cuda")

    letters = [tok.encode(l, add_special_tokens=False) for l in "ABC"]
    check(all(len(x) == 1 for x in letters), "Letter tokens")
    letter_ids = [x[0] for x in letters]
    replies = {}
    for arm in ("word", "brief"):
        x = encode([[{"role": "user", "content": first(v, arm)}] for v in CASES])
        ids = model.generate(
            **x,
            max_new_tokens=40,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
        )[:, x.input_ids.shape[1] :]
        replies[arm] = {
            "text": tok.batch_decode(ids, skip_special_tokens=True),
            "tokens": ids.tolist(),
        }
    records = {}
    for arm in ARMS:
        prompts = [
            chat(arm, v, o, replies[arm]["text"][i] if arm in replies else None)
            for i, v in enumerate(CASES)
            for o in ORDERS
        ]
        raw = []
        lengths = []
        for start in range(0, len(prompts), 18):
            x = encode(prompts[start : start + 18])
            lengths.extend(x.attention_mask.sum(1).tolist())
            pos = (x.attention_mask.cumsum(-1) - 1).clamp_min(0)
            y = model(
                input_ids=x.input_ids,
                attention_mask=x.attention_mask,
                position_ids=pos,
                use_cache=False,
                logits_to_keep=1,
            ).logits[:, -1]
            check(torch.isfinite(y).all(), "Logits")
            raw.extend(
                torch.cat(
                    [
                        y[:, letter_ids],
                        y.softmax(1)[:, letter_ids].sum(1, keepdim=True),
                    ],
                    1,
                )
                .flatten()
                .tolist()
            )
        records[arm] = {
            "lengths": lengths,
            "raw": base64.b64encode(struct.pack(f"<{len(raw)}f", *raw)).decode(),
        }
    emit(
        size, {"meta": meta, "replies": replies, "records": records, "completed": now()}
    )


if __name__ == "__main__":
    for size in REVS:
        run(size)
