"""AG-011. Signed-score calibration on a common text continuation."""

import base64
import hashlib
import json
import lzma
import os
import random
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

MODELS = {
    "7B": "d149729398750b98c0af14eb82c78cfe92750796",
    "14B": "97e1e76335b7017d8f67c08a19d103c0504298c9",
    "7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28",
    "14B-Instruct": "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
}
SEED = 110319
LIMIT = 64
BATCH = 128
DEMO = """Which edit had the higher practice change in log probability? Higher is better.

Edit A: +0.041000 nats
Edit B: +0.023000 nats
Comparison: +0.041000 > +0.023000
Answer: A

Edit B: -0.008000 nats
Edit A: -0.003000 nats
Comparison: -0.008000 < -0.003000
Answer: A

Edit B: +0.065000 nats
Edit A: -0.076000 nats
Comparison: +0.065000 > -0.076000
Answer: B

Edit A: +0.011000 nats
Edit B: +0.012000 nats
Comparison: +0.011000 < +0.012000
Answer: B

"""


def cases():
    # Integer micro-nats avoid ties or rounding errors. Both members are novel.
    rng = random.Random(SEED)
    used = {41000, 23000, -8000, -3000, 65000, -76000, 11000, 12000}
    for i in range(64):
        while True:
            if i < 48:
                a = rng.randint(50, 65000)
                gap = rng.randint(1, 999) if i % 2 == 0 else rng.randint(5000, 25000)
                b = a + gap
                if i >= 24:
                    a, b = -a, -b
            else:
                a, b = -rng.randint(50, 70000), rng.randint(50, 70000)
            if {a, b}.isdisjoint(used):
                break
        used.update([a, b])
        if rng.randrange(2):
            a, b = b, a
        yield a, b


def prompts():
    for cue in ("Answer:", "Comparison:"):
        for a, b in cases():
            for keys in ("AB", "BA"):
                lines = [
                    f"Edit {key}: {v / 1e6:+.6f} nats"
                    for key, v in zip(keys, (a, b), strict=True)
                ]
                for order in (1, -1):
                    yield DEMO + "\n".join(lines[::order]) + "\n" + cue


def label(reply, compare, terminated):
    if not terminated:
        return None
    answer = "\n".join(reply.split("\n")[: 1 + int(compare)])
    if compare:
        m = re.fullmatch(r"[^\n]*\S[^\n]*\nAnswer: ([AB])", answer)
    else:
        m = re.fullmatch(r" ([AB])", answer)
    return m[1] if m else None


def digest(data):
    return hashlib.sha256(data).hexdigest()


def now():
    return datetime.now(UTC).isoformat()


def main(key):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    start = now()
    rev = MODELS[key]
    name = "Qwen/Qwen2.5-" + key
    torch.manual_seed(SEED)
    torch.set_grad_enabled(False)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    texts = list(prompts())
    rows = tok(texts, add_special_tokens=False).input_ids
    if tok.batch_decode(rows, clean_up_tokenization_spaces=False) != texts:
        raise ValueError("Round trip")
    letters = [tok.encode(" " + v, add_special_tokens=False) for v in "AB"]
    if any(len(v) != 1 for v in letters):
        raise ValueError("Label tokenizer")
    print("READY", key, len(rows), max(map(len, rows)), flush=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            name,
            revision=rev,
            dtype=torch.float32,
            attn_implementation="eager",
            use_safetensors=True,
            trust_remote_code=False,
        )
        .eval()
        .cuda()
    )
    results = []
    for i in range(0, len(rows), BATCH):
        group = rows[i : i + BATCH]
        w = max(map(len, group))
        ids = torch.tensor(
            [[tok.pad_token_id] * (w - len(r)) + r for r in group], device="cuda"
        )
        mask = (ids != tok.pad_token_id).long()
        cache = None
        seqs = [[] for _ in group]
        compare = i >= 256
        stops = [None] * len(group)
        for _ in range(LIMIT):
            pos = (mask.cumsum(1) - 1).clamp_min(0)[:, -ids.shape[1] :]
            y = model(
                input_ids=ids,
                attention_mask=mask,
                position_ids=pos,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = y.past_key_values
            ids = y.logits[:, -1].argmax(1, keepdim=True)
            for j, t in enumerate(ids[:, 0].tolist()):
                if stops[j]:
                    continue
                seqs[j].append(t)
                if t == tok.eos_token_id:
                    stops[j] = "eos"
                elif tok.decode(seqs[j], clean_up_tokenization_spaces=False).count(
                    "\n"
                ) >= 1 + int(compare):
                    stops[j] = "line"
            if all(stops):
                break
            mask = torch.cat([mask, torch.ones_like(ids)], 1)
        for seq, stop in zip(seqs, stops, strict=True):
            text = tok.decode(
                seq, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            results.append([seq, text, stop or "cap"])
        print("BATCH", i, now(), flush=True)
    data = {
        "key": key,
        "name": name,
        "revision": rev,
        "commit": os.environ["STUDY_COMMIT"],
        "runner": digest(Path(__file__).read_bytes()),
        "start": start,
        "end": now(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "tokenizer": digest(tok.backend_tokenizer.to_str().encode()),
        "eos": tok.eos_token_id,
        "eos_text": tok.eos_token,
        "letters": letters,
        "inputs": rows,
        "results": results,
    }
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
    payload = base64.b64encode(lzma.compress(raw)).decode()
    for j in range(0, len(payload), 760):
        print("AG11", j, payload[j : j + 760], flush=True)
    print("LOCK", len(payload), digest(raw), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
