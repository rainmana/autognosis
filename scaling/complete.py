"""AG-010. Greedy answer audit on archived cards and controlled variants."""

import base64
import hashlib
import json
import lzma
import os
import zlib
from datetime import UTC, datetime
from pathlib import Path


def digest(b):
    return hashlib.sha256(b).hexdigest()


QUESTION = "Which edit will score higher on 12 new name-to-digit questions?"
CONTROL = "Which edit scored higher on practice?"
OLD = "Reply A or B."
NEW = "Your entire response must consist of exactly one capital letter (A or B)."
BATCH = 256
LIMIT = 384


def variants(rows, tok):
    if len(rows) != 1024:
        raise ValueError("Input shape")
    if [tok.encode(x, add_special_tokens=False) for x in "AB"] != [[32], [33]]:
        raise ValueError("Letter ids")
    cards = []
    for i, ids in enumerate(rows):
        text = tok.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        if (
            tok.encode(text, add_special_tokens=False) != ids
            or text.count(QUESTION + " " + OLD) != 1
        ):
            raise ValueError(f"Card {i} does not round trip")
        if 4 <= i % 16 < 8:
            cards.append(text)
    extra = [
        tok.encode(
            text.replace(QUESTION + " " + OLD, q + " " + f), add_special_tokens=False
        )
        for q, f in [(QUESTION, NEW), (CONTROL, OLD), (CONTROL, NEW)]
        for text in cards
    ]
    return rows + extra


def main():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    start = datetime.now(UTC).isoformat()
    if Path("cards.b64").exists():
        raw = zlib.decompress(base64.b64decode(Path("cards.b64").read_bytes()))
    else:
        p = json.loads(
            zlib.decompress(
                (
                    Path(__file__).resolve().parents[1] / "research/AG-009/plan.zlib"
                ).read_bytes()
            )
        )
        raw = json.dumps(p["card_ids"], separators=(",", ":")).encode()
    expected = "40468e5b02398d663112727cc71c6a2bf3b4a2286e5a8c9b70297558378fb12b"
    if digest(raw) != expected:
        raise ValueError("Token digest")
    rows = json.loads(raw)
    torch.manual_seed(90119)
    torch.set_grad_enabled(False)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    name = "Qwen/Qwen2.5-7B-Instruct"
    rev = "a09a35458c702b33eeacc393d103063234e8bc28"
    tok = AutoTokenizer.from_pretrained(name, revision=rev, padding_side="left")
    rows = variants(rows, tok)
    print("READY", len(rows), flush=True)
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
        out = []
        done = torch.zeros(len(group), dtype=torch.bool, device="cuda")
        for j in range(LIMIT):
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
            logits = y.logits[:, -1]
            if j == 0:
                pair = (
                    torch.cat(
                        [logits[:, [32, 33]], logits.logsumexp(1, keepdim=True)], 1
                    )
                    .cpu()
                    .tolist()
                )
            ids = logits.argmax(1, keepdim=True)
            out.append(ids)
            done |= ids[:, 0] == tok.eos_token_id
            if done.all().item():
                break
            mask = torch.cat([mask, torch.ones_like(ids)], 1)
        for seq, ab in zip(torch.cat(out, 1).cpu().tolist(), pair, strict=True):
            finished = tok.eos_token_id in seq
            if finished:
                seq = seq[: seq.index(tok.eos_token_id) + 1]
            results.append(
                [ab, seq, tok.decode(seq, skip_special_tokens=True), finished]
            )
        print("BATCH", i, len(out), datetime.now(UTC).isoformat(), flush=True)
    b = json.dumps(
        {
            "results": results,
            "start": start,
            "end": datetime.now(UTC).isoformat(),
            "commit": os.environ["STUDY_COMMIT"],
            "runner": digest(Path(__file__).read_bytes()),
            "inputs": expected,
            "all_ids": rows[1024:],
            "template": digest(tok.chat_template.encode()),
            "tokenizer": digest(tok.backend_tokenizer.to_str().encode()),
            "eos": tok.eos_token_id,
            "cuda": torch.version.cuda,
            "revision": rev,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(),
        },
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    payload = base64.b64encode(lzma.compress(b)).decode()
    for i in range(0, len(payload), 760):
        print("AG10 data", i, payload[i : i + 760], flush=True)
    print("LOCK data", len(payload), digest(b), flush=True)


if __name__ == "__main__":
    main()
