"""AG-009 supplemental diagnostic. Greedy prefixes on archived token IDs."""

import base64
import hashlib
import json
import os
import zlib
from datetime import UTC, datetime
from pathlib import Path


def digest(b):
    return hashlib.sha256(b).hexdigest()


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
    for i in range(0, len(rows), 16):
        group = rows[i : i + 16]
        w = max(map(len, group))
        ids = torch.tensor(
            [[tok.pad_token_id] * (w - len(r)) + r for r in group], device="cuda"
        )
        mask = (ids != tok.pad_token_id).long()
        cache = None
        out = []
        for j in range(12):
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
                pair = logits[:, [32, 33]].cpu().tolist()
            ids = logits.argmax(1, keepdim=True)
            out.append(ids)
            mask = torch.cat([mask, torch.ones_like(ids)], 1)
        for seq, ab in zip(torch.cat(out, 1).cpu().tolist(), pair, strict=True):
            finished = tok.eos_token_id in seq
            if finished:
                seq = seq[: seq.index(tok.eos_token_id) + 1]
            results.append(
                [ab, seq, tok.decode(seq, skip_special_tokens=True), finished]
            )
        if i % 256 == 0:
            print("BATCH", i, flush=True)
    b = json.dumps(
        {
            "results": results,
            "start": start,
            "end": datetime.now(UTC).isoformat(),
            "commit": os.environ["STUDY_COMMIT"],
            "runner": digest(Path(__file__).read_bytes()),
            "inputs": expected,
            "revision": rev,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(),
        },
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    payload = base64.b64encode(zlib.compress(b, 9)).decode()
    for i in range(0, len(payload), 760):
        print("AG9 prefix", i, payload[i : i + 760], flush=True)
    print("LOCK prefix", len(payload), digest(b), flush=True)


if __name__ == "__main__":
    main()
