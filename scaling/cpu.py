"""FP32 CPU pilot. Stream linear weights from BF16 on memory-limited hosts."""

import argparse
from pathlib import Path
import json
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from scale import REVS, trial, name


class StreamLinear(torch.nn.Linear):
    def forward(self, x):
        bias = self.bias.float() if self.bias is not None else None
        return F.linear(x.float(), self.weight.float(), bias)


class StreamEmbedding(torch.nn.Embedding):
    def forward(self, x):
        return super().forward(x).float()


def load(size, folder=None, stream=False):
    kwargs = {"trust_remote_code": False, "local_files_only": bool(folder)}
    if not folder:
        kwargs["revision"] = REVS[size]
    path = folder or name(size)
    tok = AutoTokenizer.from_pretrained(path, padding_side="left", **kwargs)
    model = AutoModelForCausalLM.from_pretrained(
        path,
        use_safetensors=True,
        dtype=torch.bfloat16 if stream else torch.float32,
        attn_implementation="eager",
        **kwargs,
    ).eval()
    if stream:
        if size == "27":
            raise ValueError("Use the GPU runner for the hybrid checkpoint.")
        for m in model.modules():
            if type(m) is torch.nn.Linear:
                m.__class__ = StreamLinear
            elif type(m) is torch.nn.Embedding:
                m.__class__ = StreamEmbedding
            elif not list(m.children()):
                m.float()
        # Preserve full-precision edits (1.25 is not exact for all BF16 columns).
        for pct in [0.15, 0.5, 0.85]:
            index = round((len(model.model.layers) - 1) * pct)
            model.model.layers[index].mlp.down_proj.float()
    return model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("size", choices=list(REVS))
    ap.add_argument("--folder")
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--seed", type=int, default=73)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("Use a new output file")
    torch.set_num_threads(args.threads)
    model, tok = load(args.size, args.folder, args.stream)
    print("LOADED", args.size, flush=True)
    rows = trial(model, tok, args.size, args.seed)
    with args.out.open("x") as out:
        for row in rows:
            print(json.dumps(row), file=out)
    print("VERIFIED", args.size, args.seed, flush=True)


if __name__ == "__main__":
    main()
