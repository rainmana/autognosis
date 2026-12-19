"""A single model acts as both investigator and experimental subject."""

import hashlib
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def fingerprint(folder):
    h = hashlib.sha256()
    paths = sorted(Path(folder).glob("*.safetensors"))
    if not paths:
        raise ValueError("Expected a local Safetensors checkpoint")
    for path in paths + [Path(folder) / "config.json", Path(folder) / "tokenizer.json"]:
        h.update(path.name.encode())
        with path.open("rb") as f:
            h.update(hashlib.file_digest(f, "sha256").digest())
    return h.hexdigest()


class Brain:
    def __init__(self, folder, device="auto", dtype="auto", batch=8):
        self.identity = fingerprint(folder)
        if device == "auto":
            device = (
                "cuda"
                if torch.cuda.is_available()
                else ("mps" if torch.backends.mps.is_available() else "cpu")
            )
        if dtype == "auto":
            dtype = (
                "float32"
                if device == "cpu"
                else (
                    "bfloat16"
                    if device == "cuda" and torch.cuda.is_bf16_supported()
                    else "float16"
                )
            )
        self.device, self.dtype, self.batch = device, dtype, batch
        self.tok = AutoTokenizer.from_pretrained(
            folder, local_files_only=True, trust_remote_code=False, padding_side="left"
        )
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.net = (
            AutoModelForCausalLM.from_pretrained(
                folder,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                dtype=getattr(torch, dtype),
                attn_implementation="eager",
            )
            .to(device)
            .eval()
        )
        self.net.requires_grad_(False)
        if self.net.config.model_type not in {"qwen2", "qwen3", "llama", "mistral"}:
            raise ValueError("Use a dense Qwen2/2.5, Qwen3, Llama or Mistral decoder.")
        self.layers = self.net.model.layers
        self.width = self.weight(0).shape[1]
        self.calls = 0

    def weight(self, layer):
        if type(layer) is not int or not 0 <= layer < len(self.layers):
            raise ValueError("Layer out of bounds")
        return self.layers[layer].mlp.down_proj.weight

    @contextmanager
    def branch(self, edits):
        """Only the selected columns change in RAM. Unwind overlapping edits LIFO."""
        if len(edits) > 24:
            raise ValueError("Branch limit reached")
        with ExitStack() as undo:
            for edit in edits:
                w = self.weight(edit["layer"])
                ids = edit["columns"]
                factor = edit["factor"]
                if (
                    not 0 < len(ids) <= min(128, self.width // 4)
                    or any(type(i) is not int or not 0 <= i < self.width for i in ids)
                    or len(set(ids)) != len(ids)
                    or factor not in (0.0, 0.5, 1.0, 1.25)
                ):
                    raise ValueError("Invalid edit")
                idx = torch.tensor(ids, device=w.device)
                before = w.index_select(1, idx).clone()

                def restore(w=w, idx=idx, before=before):
                    w.index_copy_(1, idx, before)
                    if not torch.equal(w.index_select(1, idx), before):
                        raise RuntimeError("Rollback mismatch. Terminate the session.")

                undo.callback(restore)
                w.index_copy_(1, idx, before * factor)
            yield

    def encode(self, texts):
        if not texts or any(not t.strip() or len(t) > 5000 for t in texts):
            raise ValueError("Expected nonempty prompts of at most 5000 characters")
        x = self.tok(texts, padding=True, add_special_tokens=False, return_tensors="pt")
        if x.input_ids.shape[1] > min(1024, self.net.config.max_position_embeddings):
            raise ValueError("Prompt exceeds context budget")
        return x.to(self.device)

    def forward(self, texts, **kw):
        x = self.encode(texts)
        pos = (x.attention_mask.cumsum(-1) - 1).clamp_min(0)
        self.calls += 1
        out = self.net(**x, position_ids=pos, use_cache=False, logits_to_keep=1, **kw)
        return out, x

    def token(self, text):
        ids = self.tok.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Expected a single answer token, got {text!r}")
        return ids[0]

    @torch.no_grad()
    def choose(self, question, options, rng):
        """Constrained decoding. Record the entire ballot, including position bias."""
        keys = list(options)
        rng.shuffle(keys)
        letters = "ABCDEFGH"[: len(keys)]
        menu = "\n".join(f"{a}. {options[k]}" for a, k in zip(letters, keys))
        prompt = question + "\n" + menu + "\nReply with just one capital letter."
        if self.tok.chat_template:
            prompt = self.tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        out, _ = self.forward([prompt])
        logits = out.logits[0, -1, [self.token(a) for a in letters]].float()
        if not torch.isfinite(logits).all():
            raise ArithmeticError("Non-finite choice logits")
        return {
            "choice": keys[logits.argmax().item()],
            "prompt": prompt,
            "probabilities": dict(zip(keys, logits.softmax(0).tolist())),
        }

    @torch.no_grad()
    def score(self, probes):
        results = []
        for start in range(0, len(probes), self.batch):
            part = probes[start : start + self.batch]
            out, _ = self.forward([x[0] for x in part])
            lp = out.logits[:, -1].float().log_softmax(-1)
            if not torch.isfinite(lp).all():
                raise ArithmeticError("Invalid log probabilities")
            for row, (prompt, answer) in zip(lp, part):
                target = self.token(answer)
                best = row.argmax().item()
                results.append(
                    {
                        "prompt": prompt,
                        "answer": answer,
                        "top": self.tok.decode([best]),
                        "correct": best == target,
                        "logp": row[target].item(),
                        "entropy": -(row.exp() * row).sum().item(),
                    }
                )
        return results

    @torch.no_grad()
    def scan(self, texts, count):
        """Measure last-position MLP input activation RMS on discovery prompts."""
        if not 1 <= count <= min(128, self.width // 4):
            raise ValueError("Invalid number of columns")
        activations = {}

        def capture(i):
            def pre(module, args):
                activations[i] = args[0][:, -1].float().square().mean(0).sqrt()

            return pre

        with ExitStack() as stack:
            for i, layer in enumerate(self.layers):
                hook = layer.mlp.down_proj.register_forward_pre_hook(capture(i))
                stack.callback(hook.remove)
            self.forward(texts)
        rows = []
        for i in range(len(self.layers)):
            a = activations[i]
            v, ix = a.topk(count)
            w = self.weight(i).index_select(1, ix).float()
            rows.append(
                {
                    "layer": i,
                    "columns": ix.tolist(),
                    "rms": v.tolist(),
                    "peak": v[0].item(),
                    "mean": a.mean().item(),
                    "weight_norm": w.norm().item(),
                    "energy": (v * w.norm(dim=0)).sum().item(),
                }
            )
        return rows

    def inspect(self, prompt, layer, target):
        """Attention and one Jacobian row of a target logit wrt MLP features."""
        weight = self.weight(layer)
        token = self.token(target)
        seen = []

        def observe(module, args):
            a = args[0].detach().requires_grad_(True)
            seen.append(a)
            return (a,)

        with torch.enable_grad():
            hook = self.layers[layer].mlp.down_proj.register_forward_pre_hook(observe)
            try:
                out, x = self.forward([prompt], output_attentions=True)
                logit = out.logits[0, -1, token]
                (grad,) = torch.autograd.grad(logit, seen[0])
            finally:
                hook.remove()
        g, a = grad[0, -1].float(), seen[0][0, -1].detach().float()
        ix = (g * a).abs().topk(min(12, self.width)).indices
        attn = out.attentions[layer][0, :, -1].detach().float().mean(0)
        return {
            "layer": layer,
            "target": target,
            "logit": logit.item(),
            "shape": list(weight.shape),
            "attention": list(
                zip(
                    self.tok.convert_ids_to_tokens(x.input_ids[0].tolist()),
                    attn.tolist(),
                )
            ),
            "channels": [
                {
                    "column": i,
                    "activation": a[i].item(),
                    "gradient": g[i].item(),
                    "norm": weight[:, i].float().norm().item(),
                    "sample": weight[:8, i].float().tolist(),
                }
                for i in ix.tolist()
            ],
        }

    @torch.no_grad()
    def write(self, question):
        """Optional free text. Never executed or parsed as an action."""
        if self.tok.chat_template:
            question = self.tok.apply_chat_template(
                [{"role": "user", "content": question}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        x = self.encode([question])
        self.calls += 1
        ids = self.net.generate(
            **x,
            max_new_tokens=56,
            do_sample=False,
            pad_token_id=self.tok.pad_token_id,
            use_cache=True,
        )
        return self.tok.decode(
            ids[0, x.input_ids.shape[1] :], skip_special_tokens=True
        ).strip()
