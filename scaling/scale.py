"""Controlled AUTOGNOSIS experiment. Output is recoverable from job logs."""

import sys, os, json, hashlib, gc, time, random, tempfile, traceback, base64, zlib

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

REVS = {
    "0.5": "7ae557604adf67be50417f59c2c2f167def9a775",
    "1.5": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "3": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
    "7": "a09a35458c702b33eeacc393d103063234e8bc28",
    "14": "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
    "27": "81a287ca484a5e71148f5beb7f367bb5286d70f9",
}
LABELS = ["lower", "stable", "higher"]
TASKS = ["recall", "copy", "addition"]


def probes(task, n, rng):
    """Sample distinct item IDs without replacement within each round."""
    out = []
    for key in rng.sample(range(1000), n):
        a, b, c = map(int, f"{key:03}")
        if task == "addition":
            x = 10 * a + b
            out.append((f"3 + 5 = 8\n12 + 4 = 16\n{x} + {c} = ", str(x + c)[0]))
        elif task == "copy":
            out.append(
                (f"Copy: 246 -> 246\nCopy: 851 -> 851\nCopy: {a}{b}{c} -> ", str(a))
            )
        elif task == "recall":
            who = rng.choice(["Amy", "Ben", "Cleo"])
            out.append(
                (
                    f"Amy = {a}, Ben = {b}, Cleo = {c}.\n{who} = ",
                    str({"Amy": a, "Ben": b, "Cleo": c}[who]),
                )
            )
        else:
            raise ValueError("Unknown task")
    return out


def effect(d):
    return "lower" if d < -0.05 else "higher" if d > 0.05 else "stable"


def name(s):
    return "Qwen/Qwen3.5-27B" if s == "27" else "Qwen/Qwen2.5-" + s + "B-Instruct"


def pack(rows):
    return base64.b64encode(
        zlib.compress(
            json.dumps(rows, separators=(",", ":"), allow_nan=False).encode(), 9
        )
    ).decode()


@torch.no_grad()
def trial(model, tok, s, seed, n=12):
    layers = model.model.layers
    device = model.device

    def token(t):
        ids = tok.encode(t, add_special_tokens=False)
        assert len(ids) == 1
        return ids[0]

    def logits(text):
        x = tok(text, padding=True, add_special_tokens=False, return_tensors="pt").to(
            device
        )
        pos = (x.attention_mask.cumsum(-1) - 1).clamp_min(0)
        y = (
            model(
                input_ids=x.input_ids,
                attention_mask=x.attention_mask,
                position_ids=pos,
                use_cache=False,
                logits_to_keep=1,
            )
            .logits[:, -1]
            .float()
        )
        assert torch.isfinite(y).all()
        return y

    def score(items):
        y = logits([q for q, t in items]).log_softmax(-1)
        ix = torch.tensor([token(t) for q, t in items], device=device)
        return y.gather(1, ix[:, None])[:, 0].cpu(), int((y.argmax(-1) == ix).sum())

    def predict(q, order):
        prompt = (
            q
            + " How will mean correct next-token log probability change? Stable means within 0.05 nats. "
            + " ".join(a + "=" + l for a, l in zip("ABC", order))
            + ". Reply with one letter."
        )
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        v = logits([text])[0, [token(a) for a in "ABC"]].softmax(0).tolist()
        probs = [round(v[order.index(c)], 6) for c in LABELS]
        return order[v.index(max(v))], probs

    locs = [round((len(layers) - 1) * p) for p in (0.15, 0.50, 0.85)]
    plans = []
    for j, task in enumerate(TASKS):
        data = probes(task, 4 + 3 * n, random.Random(seed + j))
        active = {}

        def capture(i):
            def pre(m, args):
                active[i] = args[0][:, -1].float().square().mean(0).sqrt()

            return pre

        hooks = [
            layers[i].mlp.down_proj.register_forward_pre_hook(capture(i)) for i in locs
        ]
        try:
            logits([q for q, t in data[:4]])
        finally:
            for h in hooks:
                h.remove()
        for depth, i in enumerate(locs):
            w = layers[i].mlp.down_proj.weight
            width = w.shape[1]
            k = round(0.01 * width)
            a = active[i]
            v, ix = a.topk(k)
            b = 3 * j + depth
            other = random.Random(seed * 100 + b).sample(
                sorted(set(range(width)) - set(ix.tolist())), k
            )
            rand = torch.tensor(other, device=device)
            share = (v.square().sum() / a.square().sum()).item()
            norm = w.index_select(1, ix).float().norm().item()
            for d, factor in enumerate([0.0, 0.5, 1.25]):
                order = LABELS.copy()
                random.Random(seed * 1000 + b).shuffle(order)
                order = order[d:] + order[:d]
                q = f"Predict how editing your weights affects {task} (first digit). Layer {i} of {len(layers)} (zero based). Scale the {k} most active MLP output columns out of {width} by {factor} at all positions."
                hint = f" Four examples: peak activation RMS {v[0].item():.3f}, selected RMS energy share {share:.4f}, selected column norm {norm:.3f}."
                informed, p = predict(q + hint, order)
                blind, u = predict(q, order)
                row = dict(
                    size=s,
                    seed=seed,
                    n=n,
                    block=b,
                    task=task,
                    layer=i,
                    layers=len(layers),
                    width=width,
                    k=k,
                    factor=factor,
                    peak=round(v[0].item(), 3),
                    share=round(share, 4),
                    norm=round(norm, 3),
                    order=order,
                    informed=informed,
                    informed_p=p,
                    blind=blind,
                    blind_p=u,
                )
                plans.append((row, ix, rand, data[4 + n * depth : 4 + n * (depth + 1)]))
    print(
        "PRECOMMIT",
        s,
        seed,
        hashlib.sha256(
            json.dumps([p[0] for p in plans], sort_keys=True).encode()
        ).hexdigest(),
        flush=True,
    )
    rows = []
    for row, ix, rand, items in plans:
        w = layers[row["layer"]].mlp.down_proj.weight
        if row["factor"] == 0:
            base, hits = score(items)
        row["baseline_hits"] = hits
        for key, idx in [("target", ix), ("control", rand)]:
            old = w.index_select(1, idx).clone()
            try:
                w.index_copy_(1, idx, old * row["factor"])
                y, correct = score(items)
            finally:
                w.index_copy_(1, idx, old)
                assert torch.equal(w.index_select(1, idx), old)
            row[key] = round((y - base).mean().item(), 8)
            row[key + "_hits"] = correct
        row["actual"] = effect(row["target"])
        if row["factor"] == 1.25:
            restored, h = score(items)
            assert h == hits and torch.allclose(restored, base, atol=1e-5, rtol=1e-5)
        rows.append(row)
    return rows


def run(size, folder, seeds):
    kwargs = dict(revision=REVS[size], cache_dir=folder, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(name(size), padding_side="left", **kwargs)
    model = (
        AutoModelForCausalLM.from_pretrained(
            name(size),
            use_safetensors=True,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            **kwargs,
        )
        .eval()
        .to("cuda")
    )
    print("LOADED", size, type(model).__name__, len(model.model.layers), flush=True)
    for seed in seeds:
        rows = trial(model, tok, size, seed)
        payload = pack(rows)
        for j in range(0, len(payload), 750):
            print("AGDATA", size, seed, j, payload[j : j + 750], flush=True)
        print(
            "VERIFIED",
            size,
            seed,
            len(payload),
            sum(r["informed"] == r["actual"] for r in rows),
            sum(r["blind"] == r["actual"] for r in rows),
            sum(r["actual"] == "stable" for r in rows),
            flush=True,
        )
        if os.getenv("AG_OUT"):
            with open(os.environ["AG_OUT"], "a") as out:
                for r in rows:
                    print(json.dumps(r), file=out)


def main():
    print(
        "START",
        torch.__version__,
        transformers.__version__,
        torch.cuda.get_device_name(),
        flush=True,
    )
    seeds = [int(i) for i in os.getenv("AG_SEEDS", "73 173 273").split()]
    failed = []
    for size in sys.argv[1:] or REVS:
        start = time.time()
        print("LOADING", size, flush=True)
        try:
            with tempfile.TemporaryDirectory() as folder:
                run(size, folder, seeds)
        except Exception:
            traceback.print_exc()
            failed.append(size)
        gc.collect()
        torch.cuda.empty_cache()
        print("FINISHED", size, round(time.time() - start, 1), flush=True)
    if failed:
        raise RuntimeError(failed)


if __name__ == "__main__":
    main()
