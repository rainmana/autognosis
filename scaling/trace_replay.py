"""Local, post-outcome replay. Never use the traces as inputs to the original forecast."""

import argparse, hashlib, json, platform, random
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, timezone
import torch
import torch.nn.functional as F
import transformers
import nnsight
from scale import REVS, TASKS, name, probes
from cpu import load


@contextmanager
def ablate(weight, idx):
    original = weight[:, idx].clone()
    try:
        weight[:, idx] = 0
        yield
    finally:
        weight[:, idx] = original
        if not torch.equal(original, weight[:, idx]):
            raise RuntimeError("Incomplete rollback")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def measure(y, targets):
    p = y.float().log_softmax(-1)
    correct = p.gather(1, targets[:, None]).flatten()
    other = p.scatter(1, targets[:, None], -torch.inf).amax(1)
    return p, correct, correct - other, -(p.exp() * p).sum(1)


def per_item(r, xs):
    return [
        dict(zip(r, [float(v) for v in row])) for row in zip(*[v.tolist() for v in xs])
    ]


def traced(m, x, layer, idx, mode, layers):
    with m.trace(**x, use_cache=False, logits_to_keep=1):
        collected = []
        for i in range(layers):
            if i == layer:
                if mode == "all":
                    m.model.layers[i].mlp.down_proj.input[:, :, idx] = 0.0
                elif mode == "last":
                    m.model.layers[i].mlp.down_proj.input[:, -1, idx] = 0.0
                elif mode == "prefix":
                    m.model.layers[i].mlp.down_proj.input[:, :-1, idx] = 0.0
            collected.append(m.model.layers[i].output[:, -1, :].clone())
        h = torch.stack(collected).save()
        y = m.output.logits[:, -1].clone().save()
    return h, y


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seed = args.seed
    task = TASKS[args.block // 3]
    depth = args.block % 3
    items = probes(task, 40, random.Random(seed + args.block // 3))
    discovery = items[:4]
    test = items[4 + 12 * depth : 16 + 12 * depth]
    net, tok = load("0.5", args.folder)
    layers = len(net.model.layers)
    layer = round((layers - 1) * [0.15, 0.50, 0.85][depth])

    def batch(data):
        x = tok(
            [q for q, _ in data],
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
        )
        x["position_ids"] = (x.attention_mask.cumsum(-1) - 1).clamp_min(0)
        return dict(x)

    def digit(c):
        ids = tok.encode(c, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError("Expected single token")
        return ids[0]

    x = batch(test)
    targets = torch.tensor([digit(c) for q, c in test])
    digits = torch.tensor([digit(str(i)) for i in range(10)])
    pos = torch.tensor([int(c) for q, c in test])
    weight = net.model.layers[layer].mlp.down_proj.weight
    k = round(weight.shape[1] * 0.01)

    def native():
        return net(**x, logits_to_keep=1, use_cache=False).logits[:, -1].clone()

    clean = native()
    torch.testing.assert_close(native(), clean, atol=0, rtol=0)
    m = nnsight.NNsight(net)
    with m.trace(**batch(discovery), use_cache=False, logits_to_keep=1):
        signal = m.model.layers[layer].mlp.down_proj.input[:, -1, :].clone().save()
    ix = signal.float().square().mean(0).sqrt().topk(k).indices
    rand = torch.tensor(
        random.Random(seed * 100 + args.block).sample(
            sorted(set(range(weight.shape[1])) - set(ix.tolist())), k
        )
    )
    base, y0 = traced(m, x, layer, ix, "none", layers)
    torch.testing.assert_close(y0, clean, atol=0, rtol=0)
    p0, l0, b0, e0 = measure(y0, targets)

    # Use a ten-digit readout for a cheap layerwise lens. Full vocabulary for outcome metrics.
    def lens(h):
        z = F.linear(net.model.norm(h), net.lm_head.weight[digits])
        right = pos[None, :, None].expand(layers, -1, -1)
        return z.gather(-1, right).squeeze(-1) - z.scatter(-1, right, -torch.inf).amax(
            -1
        )

    lens0 = lens(base)
    arms = {}
    for arm, idx, mode in [
        ("target", ix, "all"),
        ("random", rand, "all"),
        ("last", ix, "last"),
        ("prefix", ix, "prefix"),
    ]:
        h, y = traced(m, x, layer, idx, mode, layers)
        if not torch.equal(h[:layer], base[:layer]):
            raise ValueError("Unexpected upstream change")
        parity = None
        if mode == "all":
            with ablate(weight, idx):
                direct = native()
            parity = float((direct - y).abs().max())
            torch.testing.assert_close(direct, y, atol=1e-5, rtol=1e-5)
        p, l, b, e = measure(y, targets)
        kl = (p0.exp() * (p0 - p)).sum(-1)
        drift = (h - base).norm(dim=-1) / base.norm(dim=-1).clamp_min(1e-12)
        cosine = F.cosine_similarity(base.double(), h.double(), dim=-1)
        margin = lens(h) - lens0
        arms[arm] = dict(
            max_logit_error_vs_weight_edit=parity,
            mean_logp_change=float((l - l0).mean()),
            hits=int((y.argmax(-1) == targets).sum()),
            mean_kl=float(kl.mean()),
            items=per_item(
                [
                    "logp_change",
                    "margin_change",
                    "entropy_change",
                    "kl_clean_to_edit",
                    "correct",
                ],
                [l - l0, b - b0, e - e0, kl, y.argmax(-1) == targets],
            ),
            layers=[
                dict(
                    layer=i,
                    mean_relative_l2=float(drift[i].mean()),
                    mean_cosine=float(cosine[i].mean()),
                    mean_digit_margin_change=float(margin[i].mean()),
                )
                for i in range(layers)
            ],
        )
    torch.testing.assert_close(native(), clean, atol=0, rtol=0)
    root = Path(__file__).resolve().parent
    return dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        checkpoint=name("0.5"),
        expected_revision=REVS["0.5"],
        deterministic=torch.are_deterministic_algorithms_enabled(),
        source="local folder" if args.folder else "pinned Hub revision",
        local_hashes={
            p.name: sha(p)
            for p in sorted(Path(args.folder).iterdir())
            if p.suffix in (".json", ".safetensors")
        }
        if args.folder
        else {},
        versions=dict(
            python=platform.python_version(),
            torch=torch.__version__,
            transformers=transformers.__version__,
            nnsight=nnsight.__version__,
        ),
        device="cpu",
        dtype="float32",
        threads=torch.get_num_threads(),
        attention="eager",
        seed=seed,
        block=args.block,
        task=task,
        layer=layer,
        code={n: sha(root / n) for n in ["scale.py", "cpu.py", "trace_replay.py"]},
        selected=ix.tolist(),
        control=rand.tolist(),
        discovery=discovery,
        evaluation=test,
        baseline=per_item(
            ["logp", "margin", "entropy", "correct"],
            [l0, b0, e0, y0.argmax(-1) == targets],
        ),
        baseline_hits=int((y0.argmax(-1) == targets).sum()),
        clean_exact=True,
        replay_exact=True,
        arms=arms,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--folder", help="Local snapshot of the pinned Qwen2.5-0.5B-Instruct weights"
    )
    ap.add_argument("--block", type=int, choices=range(9), default=1)
    ap.add_argument("--seed", type=int, default=73)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("Use a new output path")
    result = run(args)
    payload = json.dumps(result, allow_nan=False, indent=2)
    with args.out.open("x") as f:
        print(payload, file=f)
    for arm, v in result["arms"].items():
        print(
            arm, v["mean_logp_change"], v["hits"], v["max_logit_error_vs_weight_edit"]
        )
