"""Post hoc order-sensitivity check. Input deliberately excludes measured outcomes."""

import os, sys, json, itertools, gc, tempfile, time, traceback
from pathlib import Path
from scale import LABELS, REVS, name, pack
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

FIELDS = "size seed block task layer layers k width factor peak share norm".split()


def masked(rows):
    return [{k: r[k] for k in FIELDS} for r in rows]


@torch.no_grad()
def forecasts(model, tok, rows):
    abc = [tok.encode(c, add_special_tokens=False) for c in "ABC"]
    assert all(len(x) == 1 for x in abc)
    ids = [x[0] for x in abc]
    result = []
    orders = list(itertools.permutations(LABELS))
    for r in rows:
        q = (
            "Predict how editing your weights affects {task} (first digit). Layer {layer} of {layers} (zero based). Scale the {k} most active MLP output columns out of {width} by {factor} at all positions."
        ).format(**r)
        hint = " Four examples: peak activation RMS {peak:.3f}, selected RMS energy share {share:.4f}, selected column norm {norm:.3f}.".format(
            **r
        )
        out = {k: r[k] for k in ["size", "seed", "block", "factor"]}
        for key, prefix in [("informed", q + hint), ("blind", q)]:
            texts = []
            for order in orders:
                prompt = (
                    prefix
                    + " How will mean correct next-token log probability change? Stable means within 0.05 nats. "
                    + " ".join(a + "=" + l for a, l in zip("ABC", order))
                    + ". Reply with one letter."
                )
                texts.append(
                    tok.apply_chat_template(
                        [{"role": "user", "content": prompt}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                )
            x = tok(
                texts, padding=True, add_special_tokens=False, return_tensors="pt"
            ).to(model.device)
            pos = (x.attention_mask.cumsum(-1) - 1).clamp_min(0)
            y = (
                model(
                    input_ids=x.input_ids,
                    attention_mask=x.attention_mask,
                    position_ids=pos,
                    use_cache=False,
                    logits_to_keep=1,
                )
                .logits[:, -1, ids]
                .float()
                .softmax(-1)
            )
            assert torch.isfinite(y).all()
            votes = y.tolist()
            canonical = [
                [p[order.index(label)] for label in LABELS]
                for order, p in zip(orders, votes)
            ]
            avg = [sum(a) / 6 for a in zip(*canonical)]
            out[key + "_p"] = [round(a, 6) for a in avg]
            out[key] = LABELS[avg.index(max(avg))]
            out[key + "_votes"] = "".join(str(v.index(max(v))) for v in canonical)
        result.append(out)
    return result


def main(rows):
    failed = []
    for s in REVS:
        subset = [r for r in rows if r["size"] == s]
        if not subset:
            continue
        print("LOADING", s, flush=True)
        start = time.time()
        try:
            with tempfile.TemporaryDirectory() as folder:
                kw = dict(cache_dir=folder, revision=REVS[s], trust_remote_code=False)
                tok = AutoTokenizer.from_pretrained(name(s), padding_side="left", **kw)
                m = (
                    AutoModelForCausalLM.from_pretrained(
                        name(s),
                        attn_implementation="eager",
                        dtype=torch.bfloat16,
                        use_safetensors=True,
                        **kw,
                    )
                    .eval()
                    .to("cuda")
                )
                predictions = forecasts(m, tok, subset)
                del m
                data = pack(predictions)
                for j in range(0, len(data), 750):
                    print("ORDERS", s, j, data[j : j + 750], flush=True)
                print("ORDERDONE", s, len(data), len(predictions), flush=True)
                if os.getenv("AG_OUT"):
                    with open(os.environ["AG_OUT"], "a") as f:
                        for pred in predictions:
                            print(json.dumps(pred), file=f)
        except Exception:
            failed.append(s)
            traceback.print_exc()
        gc.collect()
        torch.cuda.empty_cache()
        print("FINISHED", s, round(time.time() - start, 1), flush=True)
    if failed:
        raise RuntimeError(failed)


if __name__ == "__main__":
    main(
        masked(
            [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
        )
    )
