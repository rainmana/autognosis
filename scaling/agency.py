"""Re-run the original five autonomous rounds on each pinned checkpoint."""

import gc
import json
from pathlib import Path
import sys
import tempfile
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scale import REVS, name, pack
from autognosis.model import Brain
from autognosis.lab import experiment
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch


def run(size, folder):
    kwargs = dict(revision=REVS[size], cache_dir=folder, trust_remote_code=False)
    brain = Brain.__new__(Brain)
    brain.identity = REVS[size]
    brain.device = "cuda"
    brain.dtype = "bfloat16"
    brain.batch = 8
    brain.calls = 0
    brain.tok = AutoTokenizer.from_pretrained(name(size), padding_side="left", **kwargs)
    brain.net = (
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
    brain.net.requires_grad_(False)
    brain.layers = brain.net.model.layers
    brain.width = brain.weight(0).shape[1]
    print("LOADED", size, type(brain.net).__name__, len(brain.layers), flush=True)
    run = experiment(
        brain,
        Path(folder) / "measurements",
        5,
        24,
        73,
        16,
        notes=True,
        label=name(size),
    )
    rows = []
    for i, r in enumerate(run["rounds"]):
        p = r["plan"]
        rows.append(
            dict(
                size=size,
                round=i + 1,
                task=p["task"],
                edit=p["edit"],
                prediction=p["prediction"],
                hypothesis=p["hypothesis"],
                reflection=r["reflection"],
                baseline=r["baseline"],
                result=r["result"],
                control=r["control"],
                hit=r["hit"],
                replay=r["replay"],
            )
        )
    data = pack(rows)
    for j in range(0, len(data), 750):
        print("SELF", size, j, data[j : j + 750], flush=True)
    print(
        "CHECKED",
        size,
        len(data),
        sum(r["hit"] for r in rows),
        sum(r["result"]["observed"] == "stable" for r in rows),
        flush=True,
    )


if __name__ == "__main__":
    failed = []
    for s in sys.argv[1:] or REVS:
        start = time.time()
        print("LOADING", s, flush=True)
        try:
            with tempfile.TemporaryDirectory() as folder:
                run(s, folder)
        except Exception:
            traceback.print_exc()
            failed.append(s)
        gc.collect()
        torch.cuda.empty_cache()
        print("FINISHED", s, round(time.time() - start, 1), flush=True)
    if failed:
        raise RuntimeError(failed)
