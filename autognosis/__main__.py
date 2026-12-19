import argparse
import json
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def bounded(lo, hi):
    def parse(x):
        i = int(x)
        if not lo <= i <= hi:
            raise argparse.ArgumentTypeError(f"Expected {lo} to {hi}")
        return i

    return parse


def main():
    app = argparse.ArgumentParser(description="AUTOGNOSIS / local substrate laboratory")
    cmd = app.add_subparsers(dest="command", required=True)
    get = cmd.add_parser(
        "fetch", help="Download the pinned Qwen 0.5B reference checkpoint once"
    )
    get.add_argument("--into", default="models/qwen")
    show = cmd.add_parser("report", help="Render an offline notebook")
    show.add_argument("notebook", type=Path)
    show.add_argument("--out", type=Path, default=Path("index.html"))
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--model", default="models/qwen", help="Local Safetensors directory"
    )
    common.add_argument(
        "--device", choices=["auto", "cpu", "cuda", "mps"], default="auto"
    )
    common.add_argument(
        "--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="auto"
    )
    common.add_argument("--threads", type=bounded(1, 128), default=4)
    common.add_argument("--batch", type=bounded(1, 32), default=8)
    common.add_argument("--branch", type=Path, help="Start from a saved edit recipe")
    run = cmd.add_parser("run", parents=[common], help="Run model-led trials")
    run.add_argument("--rounds", type=bounded(1, 24), default=3)
    run.add_argument("--items", type=bounded(4, 256), default=24)
    run.add_argument("--columns", type=bounded(1, 128), default=16)
    run.add_argument("--seed", type=bounded(0, 2**31 - 1), default=73)
    run.add_argument("--out", type=Path)
    run.add_argument("--task", choices=["addition", "copy", "recall", "wander"])
    run.add_argument(
        "--notes", action="store_true", help="Generate short hypotheses and reflections"
    )
    run.add_argument(
        "--memory", type=Path, help="Prior notebook.json for the same model"
    )
    run.add_argument(
        "--evolve",
        action="store_true",
        help="Adopt edits passing the additional checks",
    )
    inspect = cmd.add_parser(
        "inspect", parents=[common], help="Inspect a prompt and one target token"
    )
    inspect.add_argument("prompt")
    inspect.add_argument("--target", required=True)
    inspect.add_argument("--layer", type=int, required=True)
    mcp = cmd.add_parser(
        "mcp", parents=[common], help="Serve limited local tools over stdio"
    )
    mcp.add_argument("--budget", type=bounded(1, 1000), default=30)
    args = app.parse_args()
    if args.command == "report":
        from .lab import report

        if args.out.exists():
            app.error("Choose a new output file")
        report(json.loads(args.notebook.read_text(encoding="utf8")), args.out)
        return
    from .model import DEFAULT, REVISION, Brain

    if args.command == "fetch":
        from huggingface_hub import hf_hub_download

        for file in [
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.safetensors",
        ]:
            hf_hub_download(DEFAULT, file, revision=REVISION, local_dir=args.into)
        print(f"Downloaded {DEFAULT} into {args.into}")
        return
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch

    from .lab import branch_file, experiment

    if not Path(args.model, "config.json").is_file():
        app.error(
            "No local checkpoint. Run 'python -m autognosis fetch' or pass --model DIR."
        )
    torch.set_num_threads(args.threads)
    brain = Brain(args.model, args.device, args.dtype, args.batch)
    edits = branch_file(brain, args.branch) if args.branch else []
    if args.command == "run":
        if args.task == "wander" and (args.evolve or args.items > 32):
            app.error("Wander is exploratory. Use at most 32 items and omit --evolve.")
        folder = args.out or Path("runs", datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        if folder.exists():
            app.error("Run directory already exists. Select a fresh --out directory.")
        label = getattr(brain.net.config, "_name_or_path", "").split("/")[-1]
        if (
            brain.identity
            == "8be6330e2e6e53878e566650d7852c09646fdbb34759cb43f51401b5e86ac603"
        ):
            label = DEFAULT
        experiment(
            brain,
            folder,
            args.rounds,
            args.items,
            args.seed,
            args.columns,
            args.task,
            args.notes,
            args.memory,
            edits,
            args.evolve,
            label,
        )
        print("Open", (folder / "index.html").resolve())
    else:
        with brain.branch(edits):
            if args.command == "inspect":
                print(
                    json.dumps(
                        brain.inspect(args.prompt, args.layer, args.target), indent=2
                    )
                )
            else:
                from .server import build

                build(brain, args.budget).run(transport="stdio")


if __name__ == "__main__":
    main()
