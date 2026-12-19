"""Independent paired evaluator, precommit log, and constrained investigator."""

import json
import os
import random
import statistics
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

TASKS = {
    "addition": "Calculate small sums, predicting the first digit.",
    "copy": "Copy a string of digits, starting with the first one.",
    "recall": "Retrieve a digit assigned to a name among distractors.",
}
EFFECTS = {
    "lower": "Lower by more than 0.05 nats",
    "stable": "Within 0.05 nats of baseline",
    "higher": "Higher by more than 0.05 nats",
}
FACTORS = {"ablate": 0.0, "attenuate": 0.5, "amplify": 1.25}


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


def compare(base, trial, seed):
    if not base or len(base) != len(trial):
        raise ValueError("Unpaired scores")
    if any(
        (a["prompt"], a["answer"]) != (b["prompt"], b["answer"])
        for a, b in zip(base, trial)
    ):
        raise ValueError("Item mismatch")
    diff = np.array([b["logp"] - a["logp"] for a, b in zip(base, trial)])
    ci = np.quantile(
        np.random.default_rng(seed).choice(diff, (2000, len(diff))).mean(1),
        [0.025, 0.975],
    )
    return {
        "delta": float(diff.mean()),
        "ci": ci.tolist(),
        "observed": effect(diff.mean()),
        "accuracy": statistics.mean(int(x["correct"]) for x in trial),
        "logp": statistics.mean(x["logp"] for x in trial),
        "entropy": statistics.mean(x["entropy"] for x in trial),
    }


def save(path, obj):
    tmp = path.with_suffix(".partial")
    with tmp.open("w", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def date():
    return datetime.now(UTC).isoformat()


def lesson(row):
    p, r = row["plan"], row["result"]
    return (
        f"{p['task']} layer {p['edit']['layer']} x{p['edit']['factor']}: "
        f"predicted {p['prediction']}, measured {r['observed']} "
        f"({r['delta']:+.3f} nats vs random {row['control']['delta']:+.3f})."
    )


def wander(brain, history, n, rng):
    """The model supplies the content. Measure consistency with its own prose."""
    topic = brain.write(
        "Choose a phenomenon about language or your own computations "
        "that you want to explore. Ask one short question. " + history
    )
    candidates = {}
    for request in [
        "Give a concrete example in a paragraph.",
        "Illustrate with a different original example.",
        "Describe an exception and explain why.",
    ]:
        text = brain.write(topic + " " + request)
        ids = brain.tok.encode(text, add_special_tokens=False)
        for pos in range(4, len(ids)):
            prefix = brain.tok.decode(ids[:pos], clean_up_tokenization_spaces=False)
            token = brain.tok.decode([ids[pos]], clean_up_tokenization_spaces=False)
            if (
                prefix.strip()
                and token.strip()
                and brain.tok.encode(prefix, add_special_tokens=False) == ids[:pos]
                and brain.tok.encode(token, add_special_tokens=False) == [ids[pos]]
            ):
                candidates[prefix] = token
        if len(candidates) >= n + 4:
            break
    if len(candidates) < n + 4:
        raise ValueError(
            "Too little generated text. Reduce --items or try a larger model."
        )
    return topic, rng.sample(list(candidates.items()), n + 4)


def make_plan(brain, rng, memory, k, forced=None, notes=False, size=24):
    history = "\n".join(memory[-4:]) or "No previous observations."
    ballots = {}

    def decide(name, prompt, options):
        ballots[name] = brain.choose(prompt, options, rng)
        return ballots[name]["choice"]

    task = forced or decide(
        "task",
        f"Study your own neural network. Pick a behavior to "
        f"investigate next. Previous results:\n{history}",
        TASKS,
    )
    topic, extras = None, []
    if task == "wander":
        topic, examples = wander(brain, history, size, rng)
        discovery, extras = examples[:4], examples[4:]
    else:
        discovery = probes(task, 4, rng)
    scan = brain.scan([p[0] for p in discovery], k)
    # One candidate per depth band. The menu and all ranking heuristics are public.
    groups = np.array_split(np.arange(len(scan)), min(4, len(scan)))
    menu = {}
    for group in groups:
        x = max((scan[i] for i in group), key=lambda s: s["energy"])
        menu[str(x["layer"])] = (
            f"Layer {x['layer']}: peak activation RMS {x['peak']:.3f}, "
            f"weight norm {x['weight_norm']:.2f}, weighted activity {x['energy']:.2f}"
        )
    context = (
        f"You are studying your own {task} predictions. Example: {discovery[0]!r}. "
        f"Last results:\n{history}\n"
    )
    if topic:
        context += "Your question: " + topic + " Predict words in your own prose. "
    layer = int(
        decide(
            "layer",
            context + f"Pick a layer to modify its {k} most active MLP channels.",
            menu,
        )
    )
    action = decide(
        "edit",
        context + f"Layer {layer} selected. Choose one weight experiment.",
        {
            "ablate": "Zero the selected columns",
            "attenuate": "Halve their strength",
            "amplify": "Increase their strength by 25 percent",
        },
    )
    x = scan[layer]
    edit = {"layer": layer, "columns": x["columns"], "factor": FACTORS[action]}
    summary = f"{menu[str(layer)]}. Scale its {k} most active MLP columns by {edit['factor']}."
    note = (
        brain.write(context + summary + " Give a one-sentence testable hypothesis.")
        if notes
        else ""
    )
    prediction = decide(
        "prediction",
        context
        + summary
        + " "
        + note
        + "\nPredict the change in mean log probability of the correct next token on new items.",
        EFFECTS,
    )
    control = dict(
        edit,
        columns=rng.sample(sorted(set(range(brain.width)) - set(edit["columns"])), k),
    )
    return {
        "time": date(),
        "task": task,
        "topic": topic,
        "discovery": discovery,
        "scan": scan,
        "edit": edit,
        "random_edit": control,
        "prediction": prediction,
        "ballots": ballots,
        "hypothesis": note,
    }, extras


def evaluate(brain, plan, items, seed):
    base = brain.score(items)
    with brain.branch([plan["edit"]]):
        trial = brain.score(items)
    with brain.branch([plan["random_edit"]]):
        random_scores = brain.score(items)
    check = brain.score(items[: brain.batch])
    if any(
        abs(a["logp"] - b["logp"]) > 1e-5 or a["top"] != b["top"]
        for a, b in zip(base, check)
    ):
        raise RuntimeError("Baseline replay drifted after rollback")
    result = compare(base, trial, seed)
    return {
        "plan": plan,
        "baseline": compare(base, base, seed),
        "result": result,
        "control": compare(base, random_scores, seed),
        "replay": len(check),
        "hit": plan["prediction"] == result["observed"],
        "pairs": [
            {"base": a, "trial": b, "random": c}
            for a, b, c in zip(base, trial, random_scores)
        ],
    }


def branch_file(brain, path):
    obj = json.loads(Path(path).read_text(encoding="utf8"))
    if obj["checkpoint"] != brain.identity:
        raise ValueError("Branch and checkpoint differ")
    return obj["edits"]


def experiment(
    brain,
    folder,
    rounds,
    size,
    seed,
    k,
    forced=None,
    notes=False,
    prior=None,
    edits=None,
    evolve=False,
    label="local",
):
    if forced == "wander" and evolve:
        raise ValueError("Cannot adopt edits on self-authored probes")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    memory = []
    if prior:
        prev = json.loads(Path(prior).read_text(encoding="utf8"))
        if prev["checkpoint"] != brain.identity:
            raise ValueError("Notebook is for a different model")
        memory = [lesson(row) for row in prev["rounds"]]
    edits = list(edits or [])
    if len(edits) + (rounds if evolve else 1) > 24:
        raise ValueError("Use fewer rounds for this branch")
    run = {
        "started": date(),
        "model": label,
        "checkpoint": brain.identity,
        "device": brain.device,
        "dtype": brain.dtype,
        "seed": seed,
        "n": size,
        "k": k,
        "batch": brain.batch,
        "evolve": evolve,
        "layers": len(brain.layers),
        "width": brain.width,
        "prior": memory.copy(),
        "original_branch": edits.copy(),
        "rounds": [],
    }
    save(folder / "notebook.json", run)
    for i in range(rounds):
        s = seed + i * 10007
        prefix = folder / f"round-{i + 1:02}"
        with brain.branch(edits):
            rng = random.Random(s)
            plan, items = make_plan(
                brain, rng, memory, k, forced, notes=notes, size=size
            )
            plan["parent"] = edits.copy()
            save(prefix.with_suffix(".plan.json"), plan)
            print(
                f"[{i + 1}/{rounds}] {plan['task']} | L{plan['edit']['layer']} "
                f"×{plan['edit']['factor']} | forecast {plan['prediction']}",
                flush=True,
            )
            if not items:
                pool = probes(plan["task"], size + 4, random.Random(s + 8191))
                seen = {p[0] for p in plan["discovery"]}
                items = [p for p in pool if p[0] not in seen][:size]
            row = evaluate(brain, plan, items, s)
            row["adopted"] = False
            # Opt-in. Fresh paired check and a separate collateral task, never used
            # to choose a proposal. Neither outcome constitutes a final test set.
            if (
                evolve
                and row["result"]["ci"][0] > 0
                and row["result"]["delta"] > row["control"]["delta"]
            ):
                used = seen | {x[0] for x in items}
                pool = probes(plan["task"], size * 2 + 4, random.Random(s + 9179))
                new = [p for p in pool if p[0] not in used][:size]
                other = next(t for t in TASKS if t != plan["task"])
                collateral = probes(other, size, random.Random(s + 9239))
                before = brain.score(new + collateral)
                with brain.branch([plan["edit"]]):
                    after = brain.score(new + collateral)
                a = compare(before[:size], after[:size], s + 1)
                b = compare(before[size:], after[size:], s + 2)
                row["gate"] = {
                    "confirm": a,
                    "collateral": b,
                    "other": other,
                    "before": before,
                    "after": after,
                }
                row["adopted"] = (
                    a["ci"][0] > 0
                    and b["delta"] >= -0.05
                    and all(
                        sum(x["correct"] for x in z) >= sum(x["correct"] for x in y)
                        for y, z in [
                            (before[:size], after[:size]),
                            (before[size:], after[size:]),
                        ]
                    )
                )
            if notes:
                row["reflection"] = brain.write(
                    lesson(row) + " State one limitation and a follow-up test."
                )
        if row["adopted"]:
            edits.append(plan["edit"])
        save(
            prefix.with_suffix(".branch.json"),
            {"checkpoint": brain.identity, "edits": plan["parent"] + [plan["edit"]]},
        )
        save(
            folder / "active.branch.json",
            {"checkpoint": brain.identity, "edits": edits},
        )
        memory.append(lesson(row))
        print(
            "  " + memory[-1] + (" Adopted." if row["adopted"] else " Restored."),
            flush=True,
        )
        run["rounds"].append(row)
        run["finished_round_at"] = date()
        run["calls"] = brain.calls
        save(folder / "notebook.json", run)
        report(run, folder / "index.html")
    return run


def report(run, path):
    template = Path(__file__).with_name("report.html").read_text(encoding="utf8")
    data = json.dumps(run, allow_nan=False).replace("<", r"\u003c")
    Path(path).write_text(template.replace("/*DATA*/", data), encoding="utf8")
