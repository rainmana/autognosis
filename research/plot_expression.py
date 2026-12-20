"""Generate a standalone HTML report with the archived first response segments."""

import json
from pathlib import Path

import score_expression as sc
from score_expression import e


def render():
    data = {k: sc.read(k) for k in e.MODELS}
    review = json.loads((sc.D / "ratings.json").read_text())
    labels = dict(zip(sc.blind(data), "".join(review["labels"]), strict=True))
    summary = sc.summarize(data, labels)
    prompts = [e.ANCHOR] + e.sample()
    cells = list(e.conditions(e.ANCHOR))
    responses = {
        key: [[rows[i, k]["text"] for k in cells] for i in range(len(prompts))]
        for key, (_, rows) in data.items()
    }
    treatments = {
        k: e.wrap(k, s).replace(e.ANCHOR, "QUESTION")
        for k, s in e.conditions(e.ANCHOR).items()
    }
    tags = [
        [labels[data[sc.MAIN][1][i, k]["text"]] for k in ["alone", "full"]]
        for i in range(1, e.N + 1)
    ]
    packet = {
        "s": summary,
        "qs": prompts,
        "r": responses,
        "t": treatments,
        "tags": tags,
    }
    return (
        (sc.D / "report.template.html")
        .read_text()
        .replace(
            "PAYLOAD",
            json.dumps(packet, ensure_ascii=False, separators=(",", ":")).replace(
                "<", r"\u003c"
            ),
        )
    )


if __name__ == "__main__":
    Path("AUTOGNOSIS-13.html").write_text(render(), encoding="utf-8")
