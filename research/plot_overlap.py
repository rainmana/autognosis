"""Write a portable AG-012 Venn diagram to the current directory with no network calls."""

import json
from pathlib import Path

from score_chat import KEYS, LABELS, annotate, summarize
from score_overlap import D

ARCHIVE = "https://github.com/rainmana/autognosis/tree/fc06f52cd2495ab19de46776e3d26565e49c03a9/research/AG-012/"


def render():
    dataset = {"codes": LABELS}
    sensitivity = json.loads((D / "sensitivity.json").read_text())["post_hoc_chat"]
    for key in KEYS:
        dataset[key] = {
            "alt": sensitivity[key],
            "s": summarize(key),
            "r": [
                {k: v for k, v in row.items() if k not in ("raw", "generated", "ids")}
                for row in annotate(key)
            ],
        }
    template = (D / "diagram.template.html").read_text(encoding="utf8")
    payload = json.dumps(dataset, ensure_ascii=False).replace("<", r"\u003c")
    return template.replace("LINK", ARCHIVE).replace("DATAHERE", payload)


if __name__ == "__main__":
    Path("AUTOGNOSIS-12.html").write_text(render(), encoding="utf8")
