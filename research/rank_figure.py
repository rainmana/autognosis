"""Observed hit rates with exact intervals and power under the locked design."""

import json
from pathlib import Path


def text(x, y, s, size=16, style=""):
    print(f'<text x="{x}" y="{y}" font-size="{size}" {style}>{s}</text>')


def line(x, y, x1, y1, color="#bbc9ce", width=1):
    print(f'<path d="M{x} {y} L{x1} {y1}" stroke="{color}" stroke-width="{width}"/>')


def render(data):
    bold = 'font-weight="bold"'
    center = 'text-anchor="middle"'
    print("""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 574" role="img" aria-labelledby="title desc">
<title id="title">AG-008. Ranking two edits with a three-variable linear predictor</title>
<desc id="desc">Two independent samples of 320 pairs. Bars show two-sided exact 95 percent intervals. The lower section shows the probability of both runs meeting the threshold at assumed success rates.</desc>
<rect width="1080" height="574" fill="#f8f8f4"/><g fill="#152f3a" font-family="DejaVu Sans,sans-serif">""")
    text(34, 48, "Can three measurements tell us which edit will do better?", 26, bold)
    text(
        34,
        80,
        "One prediction per pair. Both samples need at least 176 correct orderings out of 320.",
        17,
    )

    def x(p):
        return 216 + (p - 0.30) * 1240

    for tick in range(30, 81, 10):
        pos = x(tick / 100)
        line(
            pos,
            134,
            pos,
            290,
            "#8fa5ad" if tick == 50 else "#d7dfe1",
            2 if tick == 50 else 1,
        )
        text(pos, 316, f"{tick}%", 15, center)
    for p, caption in [(0.5, "Chance"), (0.60, "Design target")]:
        text(x(p), 122, caption, 15, center)
    for i, row in enumerate(data["samples"]):
        y = 175 + i * 82
        a, b = row["CI95"]
        text(34, y - 3, ["First sample", "Replication"][i], 18, bold)
        text(34, y + 20, str(row["wins"]) + " / 320", 16)
        line(x(a), y, x(b), y, "#09675e", 5)
        for xx in [x(a), x(b)]:
            line(xx, y - 10, xx, y + 10, "#09675e", 3)
        print(
            f'<circle cx="{x(row["rate"])}" cy="{y}" r="10" fill="#09675e" stroke="white" stroke-width="2"/>'
        )
        text(885, y - 2, f"{row['rate']:.1%}", 22, bold)
        text(885, y + 20, f"{a:.1%} – {b:.1%}", 15)
    text(
        34,
        355,
        "Points show observed accuracy. Lines show exact two-sided 95% confidence intervals.",
        16,
    )
    line(34, 382, 1046, 382)
    text(34, 418, "How often would both samples pass?", 20, bold)
    text(34, 448, "Assumed accuracy", 16)
    text(34, 480, "Chance both pass", 16)
    for j, (p, (_, prob)) in enumerate(data["design"].items()):
        pos = 378 + j * 177
        text(pos, 448, f"{float(p):.0%}", 16, center)
        text(pos, 480, f"{prob:.2%}", 19, center + " " + bold)
    line(34, 510, 1046, 510)
    text(
        34,
        548,
        "AG-008   /   Qwen2.5-7B-Instruct   /   Name-to-digit recall   /   The predictor is external to the model.",
        16,
    )
    print("</g></svg>")


if __name__ == "__main__":
    render(json.loads((Path(__file__).parent / "AG-008/scores.json").read_text()))
