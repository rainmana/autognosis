"""Draw the AG-003 paired outcome chart using only the scored record."""

import json
import math
from pathlib import Path


def draw(rows):
    colors = {"lower": "#b63528", "stable": "#425784", "higher": "#007457"}
    limit = max(
        0.1,
        math.ceil(
            10 * max(abs(r[a]["delta"]) for r in rows for a in ["selected", "control"])
        )
        / 10,
    )

    def x(v):
        return 386 + v * 250 / limit

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 660" role="img" aria-labelledby="title desc">',
        '<title id="title">Change in correct-digit log probability by measurement pair</title>',
        '<desc id="desc">Each pair exchanges measurements for forecasting. The shaded interval marks stable outcomes. Solid dots show selected columns. Hollow dots show random controls.</desc>',
        '<rect width="940" height="660" fill="#ffffff"/>',
        '<g font-family="system-ui, sans-serif" fill="#16273d" font-size="15">',
    ]

    def label(x, y, t, style=""):
        svg.append(f'<text x="{x}" y="{y}" {style}>{t}</text>')

    label(25, 36, "What happened after each edit?", 'font-size="24" font-weight="700"')
    label(25, 66, "Mean change in log probability (nats) on 12 fresh prompts per edit")
    label(25, 96, "Pair / ID")
    label(667, 96, "Selected")
    label(784, 96, "Class")
    for i in range(6):
        y = 110 + i * 80
        svg.append(
            f'<rect x="16" y="{y}" width="908" height="76" rx="6" fill="#f4f7fa"/>'
        )
        label(28, y + 43, str(i + 1), 'font-weight="700"')
    svg.append(
        f'<rect x="{x(-0.05)}" y="110" width="{x(0.05) - x(-0.05)}" height="476" fill="#dae4f5"/>'
    )
    for v in [-limit, -0.05, 0, 0.05, limit]:
        svg.append(
            f'<path d="M{x(v)} 110v476" stroke="#91a1b8" stroke-dasharray="3 3"/>'
        )
        label(
            x(v), 97, f"{v:+.2f}" if v else "0", 'text-anchor="middle" font-size="12"'
        )
    for r in rows:
        i = r["id"]
        y = 131 + (i // 2) * 80 + (i % 2) * 34
        label(67, y + 5, f"{i:02d}")
        d = r["selected"]["delta"]
        color = colors[r["actual"]]
        svg.append(f'<path d="M386 {y} H{x(d)}" stroke="{color}" stroke-width="3"/>')
        svg.append(f'<circle cx="{x(d)}" cy="{y}" r="6" fill="{color}"/>')
        svg.append(
            f'<circle cx="{x(r["control"]["delta"])}" cy="{y + 8}" r="4" fill="white" stroke="#555f6f" stroke-width="1.6"/>'
        )
        label(669, y + 5, f"{d:+.4f}")
        label(784, y + 5, r["actual"], f'fill="{color}" font-weight="700"')
    label(
        25,
        620,
        "●  Selected columns      ○  Random columns      Shaded band = stable (±0.05 nats)",
    )
    label(
        25,
        646,
        "AUTOGNOSIS   /   AG-003      Qwen2.5-0.5B-Instruct    ·    layer 12    ·    49 columns per edit",
        'font-size="13"',
    )
    return "\n".join(svg + ["</g></svg>"])


if __name__ == "__main__":
    print(
        draw(
            json.loads((Path(__file__).parent / "AG-003/scores.json").read_text())[
                "blocks"
            ]
        )
    )
