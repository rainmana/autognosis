"""Known-answer response grid. Regenerate with Python 3.12, no extra dependencies."""

import json
from pathlib import Path

data = json.loads((Path(__file__).parent / "AG-006/scores.json").read_text())
print("""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 758" role="img" aria-labelledby="head desc">
<title id="head">How the two models classified known changes</title>
<desc id="desc">Input changes increase from left to right. Correct choices are teal, errors orange. A minus means lower, an equals sign stable and a plus higher. The 0.5B model misses every stable case. Two 7B formats get all the numerical cases right.</desc>
<rect width="1120" height="758" fill="#f8f8f4"/>
<g font-family="DejaVu Sans,sans-serif" fill="#122d3a">
<text x="33" y="46" font-weight="bold" font-size="26">The six numbers in the middle</text>
<text x="33" y="78" font-size="17">Each symbol shows the model’s choice after averaging all six answer orders.</text>""")


def text(x, y, s, style=""):
    print(f'<text x="{x}" y="{y}" {style}>{s}</text>')


def x(i):
    return 208 + 43 * i + (i // 6) * 16


for g, name in enumerate(["LOWER", "STABLE", "HIGHER"]):
    center = x(g * 6) + 107.5
    text(center, 119, name, 'font-size="15" text-anchor="middle" font-weight="bold"')
    print(f'<path d="M{center - 126} 130h252" stroke="#9daeb3" stroke-width="2"/>')
text(33, 155, "Change × 100", 'font-size="16"')
for i, t in enumerate(data["7"]["direct"]["items"][3:]):
    text(x(i), 155, f"{t['case']:+d}", 'font-size="15" text-anchor="middle"')
text(1051, 155, "Right", 'font-size="16" text-anchor="middle"')
for g, size in enumerate(["0.5", "7"]):
    top = 198 + g * 246
    text(33, top, f"Qwen2.5 · {size}B Instruct", 'font-weight="bold" font-size="18"')
    for j, (k, label) in enumerate(
        [
            ("direct", "Direct"),
            ("flat", "Flat examples"),
            ("scripted", "Scripted chat"),
            ("word", "First answer"),
            ("brief", "Justification"),
        ]
    ):
        y = top + 30 + 39 * j
        text(33, y + 6, label, 'font-size="16"')
        row = data[size][k]
        for i, t in enumerate(row["items"][3:]):
            color = "#ccece6" if t["correct"] else "#ffd9bb"
            print(
                f'<rect x="{x(i) - 19}" y="{y - 16}" width="38" height="32" rx="5" fill="{color}"/>'
            )
            text(
                x(i),
                y + 7,
                {"lower": "−", "stable": "=", "higher": "+"}[t["pred"]],
                'font-size="21" text-anchor="middle"',
            )
        text(
            1051,
            y + 6,
            str(row["summary"]["numeric"]) + "/18",
            'font-size="17" text-anchor="middle" font-weight="bold"',
        )
print('<path d="M33 670h1054" stroke="#99afaf"/>')
text(
    33,
    707,
    "− lower      = stable      + higher         Teal = correct       Orange = incorrect",
    'font-size="17"',
)
text(
    33,
    737,
    "AG-006   /   Values in hundredths of a nat. This panel excludes the three named-category checks.",
    'font-size="14"',
)
print("</g></svg>")
