"""Rebuild the pair plot with Python 3.12."""

import json
from pathlib import Path

pairs = json.loads((Path(__file__).parent / "AG-007/scores.json").read_text())[
    "bundles"
]
print("""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 540" role="img" aria-labelledby="title desc">
<title id="title">Measured change after each of 48 targeted edits</title>
<desc id="desc">Each vertical line connects edits evaluated on the same twelve questions. Two pairs cross the upper boundary of the stable band, and no pair crosses its lower boundary. Both scripted frames predicted lower for all edits.</desc>
<rect width="1080" height="540" fill="#f8f8f4"/>
<g font-family="DejaVu Sans,sans-serif" fill="#122d3a">
<text x="30" y="44" font-size="26" font-weight="bold">Only two pairs cross a category boundary</text>
<text x="30" y="76" font-size="17">Each line joins the effects of two edits on the same 12 recall questions. Changes are in nats.</text>
<rect x="95" y="220" width="954" height="160" fill="#d9efeb"/>
<rect x="95" y="380" width="954" height="63" fill="#ffe3cb"/>""")


def y(value):
    return 300 - 1600 * value


for v in (0.10, 0.05, 0, -0.05):
    print(
        f'<path d="M95 {y(v)}h954" stroke="#92a7ac"/><text x="81" y="{y(v) + 5}" text-anchor="end" font-size="15">{v:+.2f}</text>'
    )
for i, b in enumerate(pairs):
    x = 114 + 39.8 * i
    a, z = map(y, b["deltas"][:2])
    color = "#a63718" if len(set(b["classes"])) == 2 else "#166477"
    print(
        f'<path d="M{x} {a}V{z}" stroke="{color}" stroke-width="3"/><text x="{x}" y="469" text-anchor="middle" fill="{color}" font-size="15">{i:02d}</text>'
    )
    for n in (a, z):
        print(f'<circle cx="{x}" cy="{n}" r="5.8" fill="{color}" stroke="white"/>')
print("""<g font-size="15" font-weight="bold"><text x="106" y="115">HIGHER · 16 edits</text>
<text x="106" y="367">STABLE · 32 edits</text>
<text x="106" y="418">LOWER · 0 edits     /     Scripted forecast for all 48</text>
<text x="30" y="469">Pair</text></g>
<text x="30" y="514" font-size="16">AG-007   /   Pairs 03 and 13 supply the entire difference in the categorical swap score.</text></g></svg>""")
