"""Regenerate the AG-002 plot using the committed observations."""

from pathlib import Path
import json

d = Path(__file__).resolve().parent / "AG-002"
a = json.loads((d / "replay.json").read_text())["arms"]
svg = [
    """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 570" role="img" aria-labelledby="title desc">
<title id="title">The effect of the layer 12 ablation on 12 recall prompts</title>
<desc id="desc">One item improved by 1.071 nats. Eleven of twelve improved with the selected mask. Nine improved with the random mask, whose mean was negative.</desc>
<rect width="800" height="570" fill="#f8f8f3"/>
<g fill="#122c33" font-family="sans-serif">
<text x="28" y="40" font-size="25" font-weight="bold">One prompt accounts for 55% of the net gain</text>
<text x="28" y="70" font-size="16">Change in log probability of the correct digit, in nats</text>
<text x="28" y="108" font-size="15">Item</text>
<text x="582" y="108" font-size="15" fill="#076c65" font-weight="bold">Selected</text>
<text x="692" y="108" font-size="15" fill="#a64614" font-weight="bold">Random</text>"""
]
for t in [-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1]:
    x = 163 + 360 * t
    svg.append(
        f'<path d="M{x} 119v398" stroke="{"#47656a" if t == 0 else "#d7ded8"}"/><text x="{x}" y="544" font-size="14" text-anchor="middle">{t}</text>'
    )
for i in range(12):
    y = 137 + i * 33
    svg.append(
        f'<text x="55" y="{y + 5}" font-size="16" text-anchor="end">{i + 1:02d}</text>'
    )
    for arm, c, dy, tx in [
        ("target", "#076c65", -5, 654),
        ("random", "#a64614", 5, 764),
    ]:
        v = a[arm]["items"][i]["logp_change"]
        svg.append(
            f'<rect x="{163 + min(0, 360 * v)}" y="{y + dy - 4}" width="{abs(360 * v)}" height="8" fill="{c}"/><text x="{tx}" y="{y + 5}" fill="{c}" font-size="16" font-family="monospace" text-anchor="end">{v:+.4f}</text>'
        )
svg.append("</g></svg>")
(d / "items.svg").write_text("\n".join(svg) + "\n")
