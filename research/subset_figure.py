"""AG-004 paired means by digit set."""

import json
from pathlib import Path

data = json.loads((Path(__file__).parent / "AG-004/scores.json").read_text())
print("""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 490" role="img" aria-labelledby="t d">
<title id="t">Edit 09 led in every sampled set</title>
<desc id="d">Twenty means, each computed over eighteen queries, ranged from 0.077 to 0.178 nats in favor of edit 09.</desc>
<rect width="840" height="490" fill="#fafaf8"/>
<g font-family="DejaVu Sans, sans-serif" fill="#173241">
<text x="32" y="40" font-weight="bold" font-size="23">Edit 09 led in every sampled digit set</text>
<text x="32" y="68" font-size="15">Each point averages 18 questions. Higher means more probability on the correct digit.</text>""")
for j in range(5):
    y = 401 - j * 70
    print(
        f'<path d="M78 {y}h734" stroke="#cad4da"/><text x="66" y="{y + 5}" text-anchor="end" font-size="14">{j * 0.05:.2f}</text>'
    )
for i, (digits, v) in enumerate(data["sets"].items()):
    x = 95 + i * 36.8
    y = 401 - 1400 * v
    print(
        f'<path d="M{x} 401V{y}" stroke="#9bc4c6" stroke-width="3"/><circle cx="{x}" cy="{y}" r="6" fill="#006a6b"/><text x="{x}" y="427" text-anchor="middle" font-size="13">{digits}</text>'
    )
m = data["contrast"]["partition"]["full"]
print(
    f'<path d="M78 {401 - 1400 * m}h734" stroke="#9c421e" stroke-dasharray="6 4" stroke-width="2"/>'
)
print(
    '<text x="78" y="100" font-size="14">Difference in log probability (nats)</text><text x="595" y="100" fill="#9c421e" font-size="14">Dashed mean +0.123</text>'
)
print(
    '<text x="78" y="468" font-size="14">Digit sets in draw order    /    AUTOGNOSIS    /    AG-004</text></g></svg>'
)
