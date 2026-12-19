"""Paired order effects for AG-009. No external dependencies."""

from statistics import mean

from score_context import rows


def text(x, y, s, size=16, style=""):
    print(f'<text x="{x}" y="{y}" font-size="{size}" {style}>{s}</text>')


def line(x, y, a, b, col="#c5d4d3", width=1):
    print(f'<path d="M{x} {y}L{a} {b}" stroke="{col}" stroke-width="{width}"/>')


def fig():
    pairs = []
    for row in rows():

        def gap(start, items=row["items"]):
            return mean(t["left"] - t["right"] for t in items[start : start + 12])

        pairs.append((gap(20), gap(32), row["id"]))
    pairs.sort()
    count = sum(a * b < 0 for a, b, i in pairs)
    print("""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1110 664" role="img" aria-labelledby="h d">
<title id="h">Which edit wins when the same four facts change places?</title>
<desc id="d">A line joins the difference between the two edits on the original and reversed versions of twelve questions. Orange lines cross zero, indicating a change in the winning edit.</desc>
<rect width="1110" height="664" fill="#f8f8f4"/><g fill="#122d3a" font-family="DejaVu Sans,sans-serif">""")
    text(
        38,
        49,
        "Same facts, same tokens, different winning edit",
        29,
        'font-weight="bold"',
    )
    text(
        38,
        84,
        "Each line joins one edit pair’s two scores. Zero means the edits performed equally well.",
        18,
    )
    text(
        38, 130, "Mean log probability gap in nats   /   left edit minus right edit", 16
    )

    def y(v):
        return 366 - v * 1800

    for k in (-8, -4, 0, 4, 8, 12):
        h = y(k / 100)
        line(92, h, 1075, h, "#122d3a" if not k else "#c7d5d2", 2 if not k else 1)
        text(79, h + 5, f"{k / 100:+.2f}" if k else "0", 15, 'text-anchor="end"')
    for j, (a, b, i) in enumerate(pairs):
        x = 103 + j * 15.25
        col = "#c0461e" if a * b < 0 else "#126966"
        print(f"<g><title>Pair {i:02d}, original {a:+.5f}, reversed {b:+.5f}</title>")
        line(x, y(a), x, y(b), col, 2)
        print(
            f'<circle cx="{x}" cy="{y(a)}" r="4.5" fill="{col}"/><circle cx="{x}" cy="{y(b)}" r="4" fill="#f8f8f4" stroke="{col}" stroke-width="2"/></g>'
        )
    text(
        112,
        186,
        f"{count} of {len(pairs)} pairs crossed zero",
        22,
        'font-weight="bold" fill="#b13a19"',
    )
    text(112, 216, "An orange line means the winning edit changed.", 16)
    text(776, 487, "Pairs sorted by original score", 16)
    print(
        '<circle cx="47" cy="554" r="6" fill="#126966"/><circle cx="260" cy="554" r="5.5" fill="#f8f8f4" stroke="#126966" stroke-width="2"/>'
    )
    text(64, 560, "Original fact order", 17)
    text(277, 560, "Reversed fact order", 17)
    text(592, 560, "Above zero, left wins. Below zero, right wins.", 17)
    line(38, 594, 1074, 594)
    text(
        38,
        631,
        "AG-009   /   Qwen2.5-7B-Instruct   /   12 matched questions per pair   /   Exploratory pilot",
        16,
    )
    print("</g></svg>")


if __name__ == "__main__":
    fig()
