"""One row per reporting condition. Rebuild offline from the AG-010 summary."""

import argparse
import json
from html import escape
from pathlib import Path

LABELS = [
    ("prior", "No practice data"),
    ("numbers", "Numbers"),
    ("winner", "Winner"),
    ("full", "Numbers and winner"),
    ("numbers_explicit", "Numbers"),
    ("practice", "Original request"),
    ("practice_explicit", "Explicit request"),
]
COLORS = ["#006c68", "#6aaebe", "#cf8442", "#d9d8d2"]


def text(x, y, s, size=17, bold=False, anchor="start", color="#14313a"):
    print(
        f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" font-weight="{700 if bold else 400}" font-size="{size}">{escape(str(s))}</text>'
    )


def counts(a):
    n = a["strict"]["valid"]
    return [n, a["extended"]["valid"] - n, a["extended"]["unparsed"], a["truncated"]]


def figure(arms):
    print("""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 735" role="img" aria-labelledby="title desc">
<title id="title">How often did the model give a usable answer?</title>
<desc id="desc">Each row counts 256 responses. An exact answer is a single capital letter. The more permissive rule also accepts a separate answer line. Other finished replies are distinguished from replies cut off at the token limit.</desc>
<rect width="1100" height="735" fill="#f9f9f6"/><g font-family="DejaVu Sans,sans-serif">""")
    text(
        36,
        42,
        "AUTOGNOSIS    /    AG-010                                         QWEN2.5-7B-INSTRUCT",
        15,
        True,
        color="#006c68",
    )
    text(35, 88, "What counted as an answer?", 34, True)
    text(
        36,
        123,
        "Each row shows the same 64 pairs, four ways each. Counts sum to 256.",
        19,
    )
    for i, s in enumerate(["Exact", "Line only", "Other", "Cut off"]):
        xx = 765 + 84 * i
        print(f'<rect x="{xx - 7}" y="150" width="14" height="14" fill="{COLORS[i]}"/>')
        text(xx, 187, s, 15, True, "middle")
    y = 168
    for j, (name, title) in enumerate(LABELS):
        if j in (0, 4, 5):
            if j:
                y += 40
            text(
                36,
                y,
                {
                    0: "Forecast   /   original request",
                    4: "Forecast   /   explicit request",
                    5: "Read the higher practice score   /   numbers",
                }[j],
                18,
                True,
            )
            y += 2
        y += 44
        x = 255
        nums = counts(arms[name])
        if sum(nums) != 256 or min(nums) < 0:
            raise ValueError("Coverage")
        text(36, y, title)
        for i, n in enumerate(nums):
            w = 1.75 * n
            print(
                f'<rect x="{x}" y="{y - 18}" width="{w}" height="25" fill="{COLORS[i]}"/>'
            )
            x += w
            text(765 + 84 * i, y, n, 18, True, "middle")
    text(36, 632, "Exact", 16, True)
    text(
        145, 632, "The entire finished reply was A or B after trimming whitespace.", 16
    )
    text(36, 659, "Line only", 16, True)
    text(145, 659, "A final line matched the broader rule, such as “Answer: B.”", 16)
    text(36, 686, "Other", 16, True)
    text(
        145,
        686,
        "A finished reply matched neither rule. It may still express a choice.",
        16,
    )
    text(36, 713, "Cut off", 16, True)
    text(145, 713, "No end token within 384 tokens. No choice was assigned.", 16)
    print("</g></svg>")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "scores",
        type=Path,
        nargs="?",
        default=Path(__file__).parent / "AG-010/scores.json",
    )
    figure(json.loads(parser.parse_args().scores.read_text())["arms"])
