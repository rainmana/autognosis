"""Planning sensitivity only. SciPy 1.17.0. No confirmatory sample size selection."""

import json
from math import sqrt
from pathlib import Path

from scipy.stats import nct, t


def power(n, d):
    threshold = t.ppf(0.975, n - 1)
    nc = d * sqrt(n)
    return float(nct.sf(threshold, n - 1, nc) + nct.cdf(-threshold, n - 1, nc))


def minimum(d, target):
    lo, hi = 1, 2
    while power(hi, d) < target:
        hi *= 2
    while hi - lo > 1:
        m = (lo + hi) // 2
        if power(m, d) >= target:
            hi = m
        else:
            lo = m
    return hi


if __name__ == "__main__":
    stats = json.loads((Path(__file__).parent / "AG-005/scores.json").read_text())[
        "summary"
    ]
    for d in [0.5, 0.3, 0.2, 0.1, abs(stats["interaction"]) / stats["sd"]]:
        print(f"{d:.7f}", minimum(d, 0.8), minimum(d, 0.9))
