"""AG-008 prespecified endpoint and exact binomial planning. Python 3.12."""

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scaling"))
import rank as r


def tail(k, p):
    return math.fsum(
        math.comb(r.N, i) * p**i * (1 - p) ** (r.N - i) for i in range(k, r.N + 1)
    )


def lower(k):
    if k == 0:
        return 0.0
    a, b = 0.0, 1.0
    for _ in range(60):
        m = (a + b) / 2
        if tail(k, m) < 0.025:
            a = m
        else:
            b = m
    return (a + b) / 2


def design():
    k = next(i for i in range(r.N + 1) if tail(i, 0.5) <= 0.05)
    r.check(k == 176, "Boundary")
    return {str(p): [tail(k, p), tail(k, p) ** 2] for p in [0.5, 0.55, 0.6, 0.65]}


def analyze(record):
    seed = record["meta"]["seed"]
    rng = random.Random(seed + 9)
    hints, preds, sums = [record[k] for k in ("hints", "preds", "sums")]
    r.check((len(hints), len(preds), len(sums)) == (2 * r.N, r.N, 6 * r.N), "Lengths")
    wins = ties = left = flip = shuffle = agree = 0
    single = [0, 0, 0]
    for i, f in enumerate(preds):
        x, y = hints[2 * i : 2 * i + 2]
        r.check(f == r.predict(x + y), "Forecast")
        _, _, a, b, c, d = sums[6 * i : 6 * i + 6]
        delta = (a + b) - (c + d)
        wins += f * delta > 0
        ties += f * delta == 0
        left += delta > 0
        flip += f * delta < 0
        shuffle += rng.choice((-1, 1)) * f * delta > 0
        agree += (a - c) * (b - d) > 0
        for j in range(3):
            single[j] += (x[j] - y[j]) * r.BETA[j] * delta > 0
    r.check(wins + flip + ties == r.N, "Partition")
    return {
        "seed": seed,
        "wins": wins,
        "n": r.N,
        "rate": wins / r.N,
        "excess": wins / r.N - 0.5,
        "CI95": [lower(wins), 1 - lower(r.N - wins)],
        "p_one_sided": tail(wins, 0.5),
        "pass": wins >= 176,
        "ties": ties,
        "left": left,
        "flip": flip,
        "shuffle": shuffle,
        "panel_agreement": agree,
        "single": single,
    }


if __name__ == "__main__":
    print(json.dumps(design(), indent=2))
