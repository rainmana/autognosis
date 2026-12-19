"""AG-008 sensitivity examples for future studies with the same decision rule."""

from scipy.stats import binom

for p in (0.55, 0.575, 0.60, 0.65):
    for n in range(16, 2001, 16):
        threshold = int(binom.isf(0.05, n, 0.5)) + 1
        power = binom.sf(threshold - 1, n, p) ** 2
        if power >= 0.90:
            print(f"{p:.1%} | {n:,} | {threshold:,} | {power:.2%}")
            break
