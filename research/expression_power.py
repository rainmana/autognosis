"""Unconditional power by summing over discordance count and direction."""

from math import comb

from score_expression import exact


def mass(n, k, p):
    return comb(n, k) * p**k * (1 - p) ** (n - k)


def power(n, discordance, difference):
    conditional = (1 + difference / discordance) / 2
    return sum(
        mass(n, m, discordance)
        * sum(mass(m, j, conditional) for j in range(m + 1) if exact(j, m - j) <= 0.05)
        for m in range(n + 1)
    )


if __name__ == "__main__":
    for delta in [0.12, 0.15, 0.2]:
        print(delta, power(160, 0.35, delta))
