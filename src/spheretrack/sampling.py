"""Random draws on top of :mod:`random`; every function takes its own generator."""

from __future__ import annotations

import bisect
import math
import random
from dataclasses import dataclass


def poisson(rng: random.Random, mean: float) -> int:
    """Poisson draw; large means are split into chunks of at most 30."""
    if mean < 0:
        raise ValueError("mean must be >= 0")
    total = 0
    while mean > 0:
        part = min(mean, 30.0)
        mean -= part
        limit = math.exp(-part)
        k, prod = 0, rng.random()
        while prod > limit:
            k += 1
            prod *= rng.random()
        total += k
    return total


def negative_binomial(rng: random.Random, mean: float, k: float) -> int:
    """Gamma-Poisson mixture: variance = mean + mean^2 / k."""
    if mean <= 0:
        return 0
    return poisson(rng, rng.gammavariate(k, mean / k))


@dataclass(frozen=True)
class Tabulated:
    """Inverse-CDF sampler for a density tabulated on a grid."""

    grid: tuple[float, ...]
    cdf: tuple[float, ...]
    mean: float

    @classmethod
    def build(cls, density, lo: float, hi: float, n: int = 4000) -> "Tabulated":
        xs = [lo + (hi - lo) * i / (n - 1) for i in range(n)]
        ys = [max(0.0, density(x)) for x in xs]
        cdf, first = [0.0], 0.0
        for i in range(1, n):
            dx = xs[i] - xs[i - 1]
            cdf.append(cdf[-1] + 0.5 * (ys[i] + ys[i - 1]) * dx)
            first += 0.5 * (xs[i] * ys[i] + xs[i - 1] * ys[i - 1]) * dx
        total = cdf[-1]
        if total <= 0:
            raise ValueError("density integrates to zero")
        return cls(tuple(xs), tuple(v / total for v in cdf), first / total)

    def draw(self, rng: random.Random) -> float:
        u = rng.random()
        i = min(max(bisect.bisect_right(self.cdf, u), 1), len(self.cdf) - 1)
        c0, c1 = self.cdf[i - 1], self.cdf[i]
        x0, x1 = self.grid[i - 1], self.grid[i]
        return x0 if c1 == c0 else x0 + (x1 - x0) * (u - c0) / (c1 - c0)
