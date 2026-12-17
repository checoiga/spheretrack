"""Cosmic rays: penetrating particles from the sky, a background to remove.

The cosmic particle is invented (the "skyron": charged, 0.11 GeV). Cosmics
arrive at random times, so a crossing holds a Poisson number of them. Their
direction follows the usual cos^2 law around the vertical, their momentum a
falling power law, and slightly more are positive than negative. Each one
starts on the cosmic cap above the detector and goes down through it: it
does not come from a collision vertex, and it crosses every sphere twice.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .generator import Particle, Truth
from .geometry import CosmicCap
from .sampling import poisson


@dataclass(frozen=True)
class CosmicConfig:
    mean_per_crossing: float = 0.0
    name: str = "skyron"
    mass: float = 0.11
    positive_share: float = 0.55
    p_min: float = 1.0
    p_max: float = 200.0
    spectral_index: float = 2.7
    max_zenith_deg: float = 70.0


def draw_momentum(rng: random.Random, c: CosmicConfig) -> float:
    a = 1.0 - c.spectral_index
    lo, hi = c.p_min ** a, c.p_max ** a
    return (lo + rng.random() * (hi - lo)) ** (1.0 / a)


def draw_direction(rng: random.Random, c: CosmicConfig) -> tuple[float, float, float]:
    """Unit vector pointing down; dN/dcos(zenith) ~ cos^2 up to max_zenith_deg."""
    cmin = math.cos(math.radians(c.max_zenith_deg))
    cos_t = (cmin ** 3 + rng.random() * (1.0 - cmin ** 3)) ** (1.0 / 3.0)
    sin_t = math.sqrt(max(0.0, 1.0 - cos_t * cos_t))
    az = rng.uniform(-math.pi, math.pi)
    return (sin_t * math.cos(az), -cos_t, sin_t * math.sin(az))


def add_cosmics(truth: Truth, rng: random.Random, c: CosmicConfig, cap: CosmicCap) -> int:
    """Append the crossing's cosmics to the truth (collision = -1)."""
    n = poisson(rng, c.mean_per_crossing)
    for _ in range(n):
        p = draw_momentum(rng, c)
        ux, uy, uz = draw_direction(rng, c)
        truth.particles.append(Particle(
            len(truth.particles), -1, c.name, 1 if rng.random() < c.positive_share else -1, c.mass,
            p * ux, p * uy, p * uz,
            rng.uniform(-cap.half_x, cap.half_x), cap.y, rng.uniform(-cap.half_z, cap.half_z),
        ))
    return n
