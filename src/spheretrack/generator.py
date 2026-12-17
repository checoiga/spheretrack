"""Proton-proton collision generator ("the truth").

One bunch crossing holds a main collision plus a Poisson number of extra
simultaneous collisions, each at its own vertex along the beam. Each
collision produces a cocktail of particles from the catalogue:

- multiplicity: negative binomial;
- pseudorapidity: a plateau with smooth edges;
- transverse momentum: a power law per species; azimuth uniform;
- charged species get +1 or -1 at random;
- decaying neutrals decay at once or after a random flight, isotropically in
  their rest frame, into the catalogue's daughters.

Conservation laws hold exactly for every collision. The two protons bring
charge +2 and four-momentum (sqrt(s), 0, 0, 0); whatever the produced
particles do not carry goes to the beam remnants, which continue along the
beam pipe unseen. The remnant system is stored with each collision and must
be physical (positive energy, timelike four-momentum).
"""

from __future__ import annotations

import math
import random
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from . import particles
from .particles import Species
from .sampling import Tabulated, negative_binomial, poisson


@dataclass(frozen=True)
class Particle:
    pid: int
    collision: int
    name: str
    charge: int
    mass: float
    px: float
    py: float
    pz: float
    vx: float               # production point
    vy: float
    vz: float
    parent: int = -1        # pid of the mother for decay products
    decay_vertex: tuple[float, float, float] | None = None

    @property
    def pt(self) -> float:
        return math.hypot(self.px, self.py)

    @property
    def p(self) -> float:
        return math.sqrt(self.px ** 2 + self.py ** 2 + self.pz ** 2)

    @property
    def energy(self) -> float:
        return math.sqrt(self.p ** 2 + self.mass ** 2)

    @property
    def eta(self) -> float:
        return math.asinh(self.pz / self.pt) if self.pt > 0 else math.copysign(math.inf, self.pz)

    @property
    def phi(self) -> float:
        return math.atan2(self.py, self.px)

    @property
    def final(self) -> bool:
        """True for particles that reach the detector (not decayed)."""
        return self.decay_vertex is None


@dataclass(frozen=True)
class Collision:
    index: int
    vx: float
    vy: float
    vz: float
    produced: int                                    # primary particles
    remnant_charge: int
    remnant_p4: tuple[float, float, float, float]    # (E, px, py, pz)

    @property
    def remnant_mass(self) -> float:
        e, px, py, pz = self.remnant_p4
        return math.sqrt(max(0.0, e * e - px * px - py * py - pz * pz))


@dataclass
class Truth:
    collisions: list[Collision] = field(default_factory=list)
    particles: list[Particle] = field(default_factory=list)


@dataclass(frozen=True)
class GeneratorConfig:
    sqrt_s_gev: float = 40000.0
    mean_multiplicity: float = 55.0      # produced particles per collision
    nbd_k: float = 1.5
    eta_plateau: float = 3.5
    eta_edge: float = 0.8
    eta_max: float = 6.0
    pt_min: float = 0.05
    pt_max: float = 20.0
    vertex_sigma_xy: float = 0.005
    vertex_sigma_z: float = 1.0      # compact crossing region at the centre of the spheres
    extra_collisions_mean: float = 0.0   # simultaneous collisions besides the main one


def eta_shape(eta: float, plateau: float, edge: float) -> float:
    x = (abs(eta) - plateau) / edge
    return 0.0 if x > 50 else 1.0 / (1.0 + math.exp(x))


def power_law_pt(pt: float, mass: float, t: float, n: float) -> float:
    mt = math.sqrt(pt * pt + mass * mass)
    return pt * (1.0 + (mt - mass) / (n * t)) ** (-n)


def two_body(rng: random.Random, mass: float, m1: float, m2: float, p: tuple[float, float, float]):
    """Lab momenta of two daughters from an isotropic decay of a moving mother."""
    q = math.sqrt((mass ** 2 - (m1 + m2) ** 2) * (mass ** 2 - (m1 - m2) ** 2)) / (2.0 * mass)
    cos_t = rng.uniform(-1.0, 1.0)
    sin_t = math.sqrt(1.0 - cos_t * cos_t)
    az = rng.uniform(-math.pi, math.pi)
    k = (q * sin_t * math.cos(az), q * sin_t * math.sin(az), q * cos_t)
    energy = math.sqrt(p[0] ** 2 + p[1] ** 2 + p[2] ** 2 + mass ** 2)
    b = (p[0] / energy, p[1] / energy, p[2] / energy)
    b2 = b[0] ** 2 + b[1] ** 2 + b[2] ** 2
    gamma = energy / mass

    def boost(e_rest, v):
        bv = b[0] * v[0] + b[1] * v[1] + b[2] * v[2]
        f = ((gamma - 1.0) * bv / b2 + gamma * e_rest) if b2 > 0 else 0.0
        return (v[0] + f * b[0], v[1] + f * b[1], v[2] + f * b[2])

    return (boost(math.sqrt(q * q + m1 * m1), k),
            boost(math.sqrt(q * q + m2 * m2), (-k[0], -k[1], -k[2])))


def invariant_mass(*parts: Particle) -> float:
    e = sum(x.energy for x in parts)
    px = sum(x.px for x in parts)
    py = sum(x.py for x in parts)
    pz = sum(x.pz for x in parts)
    return math.sqrt(max(0.0, e * e - px * px - py * py - pz * pz))


class Generator:
    def __init__(self, config: GeneratorConfig = GeneratorConfig(),
                 catalogue: tuple[Species, ...] = particles.CATALOGUE, seed: int | None = None):
        probs = particles.problems(catalogue)
        if probs:
            raise ValueError("; ".join(probs))
        self.config = config
        self.catalogue = catalogue
        self.species = particles.by_name(catalogue)
        self.rng = random.Random(seed)
        self._pt = {s.name: Tabulated.build(
            lambda x, s=s: power_law_pt(x, s.mass, s.spectrum_t, s.spectrum_n), config.pt_min, config.pt_max)
            for s in catalogue}
        edges, acc = [], 0.0
        for s in catalogue:
            acc += s.share
            edges.append((acc, s))
        self._edges = edges

    def mean_pt(self, name: str) -> float:
        return self._pt[name].mean

    def _species(self) -> Species:
        u = self.rng.random() * self._edges[-1][0]
        for edge, s in self._edges:
            if u <= edge:
                return s
        return self._edges[-1][1]

    def _eta(self) -> float:
        c = self.config
        while True:
            eta = self.rng.uniform(-c.eta_max, c.eta_max)
            if self.rng.random() <= eta_shape(eta, c.eta_plateau, c.eta_edge):
                return eta

    def crossing(self) -> Truth:
        truth = Truth()
        n = 1 + poisson(self.rng, self.config.extra_collisions_mean)
        for i in range(n):
            self._collision(truth, i)
        return truth

    def _collision(self, truth: Truth, index: int) -> None:
        c, rng = self.config, self.rng
        vx, vy = rng.gauss(0.0, c.vertex_sigma_xy), rng.gauss(0.0, c.vertex_sigma_xy)
        vz = rng.gauss(0.0, c.vertex_sigma_z)
        n = negative_binomial(rng, c.mean_multiplicity, c.nbd_k)
        start = len(truth.particles)
        for _ in range(n):
            s = self._species()
            pt = self._pt[s.name].draw(rng)
            eta = self._eta()
            phi = rng.uniform(-math.pi, math.pi)
            charge = (1 if rng.random() < 0.5 else -1) if s.charged else 0
            part = Particle(len(truth.particles), index, s.name, charge, s.mass,
                            pt * math.cos(phi), pt * math.sin(phi), pt * math.sinh(eta), vx, vy, vz)
            if s.kind == "decaying":
                self._decay(truth, part, s)
            else:
                truth.particles.append(part)
        primaries = [p for p in truth.particles[start:] if p.parent < 0]
        e = sum(p.energy for p in primaries)
        px = sum(p.px for p in primaries)
        py = sum(p.py for p in primaries)
        pz = sum(p.pz for p in primaries)
        q = sum(p.charge for p in primaries)
        remnant = (c.sqrt_s_gev - e, -px, -py, -pz)
        if remnant[0] <= 0 or remnant[0] ** 2 <= px * px + py * py + pz * pz:
            raise RuntimeError("produced particles exceed the collision energy")
        truth.collisions.append(Collision(index, vx, vy, vz, len(primaries), 2 - q, remnant))

    def _decay(self, truth: Truth, mother: Particle, s: Species) -> None:
        rng = self.rng
        if s.ctau_cm > 0:
            length = -s.ctau_cm * (mother.p / mother.mass) * math.log(1.0 - rng.random())
        else:
            length = 0.0
        u = (mother.px / mother.p, mother.py / mother.p, mother.pz / mother.p)
        dv = (mother.vx + length * u[0], mother.vy + length * u[1], mother.vz + length * u[2])
        truth.particles.append(Particle(**{**mother.__dict__, "decay_vertex": dv}))
        d1, d2 = (self.species[n] for n in s.daughters)
        k1, k2 = two_body(rng, s.mass, d1.mass, d2.mass, (mother.px, mother.py, mother.pz))
        if d1.charged:
            q1 = 1 if rng.random() < 0.5 else -1
            charges = (q1, -q1)
        else:
            charges = (0, 0)
        for d, k, q in ((d1, k1, charges[0]), (d2, k2, charges[1])):
            truth.particles.append(Particle(len(truth.particles), mother.collision, d.name, q, d.mass,
                                            k[0], k[1], k[2], *dv, parent=mother.pid))


def config_from_dict(data: dict) -> GeneratorConfig:
    return GeneratorConfig(**data.get("generator", {}))


def load_config(path: str | Path) -> GeneratorConfig:
    with open(path, "rb") as fh:
        return config_from_dict(tomllib.load(fh))
