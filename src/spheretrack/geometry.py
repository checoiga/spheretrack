"""Detector geometry: every sensitive element, its segmentation and the field.

Coordinates: z along the beam, x horizontal, y up (towards the cosmic cap).
Units: cm and tesla. Every detector is a sphere (a thin spherical layer or a
thick spherical shell) centred on the collision point, so particles leave
through detector material in every direction. The only openings are the
holes where the beam pipe goes through, at the two poles. From the beam
outwards:

- beam pipe: thin tube along z, material only; the holes in every sphere
  are just wide enough for it;
- silicon tracker: thin spherical layers, each split into cells in theta
  (polar angle) and phi;
- gas tracker (called TPC here): a thick spherical shell of gas read out in
  32 spherical pad rows, each split into pads in theta and phi;
- electromagnetic calorimeter: a spherical shell of towers in theta and phi,
  read out by scintillator;
- field: an ideal toroidal field around the beam, B proportional to 1/rho,
  filling the sphere that holds every detector (see ``Toroid``);
- cosmic cap: a flat scintillator plate above everything, split into tiles.

Every readout element has a channel id, a tuple of ints. Detector channels
are (layer or row, phi cell, theta cell). ``*_channel`` maps a point to the
channel that contains it (None in a beam hole) and ``*_center`` maps a
channel back to its centre, so a hit can be turned into a measured position.
"""

from __future__ import annotations

import math
import random
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

TWO_PI = 2.0 * math.pi


def _phi_index(phi: float, n: int) -> int:
    return min(n - 1, int((phi % TWO_PI) / TWO_PI * n))


def _phi_center(i: int, n: int) -> float:
    phi = (i + 0.5) * TWO_PI / n
    return phi - TWO_PI if phi > math.pi else phi


def _lin_index(v: float, lo: float, hi: float, n: int) -> int | None:
    if not lo <= v < hi:
        return None
    return min(n - 1, int((v - lo) / (hi - lo) * n))


def _lin_center(i: int, lo: float, hi: float, n: int) -> float:
    return lo + (i + 0.5) * (hi - lo) / n


def _theta(x: float, y: float, z: float) -> float:
    return math.atan2(math.hypot(x, y), z)


def _on_sphere(radius: float, theta: float, phi: float) -> tuple[float, float, float]:
    st = math.sin(theta)
    return radius * st * math.cos(phi), radius * st * math.sin(phi), radius * math.cos(theta)


@dataclass(frozen=True)
class BeamPipe:
    radius: float = 1.0
    x_over_x0: float = 0.0025
    clearance: float = 0.3        # the holes in the spheres are this much wider

    @property
    def hole_radius(self) -> float:
        return self.radius + self.clearance


@dataclass(frozen=True)
class SiliconLayer:
    radius: float
    n_theta: int         # cells from pole to pole
    n_phi: int           # cells around the beam
    x_over_x0: float = 0.008
    efficiency: float = 0.99

    @property
    def pitch_rphi(self) -> float:
        """Cell size along phi at the equator (cm)."""
        return TWO_PI * self.radius / self.n_phi

    @property
    def pitch_theta(self) -> float:
        """Cell size along theta (cm)."""
        return math.pi * self.radius / self.n_theta


@dataclass(frozen=True)
class Tpc:
    r_inner: float = 30.0
    r_outer: float = 100.0
    n_rows: int = 32
    n_theta: int = 270   # pads from pole to pole in each row (the bending direction)
    n_phi: int = 135     # pads around the beam in each row
    x_over_x0_per_row: float = 0.0006
    efficiency: float = 0.96

    def row_radius(self, row: int) -> float:
        return self.r_inner + (row + 0.5) * (self.r_outer - self.r_inner) / self.n_rows


@dataclass(frozen=True)
class Calorimeter:
    r_inner: float = 110.0
    depth: float = 25.0
    n_theta: int = 40
    n_phi: int = 64
    stochastic: float = 0.12     # energy resolution: stochastic term (sqrt GeV)
    constant: float = 0.015      # energy resolution: constant term

    @property
    def r_outer(self) -> float:
        return self.r_inner + self.depth


@dataclass(frozen=True)
class Toroid:
    """Ideal toroidal field: field lines are circles around the beam.

    B = b_ref_t * r_ref / rho along phi (rho = distance from the beam), for
    r_min <= rho and inside the sphere of radius r_max; no field elsewhere
    (along the beam, inside the holes, and outside). A charged particle from
    the beam line stays in its plane of constant phi and bends in theta:
    towards the poles or towards the equator, according to its charge.
    """

    b_ref_t: float = 1.0
    r_ref: float = 20.0
    r_min: float = 2.0
    r_max: float = 200.0

    def strength(self, x: float, y: float, z: float) -> float:
        rho = math.hypot(x, y)
        if rho < self.r_min or x * x + y * y + z * z >= self.r_max ** 2:
            return 0.0
        return self.b_ref_t * self.r_ref / rho

    def vector(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        rho = math.hypot(x, y)
        b = self.strength(x, y, z)
        if b == 0.0:
            return (0.0, 0.0, 0.0)
        return (-b * y / rho, b * x / rho, 0.0)


@dataclass(frozen=True)
class CosmicCap:
    """A horizontal scintillator plate above the detector, split into tiles."""

    y: float = 250.0
    half_x: float = 200.0
    half_z: float = 200.0
    n_x: int = 8
    n_z: int = 8
    efficiency: float = 0.98


@dataclass(frozen=True)
class Geometry:
    beam_pipe: BeamPipe = field(default_factory=BeamPipe)
    silicon: tuple[SiliconLayer, ...] = (
        SiliconLayer(4.0, 64, 64),
        SiliconLayer(7.0, 110, 110),
        SiliconLayer(11.0, 172, 172),
        SiliconLayer(16.0, 250, 250),
        SiliconLayer(23.0, 360, 360),
    )
    tpc: Tpc = field(default_factory=Tpc)
    calorimeter: Calorimeter = field(default_factory=Calorimeter)
    toroid: Toroid = field(default_factory=Toroid)
    cosmic_cap: CosmicCap = field(default_factory=CosmicCap)

    # ---- checks -------------------------------------------------------------

    def problems(self) -> list[str]:
        out = []
        radii = [self.beam_pipe.hole_radius] + [l.radius for l in self.silicon]
        if radii != sorted(radii) or len(set(radii)) != len(radii):
            out.append("silicon layers must have increasing, distinct radii, all outside the beam hole")
        if self.silicon and self.silicon[-1].radius >= self.tpc.r_inner:
            out.append("the outermost silicon layer must sit inside the TPC")
        if self.tpc.r_inner >= self.tpc.r_outer:
            out.append("TPC inner radius must be below its outer radius")
        if self.tpc.r_outer >= self.calorimeter.r_inner:
            out.append("the calorimeter must sit outside the TPC")
        if self.calorimeter.r_outer >= self.toroid.r_max:
            out.append("every detector, the calorimeter included, must sit inside the field sphere")
        if self.toroid.r_min > self.beam_pipe.hole_radius * 2:
            out.append("the field must start close to the beam hole")
        if self.cosmic_cap.y <= self.toroid.r_max:
            out.append("the cosmic cap must sit above the field sphere")
        for i, l in enumerate(self.silicon):
            if l.n_phi < 1 or l.n_theta < 1:
                out.append(f"silicon layer {i}: segmentation must be at least 1 x 1")
        return out

    def in_hole(self, x: float, y: float) -> bool:
        """True where a sphere is open for the beam pipe."""
        return math.hypot(x, y) < self.beam_pipe.hole_radius

    def acceptance_theta(self, radius: float) -> float:
        """Polar angle of the edge of the beam hole on a sphere of this radius."""
        return math.asin(min(1.0, self.beam_pipe.hole_radius / radius))

    # ---- channels -----------------------------------------------------------

    def channel_counts(self) -> dict[str, int]:
        return {
            "silicon": sum(l.n_phi * l.n_theta for l in self.silicon),
            "tpc": self.tpc.n_rows * self.tpc.n_phi * self.tpc.n_theta,
            "calorimeter": self.calorimeter.n_theta * self.calorimeter.n_phi,
            "cosmic_cap": self.cosmic_cap.n_x * self.cosmic_cap.n_z,
        }

    def silicon_channel(self, layer: int, x: float, y: float, z: float) -> tuple[int, int, int] | None:
        if self.in_hole(x, y):
            return None
        l = self.silicon[layer]
        it = _lin_index(_theta(x, y, z), 0.0, math.pi + 1e-12, l.n_theta)
        return (layer, _phi_index(math.atan2(y, x), l.n_phi), it)

    def silicon_center(self, ch: tuple[int, int, int]) -> tuple[float, float, float]:
        layer, iphi, it = ch
        l = self.silicon[layer]
        return _on_sphere(l.radius, _lin_center(it, 0.0, math.pi, l.n_theta), _phi_center(iphi, l.n_phi))

    def tpc_stagger(self, row: int) -> tuple[float, float]:
        """Pad boundaries are shifted from row to row (by a fixed, irregular
        fraction of a pad), so a straight track does not see the same edges
        in every row."""
        t = self.tpc
        return ((row * 0.618034) % 1.0) * TWO_PI / t.n_phi, ((row * 0.381966) % 1.0) * math.pi / t.n_theta

    def tpc_channel(self, row: int, x: float, y: float, z: float) -> tuple[int, int, int] | None:
        t = self.tpc
        if self.in_hole(x, y) or not 0 <= row < t.n_rows:
            return None
        sp, st = self.tpc_stagger(row)
        theta = _theta(x, y, z) - st
        it = min(t.n_theta - 1, max(0, int(theta / math.pi * t.n_theta))) if theta > -st else 0
        return (row, _phi_index(math.atan2(y, x) - sp, t.n_phi), it)

    def tpc_center(self, ch: tuple[int, int, int]) -> tuple[float, float, float]:
        row, iphi, it = ch
        t = self.tpc
        sp, st = self.tpc_stagger(row)
        theta = min(math.pi, _lin_center(it, 0.0, math.pi, t.n_theta) + st)
        return _on_sphere(t.row_radius(row), theta, _phi_center(iphi, t.n_phi) + sp)

    def calo_channel(self, x: float, y: float, z: float) -> tuple[int, int] | None:
        if self.in_hole(x, y):
            return None
        c = self.calorimeter
        it = _lin_index(_theta(x, y, z), 0.0, math.pi + 1e-12, c.n_theta)
        return (it, _phi_index(math.atan2(y, x), c.n_phi))

    def calo_center(self, ch: tuple[int, int]) -> tuple[float, float]:
        """(eta, phi) of a tower's centre."""
        c = self.calorimeter
        theta = _lin_center(ch[0], 0.0, math.pi, c.n_theta)
        return -math.log(math.tan(theta / 2.0)), _phi_center(ch[1], c.n_phi)

    def cap_channel(self, x: float, z: float) -> tuple[int, int] | None:
        c = self.cosmic_cap
        ix = _lin_index(x, -c.half_x, c.half_x, c.n_x)
        iz = _lin_index(z, -c.half_z, c.half_z, c.n_z)
        if ix is None or iz is None:
            return None
        return (ix, iz)

    def cap_center(self, ch: tuple[int, int]) -> tuple[float, float, float]:
        c = self.cosmic_cap
        return (_lin_center(ch[0], -c.half_x, c.half_x, c.n_x), c.y,
                _lin_center(ch[1], -c.half_z, c.half_z, c.n_z))

    def field_at(self, x: float, y: float, z: float) -> float:
        """Field strength (tesla); its direction is along phi."""
        return self.toroid.strength(x, y, z)

    # ---- description ---------------------------------------------------------

    def describe(self) -> str:
        s, t, c, m = self.silicon, self.tpc, self.calorimeter, self.toroid
        bp = self.beam_pipe
        lines = [f"beam pipe       r {bp.radius:g} cm, x/X0 {bp.x_over_x0:g}; holes of r {bp.hole_radius:g} cm "
                 f"in every sphere"]
        for i, l in enumerate(s):
            eta = -math.log(math.tan(self.acceptance_theta(l.radius) / 2.0))
            lines.append(f"silicon {i}       sphere r {l.radius:5.1f} cm, {l.n_theta} x {l.n_phi} cells "
                         f"({l.pitch_theta * 10:.1f} x {l.pitch_rphi * 10:.1f} mm), |eta| < {eta:.2f}")
        eta_t = -math.log(math.tan(self.acceptance_theta(t.r_inner) / 2.0))
        lines.append(f"TPC             spherical shell r {t.r_inner:g}..{t.r_outer:g} cm, {t.n_rows} rows x "
                     f"{t.n_theta} x {t.n_phi} pads, |eta| < {eta_t:.2f} at the inner row")
        eta_c = -math.log(math.tan(self.acceptance_theta(c.r_inner) / 2.0))
        lines.append(f"calorimeter     spherical shell r {c.r_inner:g}..{c.r_outer:g} cm, {c.n_theta} x {c.n_phi} "
                     f"towers, |eta| < {eta_c:.2f}, sigma/E = {c.stochastic:g}/sqrt(E) + {c.constant:g}")
        lines.append(f"field           ideal toroid around the beam, B = {m.b_ref_t:g} T x {m.r_ref:g} cm / rho, "
                     f"for rho > {m.r_min:g} cm inside r {m.r_max:g} cm")
        cc = self.cosmic_cap
        lines.append(f"cosmic cap      y {cc.y:g} cm, {2 * cc.half_x:g} x {2 * cc.half_z:g} cm, "
                     f"{cc.n_x} x {cc.n_z} tiles")
        counts = self.channel_counts()
        lines.append("channels: " + ", ".join(f"{k} {v:,}" for k, v in counts.items())
                     + f"; total {sum(counts.values()):,}")
        return "\n".join(lines)


@dataclass(frozen=True)
class DeadChannels:
    """Channels switched off for a run, drawn at random from a seed."""

    silicon: frozenset = frozenset()
    tpc: frozenset = frozenset()
    calorimeter: frozenset = frozenset()
    cosmic_cap: frozenset = frozenset()

    def is_dead(self, system: str, channel: tuple) -> bool:
        return channel in getattr(self, system)

    def counts(self) -> dict[str, int]:
        return {k: len(getattr(self, k)) for k in ("silicon", "tpc", "calorimeter", "cosmic_cap")}


def draw_dead_channels(geo: Geometry, fraction: float, seed: int = 0) -> DeadChannels:
    """Mark a fraction of each system's channels as dead.

    Silicon, calorimeter and cap channels are drawn one by one; the TPC
    is too large for that, so whole pad groups (one row, one phi pad, all theta)
    die together, as when a readout card fails.
    """
    if not 0.0 <= fraction < 1.0:
        raise ValueError("dead fraction must be in [0, 1)")
    rng = random.Random(seed)

    def pick(total: int) -> list[int]:
        k = round(total * fraction)
        return rng.sample(range(total), k) if k else []

    si = set()
    for layer, l in enumerate(geo.silicon):
        for idx in pick(l.n_phi * l.n_theta):
            si.add((layer, idx // l.n_theta, idx % l.n_theta))
    t = geo.tpc
    tpc = frozenset((idx // t.n_phi, idx % t.n_phi) for idx in pick(t.n_rows * t.n_phi))
    c = geo.calorimeter
    calo = frozenset((idx // c.n_phi, idx % c.n_phi) for idx in pick(c.n_theta * c.n_phi))
    cc = geo.cosmic_cap
    cap = frozenset((idx // cc.n_z, idx % cc.n_z) for idx in pick(cc.n_x * cc.n_z))
    return DeadChannels(frozenset(si), _TpcDead(tpc), calo, cap)


class _TpcDead(frozenset):
    """Dead TPC readout cards: (row, phi pad) pairs that kill every theta pad."""

    def __contains__(self, channel) -> bool:
        return frozenset.__contains__(self, tuple(channel[:2]))


def from_dict(data: dict) -> Geometry:
    g = Geometry()
    kw = {}
    if "beam_pipe" in data:
        kw["beam_pipe"] = BeamPipe(**data["beam_pipe"])
    if "silicon" in data:
        kw["silicon"] = tuple(SiliconLayer(**layer) for layer in data["silicon"])
    if "tpc" in data:
        kw["tpc"] = Tpc(**data["tpc"])
    if "calorimeter" in data:
        kw["calorimeter"] = Calorimeter(**data["calorimeter"])
    if "toroid" in data:
        kw["toroid"] = Toroid(**data["toroid"])
    if "cosmic_cap" in data:
        kw["cosmic_cap"] = CosmicCap(**data["cosmic_cap"])
    geo = Geometry(**{**g.__dict__, **kw})
    probs = geo.problems()
    if probs:
        raise ValueError("; ".join(probs))
    return geo


def load(path: str | Path) -> Geometry:
    with open(path, "rb") as fh:
        return from_dict(tomllib.load(fh))
