"""Detector simulation: from the truth to what the detector records.

Every detector is a sphere around the collision point, open only where the
beam pipe goes through. For each particle that reaches the detector:

- charged particles from collisions: stepped outwards through the toroidal
  field, across the beam pipe (a tube), the silicon spheres, the TPC pad
  rows and the calorimeter, with multiple scattering in each; a hit in every cell or pad they cross
  (if the channel is alive and the layer efficient); a small deposit in the
  calorimeter tower they reach. Where a particle passes through a sphere's
  beam hole it leaves no hit there; only those staying inside the hole of
  every sphere escape unseen. A track that turns back inwards is not
  followed further;
- glows: straight to the calorimeter, where they leave all their energy;
- dark neutrals: no signal;
- cosmics: straight down from the cosmic cap to the field sphere, then
  stepped through the field, crossing every sphere twice (going in and
  coming out): two calorimeter deposits, one cap tile.

Readout is binary per channel: the measured position of a silicon or TPC hit
is the centre of its cell or pad, and particles in the same channel share a
hit. Noise hits are added at random; calorimeter towers get Gaussian noise
and a threshold. Hits come out sorted by channel, so their order says
nothing about which particle made them.

``Event.truth`` and the ``*_labels`` lists are for evaluation only.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .generator import Particle, Truth
from .geometry import DeadChannels, Geometry
from .propagation import State, advance, follow, scatter, sphere_crossing

MIP_GEV = 0.3          # energy a charged particle leaves in the calorimeter
CALO_NOISE_GEV = 0.02
CALO_THRESHOLD_GEV = 0.1


@dataclass(frozen=True)
class SimConfig:
    silicon_noise_per_crossing: float = 5.0
    tpc_noise_per_crossing: float = 50.0
    cap_threshold_mip: float = 0.5
    mip_shape: float = 4.0
    trigger: str = "tracker"         # tracker, cap, none
    trigger_min_inner_hits: int = 3  # tracker: hits in the innermost silicon layer


@dataclass(frozen=True)
class Hit:
    channel: tuple
    x: float
    y: float
    z: float


@dataclass
class Event:
    number: int
    silicon: list[Hit] = field(default_factory=list)
    tpc: list[Hit] = field(default_factory=list)
    calorimeter: dict[tuple, float] = field(default_factory=dict)   # tower -> GeV
    cap: dict[tuple, float] = field(default_factory=dict)           # tile -> MIP
    triggered: bool = False
    # evaluation only
    truth: Truth = field(default_factory=Truth)
    silicon_labels: list[list[int]] = field(default_factory=list)
    tpc_labels: list[list[int]] = field(default_factory=list)
    calorimeter_truth: dict[tuple, float] = field(default_factory=dict)


class Simulator:
    def __init__(self, geo: Geometry, config: SimConfig = SimConfig(),
                 dead: DeadChannels | None = None, seed: int | None = None):
        probs = geo.problems()
        if probs:
            raise ValueError("; ".join(probs))
        if config.trigger not in ("tracker", "cap", "none"):
            raise ValueError(f"unknown trigger {config.trigger!r}")
        self.geo, self.config = geo, config
        self.dead = dead or DeadChannels()
        self.rng = random.Random(seed)

    # ---- helpers -------------------------------------------------------------

    def _alive(self, system: str, ch) -> bool:
        return not self.dead.is_dead(system, ch)

    def _mip(self) -> float:
        k = self.config.mip_shape
        return self.rng.gammavariate(k, 1.0 / k)

    # ---- one event -------------------------------------------------------------

    def simulate(self, truth: Truth, number: int = 0) -> Event:
        si: dict[tuple, list] = {}
        tpc: dict[tuple, list] = {}
        calo: dict[tuple, float] = {}
        ev = Event(number, truth=truth)
        for p in truth.particles:
            if not p.final:
                continue
            if p.collision == -1:
                self._cosmic(p, si, tpc, calo, ev)
            elif p.charge != 0:
                self._charged(p, si, tpc, calo, ev)
            elif p.mass == 0.0:
                self._glow(p, calo)
        self._noise(si, tpc)
        ev.silicon, ev.silicon_labels = self._finish(si, "silicon")
        ev.tpc, ev.tpc_labels = self._finish(tpc, "tpc")
        ev.calorimeter_truth = dict(calo)
        ev.calorimeter = self._calo_readout(calo)
        ev.triggered = self._trigger(ev)
        return ev

    def _record(self, store, system: str, ch, pid: int) -> None:
        if ch is None or not self._alive(system, ch):
            return
        store.setdefault(ch, []).append(pid)

    def _finish(self, store, system: str):
        hits, labels = [], []
        center = self.geo.silicon_center if system == "silicon" else self.geo.tpc_center
        for ch in sorted(store):
            hits.append(Hit(ch, *center(ch)))
            labels.append(sorted(set(store[ch])))
        return hits, labels

    def _deposit(self, calo, x, y, z, energy) -> None:
        ch = self.geo.calo_channel(x, y, z)
        if ch is not None and self._alive("calorimeter", ch):
            calo[ch] = calo.get(ch, 0.0) + energy

    # ---- particle kinds --------------------------------------------------------

    def _surfaces(self) -> list:
        geo = self.geo
        out = [("pipe", "tube", geo.beam_pipe.radius, None)]
        out += [("silicon", "sphere", l.radius, i) for i, l in enumerate(geo.silicon)]
        out += [("tpc", "sphere", geo.tpc.row_radius(row), row) for row in range(geo.tpc.n_rows)]
        out += [("calo", "sphere", geo.calorimeter.r_inner, None)]
        return out

    def _charged(self, p: Particle, si, tpc, calo, ev: Event) -> None:
        geo, rng = self.geo, self.rng
        st = State(p.vx, p.vy, p.vz, p.px, p.py, p.pz, p.charge, p.mass)

        def on_cross(kind, idx, at):
            if kind == "pipe":
                scatter(at, geo.beam_pipe.x_over_x0, rng)
                return True
            if geo.in_hole(at.x, at.y):
                return True                           # through this sphere's beam hole: no hit here
            r3 = math.sqrt(at.x * at.x + at.y * at.y + at.z * at.z)
            path_cos = (at.x * at.px + at.y * at.py + at.z * at.pz) / (r3 * at.p)
            if kind == "silicon":
                layer = geo.silicon[idx]
                if rng.random() < layer.efficiency:
                    self._record(si, "silicon", geo.silicon_channel(idx, at.x, at.y, at.z), p.pid)
                scatter(at, layer.x_over_x0, rng, path_cos=path_cos)
                return True
            if kind == "tpc":
                t = geo.tpc
                if rng.random() < t.efficiency:
                    self._record(tpc, "tpc", geo.tpc_channel(idx, at.x, at.y, at.z), p.pid)
                scatter(at, t.x_over_x0_per_row, rng, path_cos=path_cos)
                return True
            self._deposit(calo, at.x, at.y, at.z, min(MIP_GEV, p.energy))
            return False                              # stops in the calorimeter

        # followed outwards until it reaches the calorimeter or turns back inwards
        follow(st, geo.toroid.vector, geo.toroid.strength, self._surfaces(), on_cross,
               r_stop=geo.calorimeter.r_outer)

    def _glow(self, p: Particle, calo) -> None:
        st = State(p.vx, p.vy, p.vz, p.px, p.py, p.pz, 0, 0.0)
        s = sphere_crossing(st, self.geo.calorimeter.r_inner, 0.0)
        if s is None:
            return
        at = advance(st, s, 0.0)
        self._deposit(calo, at.x, at.y, at.z, p.energy)

    def _cosmic(self, p: Particle, si, tpc, calo, ev: Event) -> None:
        geo, rng = self.geo, self.rng
        cap_ch = geo.cap_channel(p.vx, p.vz)
        if cap_ch is not None and self._alive("cosmic_cap", cap_ch) and rng.random() < geo.cosmic_cap.efficiency:
            ev.cap[cap_ch] = ev.cap.get(cap_ch, 0.0) + self._mip()
        outside = State(p.vx, p.vy, p.vz, p.px, p.py, p.pz, 0, p.mass)
        s_in = _sphere_entry(outside, geo.toroid.r_max)
        if s_in is None:
            return
        st = advance(outside, s_in, 0.0)               # straight down to the field sphere
        st.charge = p.charge

        def on_cross(kind, idx, at):
            if kind == "pipe" or geo.in_hole(at.x, at.y):
                return True
            if kind == "silicon":
                if rng.random() < geo.silicon[idx].efficiency:
                    self._record(si, "silicon", geo.silicon_channel(idx, at.x, at.y, at.z), p.pid)
            elif kind == "tpc":
                if rng.random() < geo.tpc.efficiency:
                    self._record(tpc, "tpc", geo.tpc_channel(idx, at.x, at.y, at.z), p.pid)
            else:
                self._deposit(calo, at.x, at.y, at.z, MIP_GEV)
            return True

        # in through the top, out through the bottom: every sphere twice
        follow(st, geo.toroid.vector, geo.toroid.strength, self._surfaces(), on_cross,
               outward_only=False, max_path=4.5 * geo.toroid.r_max, r_stop=geo.toroid.r_max + 1.0)

    # ---- noise, calorimeter, trigger -------------------------------------------

    def _noise(self, si, tpc) -> None:
        from .sampling import poisson
        geo, rng = self.geo, self.rng
        for _ in range(poisson(rng, self.config.silicon_noise_per_crossing)):
            i = rng.randrange(len(geo.silicon))
            l = geo.silicon[i]
            self._record(si, "silicon", (i, rng.randrange(l.n_phi), rng.randrange(l.n_theta)), -1)
        t = geo.tpc
        for _ in range(poisson(rng, self.config.tpc_noise_per_crossing)):
            self._record(tpc, "tpc", (rng.randrange(t.n_rows), rng.randrange(t.n_phi), rng.randrange(t.n_theta)), -1)

    def _calo_readout(self, calo: dict) -> dict:
        c = self.geo.calorimeter
        out = {}
        for ch, e in calo.items():
            sigma = e * math.hypot(c.stochastic / math.sqrt(e), c.constant)
            calo[ch] = e
            measured = e + self.rng.gauss(0.0, math.hypot(sigma, CALO_NOISE_GEV))
            if measured > CALO_THRESHOLD_GEV:
                out[ch] = measured
        # towers with only noise: rare upward fluctuations above threshold
        n_towers = c.n_theta * c.n_phi
        p_noise = 0.5 * math.erfc(CALO_THRESHOLD_GEV / (CALO_NOISE_GEV * math.sqrt(2.0)))
        from .sampling import poisson
        for _ in range(poisson(self.rng, n_towers * p_noise)):
            ch = (self.rng.randrange(c.n_theta), self.rng.randrange(c.n_phi))
            if ch not in out and self._alive("calorimeter", ch):
                out[ch] = CALO_THRESHOLD_GEV + abs(self.rng.gauss(0.0, CALO_NOISE_GEV))
        return out

    def _trigger(self, ev: Event) -> bool:
        """tracker: enough hits in the innermost silicon layer; cap: the cosmic cap fired."""
        cfg = self.config
        if cfg.trigger == "none":
            return True
        if cfg.trigger == "cap":
            return any(v > cfg.cap_threshold_mip for v in ev.cap.values())
        return sum(1 for h in ev.silicon if h.channel[0] == 0) >= cfg.trigger_min_inner_hits


def _sphere_entry(st: State, radius: float) -> float | None:
    """Path length along a straight line to where it enters a sphere at the origin."""
    p = st.p
    ux, uy, uz = st.px / p, st.py / p, st.pz / p
    bq = st.x * ux + st.y * uy + st.z * uz
    c = st.x ** 2 + st.y ** 2 + st.z ** 2 - radius * radius
    delta = bq * bq - c
    if delta <= 0:
        return None
    s3 = -bq - math.sqrt(delta)                # 3D distance
    if s3 <= 0:
        return None
    return s3 * st.pt / p                      # as a transverse path length

