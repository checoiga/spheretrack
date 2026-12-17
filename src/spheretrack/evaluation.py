"""Reconstruction measured against the truth (evaluation only).

``evaluate`` runs the track finder on events and collects, for primary
charged particles inside an eta range:

- efficiency and momentum resolution in bins of pT;
- fake, duplicate and wrong-charge rates;
- pulls of the five track parameters (q/p through c, phi0, d0, z0 and the
  dip angle lam0), (fitted - true) / fitted error, in two momentum ranges;
  for honest errors their width is close to 1;
- cosmic rays that left at least 10 TPC hits above and 10 below the beam:
  how many were found as one track through both sides, how many only as one
  half.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import matching
from .fitting import params_from_state
from .tracking import TrackFinder

PT_EDGES = (0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 20.0)
PULL_NAMES = ("q/p", "phi0", "d0", "z0", "lam0")
PULL_RANGES = ((0.1, 0.5), (0.5, 20.0))
COSMIC_MIN_HITS_PER_SIDE = 10


def robust_width(values: list[float]) -> float:
    """Half the distance between the 16 % and 84 % quantiles (sigma for a Gaussian)."""
    if len(values) < 10:
        return math.nan
    v = sorted(values)
    return (v[int(0.84 * len(v))] - v[int(0.16 * len(v))]) / 2.0


@dataclass
class Result:
    crossings: int = 0
    tracks: int = 0
    fakes: int = 0
    duplicates: int = 0
    matched: int = 0
    wrong_charge: int = 0
    seconds: float = 0.0
    particles: list[int] = field(default_factory=lambda: [0] * (len(PT_EDGES) - 1))
    found: list[int] = field(default_factory=lambda: [0] * (len(PT_EDGES) - 1))
    resolution: list[list[float]] = field(default_factory=lambda: [[] for _ in range(len(PT_EDGES) - 1)])
    pulls: dict = field(default_factory=lambda: {r: {k: [] for k in PULL_NAMES} for r in PULL_RANGES})
    cosmics_crossing: int = 0
    cosmics_both_sides: int = 0
    cosmics_one_side: int = 0

    def efficiency(self, k: int) -> float:
        return self.found[k] / self.particles[k] if self.particles[k] else math.nan


def _bin(pt: float) -> int | None:
    for i in range(len(PT_EDGES) - 1):
        if PT_EDGES[i] <= pt < PT_EDGES[i + 1]:
            return i
    return None


def evaluate(events, finder: TrackFinder, eta_max: float = 0.8) -> Result:
    import time
    res = Result()
    bl = finder.bl
    for ev in events:
        t0 = time.perf_counter()
        tracks = finder.find(ev)
        res.seconds += time.perf_counter() - t0
        res.crossings += 1
        found = matching.match_tracks(ev, tracks)
        res.tracks += len(tracks)
        res.fakes += sum(m.pid is None for m in found)
        res.duplicates += sum(m.duplicate for m in found)
        best = {m.pid: m.track for m in found if m.pid is not None and not m.duplicate}
        for p in ev.truth.particles:
            if p.collision == -1:
                ys = [ev.tpc[i].y for i, lab in enumerate(ev.tpc_labels) if p.pid in lab]
                if min(sum(y > 0 for y in ys), sum(y < 0 for y in ys)) >= COSMIC_MIN_HITS_PER_SIDE:
                    res.cosmics_crossing += 1
                    tr = best.get(p.pid)
                    if tr is not None and tr.origin == "cosmic":
                        res.cosmics_both_sides += 1
                    elif tr is not None:
                        res.cosmics_one_side += 1
                continue
            if not matching.is_primary(p) or abs(p.eta) > eta_max:
                continue
            k = _bin(p.pt)
            if k is None:
                continue
            res.particles[k] += 1
            tr = best.get(p.pid)
            if tr is None:
                continue
            res.found[k] += 1
            res.matched += 1
            res.wrong_charge += tr.charge != p.charge
            res.resolution[k].append((tr.pt - p.pt) / p.pt)
            if tr.cov_plane is None or tr.cov_phi is None:
                continue
            for rng in PULL_RANGES:
                if rng[0] <= p.pt < rng[1]:
                    _pulls(res.pulls[rng], tr, params_from_state(p.vx, p.vy, p.vz, p.px, p.py, p.pz, p.charge, bl))
    return res


def _pulls(store: dict, tr, true) -> None:
    h, cp, cf = tr.params, tr.cov_plane, tr.cov_phi
    diffs = (h.c - true.c,
             (h.phi0 - true.phi0 + math.pi) % (2 * math.pi) - math.pi,
             h.d0 - true.d0, h.z0 - true.z0, h.lam0 - true.lam0)
    errs = (cp[2][2], cf[0][0], cf[1][1], cp[0][0], cp[1][1])
    for name, d, e in zip(PULL_NAMES, diffs, errs):
        if e > 0:
            store[name].append(d / math.sqrt(e))


def report(res: Result, eta_max: float = 0.8) -> str:
    n = max(1, res.crossings)
    lines = [
        f"{res.crossings} crossings, {res.tracks / n:.1f} tracks per crossing, "
        f"{res.crossings / max(1e-9, res.seconds):.1f} crossings/s",
        f"fake tracks {res.fakes / max(1, res.tracks):.2%}, duplicates {res.duplicates / max(1, res.tracks):.2%}, "
        f"wrong charge {res.wrong_charge / max(1, res.matched):.2%}",
        f"primary charged particles with |eta| < {eta_max:g}:",
        f"  {'pT (GeV)':<13} {'particles':>9} {'efficiency':>11} {'sigma(pT)/pT':>13}",
    ]
    for k in range(len(PT_EDGES) - 1):
        lines.append(f"  {PT_EDGES[k]:>5g} - {PT_EDGES[k + 1]:<5g} {res.particles[k]:>9} "
                     f"{res.efficiency(k):>11.3f} {robust_width(res.resolution[k]):>13.4f}")
    lines.append("pulls (fitted - true) / error, width of the central 68 % (1 for honest errors):")
    lines.append(f"  {'pT (GeV)':<11} " + " ".join(f"{name:>10}" for name in PULL_NAMES) + "   tracks")
    for rng in PULL_RANGES:
        store = res.pulls[rng]
        lines.append(f"  {rng[0]:>4g} - {rng[1]:<4g} " + " ".join(f"{robust_width(store[k]):>10.2f}" for k in PULL_NAMES)
                     + f"   {len(store[PULL_NAMES[0]]):>6}")
    if res.cosmics_crossing:
        lines.append(f"cosmic rays crossing both sides of the TPC: {res.cosmics_crossing}, found as one track through both sides "
                     f"{res.cosmics_both_sides / res.cosmics_crossing:.1%}, only one side "
                     f"{res.cosmics_one_side / res.cosmics_crossing:.1%}")
    return "\n".join(lines)
