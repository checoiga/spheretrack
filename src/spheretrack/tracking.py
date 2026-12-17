"""Track finding and fitting from the measured hits only.

In the toroidal field a track from the beam line keeps its azimuth phi and
bends only in theta, so every hit is read as (sphere radius, theta, phi):

1. Cosmic pass, only when the cosmic cap fired, and first, so that the two
   halves of a cosmic ray are not taken for two tracks from the beam line.
   A cosmic crosses the whole detector top to bottom, nowhere near the
   beam: pairs of outer hits, one above and one below the beam, define a
   line; the hits near it are collected, a gently curved path is fitted
   through them and the hits near that are collected again. Carried up
   from its top, the path must meet a tile of the cap that fired.
2. TPC pass: seeds are three hits in three pad rows with the same phi (within
   a pad or two) and a smooth theta; each seed is followed row by row,
   inwards and outwards, predicting theta from a local fit to the hits
   already taken and phi from their average. Accepted tracks are fitted with
   the full track model and extended inwards through the silicon spheres.
3. Silicon pass, on the hits left over, for soft tracks that turn back
   before the TPC: pairs of hits in two middle layers with the same phi,
   then the other layers.

Each collision track gets a final fit: a straight line seen along the beam
(phi0, d0) and the bending in its own plane (z0, lam0, c), with hit errors
that include multiple scattering in the beam pipe, the silicon and the TPC
gas. Cosmic tracks keep their curved-line fit and no momentum.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .fitting import HitNoise, TrackParams, fit_phi, fit_plane, plane_path, solve
from .geometry import TWO_PI, Geometry
from .propagation import SCATTER_SCALE_GEV
from .simulation import Event

SQRT12 = math.sqrt(12.0)


@dataclass(frozen=True)
class TrackingConfig:
    seed_row_step: int = 3
    seed_outer_rows: tuple[int, ...] = ()     # empty: every 5 rows from the outermost
    seed_phi_pads: float = 1.6                # phi window, in pads
    seed_dtheta: float = 0.25                 # rad between seed rows
    seed_theta_pads: float = 3.0              # theta window for the third hit, in pads
    follow_phi_pads: float = 1.6
    follow_theta_pads: float = 2.5
    max_missing_rows: int = 4
    min_tpc_hits: int = 8
    silicon_phi_cells: float = 1.6
    silicon_theta_cells: float = 2.5
    silicon_soft_gev: float = 0.3             # windows x (1 + this / p) for multiple scattering
    beam_z_sigma_cm: float = 3.0              # loose prior on z0 while extending into the silicon
    standalone: bool = True
    min_silicon_hits: int = 4
    cosmics: bool = True
    cosmic_min_hits: int = 20
    cosmic_road_cm: tuple[float, ...] = (8.0, 3.0)
    scattering_in_errors: bool = True
    assumed_mass_gev: float = 0.14
    tpc_scatter_groups: int = 4


@dataclass
class Track:
    params: TrackParams
    silicon: list[int] = field(default_factory=list)   # indices into Event.silicon
    tpc: list[int] = field(default_factory=list)       # indices into Event.tpc
    chi2: float = 0.0
    cov_plane: list[list[float]] | None = None         # (z0, lam0, c)
    cov_phi: list[list[float]] | None = None           # (phi0, d0)
    p: float = math.nan
    pt: float = math.nan
    charge: int = 0
    origin: str = "tpc"                                # tpc, silicon or cosmic

    @property
    def n_hits(self) -> int:
        return len(self.silicon) + len(self.tpc)

    @property
    def eta(self) -> float:
        return math.asinh(math.tan(self.params.lam0))

    @property
    def phi(self) -> float:
        return self.params.phi0


def _wrap(a: float) -> float:
    return (a + math.pi) % TWO_PI - math.pi


class _Hit:
    """A measured hit as the finder sees it."""

    __slots__ = ("i", "layer", "radius", "theta", "phi", "x", "y", "z")

    def __init__(self, i, layer, radius, h):
        self.i, self.layer, self.radius = i, layer, radius
        self.x, self.y, self.z = h.x, h.y, h.z
        self.theta = math.atan2(math.hypot(h.x, h.y), h.z)
        self.phi = math.atan2(h.y, h.x)


class _Index:
    """Hits of one detector grouped by row (layer) and phi cell."""

    def __init__(self, hits, n_rows: int, n_phi_of):
        self.rows: list[dict[int, list]] = [dict() for _ in range(n_rows)]
        self.n_phi = [n_phi_of(row) for row in range(n_rows)]
        for h in hits:
            self.rows[h.layer].setdefault(int((h.phi % TWO_PI) / TWO_PI * self.n_phi[h.layer]), []).append(h)

    def near(self, row: int, phi: float, half_width: float):
        n = self.n_phi[row]
        half_width = min(math.pi, half_width)
        lo = math.floor(((phi - half_width) % TWO_PI) / TWO_PI * n)
        span = int(math.ceil(2 * half_width / TWO_PI * n)) + 1
        cells = self.rows[row]
        for k in range(min(span, n)):
            yield from cells.get((lo + k) % n, ())

    def all_in(self, row: int):
        for lst in self.rows[row].values():
            yield from lst


def _local_theta(taken: list, radius: float) -> float:
    """theta at a radius from a straight or quadratic fit of theta against
    radius through the nearest hits already on the track."""
    near = sorted(taken, key=lambda h: abs(h.radius - radius))[:5]
    if len(near) == 1:
        return near[0].theta
    xs = [h.radius for h in near]
    ys = [h.theta for h in near]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return my
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my + b * (radius - mx)


class TrackFinder:
    def __init__(self, geo: Geometry, config: TrackingConfig = TrackingConfig()):
        self.geo, self.config = geo, config
        t = geo.tpc
        self.row_r = [t.row_radius(row) for row in range(t.n_rows)]
        self.tpc_dphi, self.tpc_dtheta = TWO_PI / t.n_phi, math.pi / t.n_theta
        self.si_dphi = [TWO_PI / l.n_phi for l in geo.silicon]
        self.si_dtheta = [math.pi / l.n_theta for l in geo.silicon]
        self.bl = geo.toroid.b_ref_t * geo.toroid.r_ref

    # ---- public ----------------------------------------------------------------

    def find(self, ev: Event) -> list[Track]:
        geo = self.geo
        tpc = [_Hit(i, h.channel[0], self.row_r[h.channel[0]], h) for i, h in enumerate(ev.tpc)]
        si = [_Hit(i, h.channel[0], geo.silicon[h.channel[0]].radius, h) for i, h in enumerate(ev.silicon)]
        tpc_idx = _Index(tpc, geo.tpc.n_rows, lambda r: geo.tpc.n_phi)
        si_idx = _Index(si, len(geo.silicon), lambda r: geo.silicon[r].n_phi)
        used_t: set[int] = set()
        used_s: set[int] = set()
        tracks = []
        if self.config.cosmics and ev.cap:
            # the cosmic cap saw something: look for a cosmic ray first, so its
            # two halves are not taken for two tracks from the beam line
            tracks.extend(self._cosmic_pass(tpc, si, used_t, used_s, set(ev.cap)))
        for hits in self._tpc_pass(tpc_idx, used_t):
            sil = self._extend_silicon(hits, si_idx, used_s)
            tracks.append(self._make(sil, hits, "tpc"))
        if self.config.standalone:
            for sil in self._silicon_pass(si_idx, used_s):
                tracks.append(self._make(sil, [], "silicon"))
        return [t for t in tracks if t is not None]

    # ---- TPC pass ----------------------------------------------------------------

    def _tpc_pass(self, idx: _Index, used: set[int]):
        cfg = self.config
        step = cfg.seed_row_step
        n = len(self.row_r)
        outer = cfg.seed_outer_rows or tuple(range(n - 1, 2 * step - 1, -5))
        for ra in outer:
            rb, rc = ra - step, ra - 2 * step
            for a in sorted(idx.all_in(ra), key=lambda h: h.i):
                if a.i in used:
                    continue
                best = None
                for seed in self._seeds(idx, used, a, rb, rc):
                    cand = self._follow(idx, used, seed)
                    if cand is not None and (best is None or len(cand) > len(best)):
                        best = cand
                if best is not None and len(best) >= cfg.min_tpc_hits:
                    used.update(h.i for h in best)
                    yield sorted(best, key=lambda h: h.radius)

    def _seeds(self, idx, used, a, rb, rc):
        cfg = self.config
        wphi = cfg.seed_phi_pads * self.tpc_dphi
        for b in idx.near(rb, a.phi, wphi):
            if b.i in used or abs(_wrap(a.phi - b.phi)) > wphi or abs(a.theta - b.theta) > cfg.seed_dtheta:
                continue
            slope = (a.theta - b.theta) / (a.radius - b.radius)
            for c in idx.near(rc, b.phi, wphi):
                if c.i in used or abs(_wrap(b.phi - c.phi)) > wphi:
                    continue
                pred = b.theta + slope * (c.radius - b.radius)
                if abs(c.theta - pred) > cfg.seed_theta_pads * self.tpc_dtheta + 0.5 * abs(a.theta - b.theta):
                    continue
                yield [c, b, a]

    def _follow(self, idx: _Index, used: set[int], seed: list):
        cfg = self.config
        taken = list(seed)
        ids = {h.i for h in seed}
        rows = [h.layer for h in seed]
        lo, hi = min(rows), max(rows)
        plan = [list(range(lo - 1, -1, -1)), [r for r in range(lo + 1, hi) if r not in rows],
                list(range(hi + 1, len(self.row_r)))]
        for path in plan:
            missing = 0
            for row in path:
                radius = self.row_r[row]
                theta = _local_theta(taken, radius)
                phi = math.atan2(sum(math.sin(h.phi) for h in taken[-6:]), sum(math.cos(h.phi) for h in taken[-6:]))
                widen = 1.0 + 3.0 / len(taken)
                wphi = cfg.follow_phi_pads * self.tpc_dphi * widen
                wth = cfg.follow_theta_pads * self.tpc_dtheta * widen
                best, best_d = None, 1.0
                for h in idx.near(row, phi, wphi):
                    if h.i in used or h.i in ids:
                        continue
                    d = (_wrap(h.phi - phi) / wphi) ** 2 + ((h.theta - theta) / wth) ** 2
                    if d < best_d:
                        best, best_d = h, d
                if best is None:
                    missing += 1
                    if missing > cfg.max_missing_rows:
                        break
                    continue
                missing = 0
                taken.append(best)
                ids.add(best.i)
        return taken if len(taken) >= cfg.min_tpc_hits else None

    # ---- silicon -----------------------------------------------------------------

    def _quick_fit(self, hits: list, prior_z0: float | None):
        hits = sorted(hits, key=lambda h: h.radius)
        radii = [h.radius for h in hits]
        thetas = [h.theta for h in hits]
        rhos = [h.radius * math.sin(h.theta) for h in hits]
        phis = [h.phi for h in hits]
        d_th = [(h.radius * self._dtheta(h) / SQRT12) ** 2 for h in hits]
        d_ph = [(max(0.05, r) * self._dphi(h) / SQRT12) ** 2 for h, r in zip(hits, rhos)]
        phi0, d0, _ = fit_phi(rhos, phis, HitNoise(d_ph), prior_d0=0.2)
        ref = phi0
        sides = [1 if abs(_wrap(p - ref)) < math.pi / 2 else -1 for p in phis]
        (z0, lam0, c), chi2, _, _ = fit_plane(radii, thetas, HitNoise(d_th), self.geo.toroid.r_min,
                                              prior_z0=prior_z0, sides=sides, iterations=5)
        return TrackParams(phi0, d0, z0, lam0, c)

    def _dtheta(self, h) -> float:
        return self.si_dtheta[h.layer] if h.radius < self.row_r[0] - 1e-6 else self.tpc_dtheta

    def _dphi(self, h) -> float:
        return self.si_dphi[h.layer] if h.radius < self.row_r[0] - 1e-6 else self.tpc_dphi

    def _extend_silicon(self, tpc_hits: list, idx: _Index, used: set[int]) -> list:
        cfg, geo = self.config, self.geo
        par = self._quick_fit(tpc_hits, cfg.beam_z_sigma_cm)
        p = par.momentum(self.bl)
        soft = 1.0 + cfg.silicon_soft_gev / max(1e-3, p)
        radii = [l.radius for l in geo.silicon]
        path = plane_path(par.z0, par.lam0, par.c, radii, geo.toroid.r_min)
        found = []
        for layer in range(len(geo.silicon) - 1, -1, -1):
            pt = path[layer]
            if pt is None:
                continue
            theta, rho = pt[0], pt[1]
            phi = par.phi_at(rho)
            wphi = cfg.silicon_phi_cells * self.si_dphi[layer] * soft
            wth = cfg.silicon_theta_cells * self.si_dtheta[layer] * soft
            best, best_d = None, 1.0
            for h in idx.near(layer, phi, wphi):
                if h.i in used:
                    continue
                d = (_wrap(h.phi - phi) / wphi) ** 2 + ((h.theta - theta) / wth) ** 2
                if d < best_d:
                    best, best_d = h, d
            if best is not None:
                found.append(best)
                used.add(best.i)
        return sorted(found, key=lambda h: h.radius)

    def _silicon_pass(self, idx: _Index, used: set[int]):
        cfg, geo = self.config, self.geo
        n = len(geo.silicon)
        if n < 3:
            return
        la, lb = 2, 1
        for a in sorted(idx.all_in(la), key=lambda h: h.i):
            if a.i in used:
                continue
            best = None
            wphi_b = 2.5 * self.si_dphi[lb]
            for b in idx.near(lb, a.phi, wphi_b):
                if b.i in used or abs(_wrap(a.phi - b.phi)) > wphi_b or abs(a.theta - b.theta) > 0.4:
                    continue
                taken = [b, a]
                for layer in [0] + list(range(la + 1, n)):
                    radius = geo.silicon[layer].radius
                    theta = _local_theta(taken, radius)
                    phi = math.atan2(sum(math.sin(h.phi) for h in taken), sum(math.cos(h.phi) for h in taken))
                    wphi = 2.5 * self.si_dphi[layer]
                    wth = 4.0 * self.si_dtheta[layer] + 0.1 * abs(a.theta - b.theta)
                    pick, pick_d = None, 1.0
                    for h in idx.near(layer, phi, wphi):
                        if h.i in used or h in taken:
                            continue
                        d = (_wrap(h.phi - phi) / wphi) ** 2 + ((h.theta - theta) / wth) ** 2
                        if d < pick_d:
                            pick, pick_d = h, d
                    if pick is not None:
                        taken.append(pick)
                if len(taken) >= cfg.min_silicon_hits and (best is None or len(taken) > len(best)):
                    best = taken
            if best is not None:
                used.update(h.i for h in best)
                yield sorted(best, key=lambda h: h.radius)

    # ---- final fit of a collision track --------------------------------------------

    def _make(self, si_hits: list, tpc_hits: list, origin: str) -> Track | None:
        hits = sorted(si_hits + tpc_hits, key=lambda h: h.radius)
        if len(hits) < 4:
            return None
        cfg, geo = self.config, self.geo
        radii = [h.radius for h in hits]
        thetas = [h.theta for h in hits]
        rhos = [h.radius * math.sin(h.theta) for h in hits]
        phis = [h.phi for h in hits]
        d_th = [(h.radius * self._dtheta(h) / SQRT12) ** 2 for h in hits]
        d_ph = [(max(0.05, r) * self._dphi(h) / SQRT12) ** 2 for h, r in zip(hits, rhos)]
        phi0, d0, cov_phi = fit_phi(rhos, phis, HitNoise(d_ph))
        sides = [1 if abs(_wrap(p - phi0)) < math.pi / 2 else -1 for p in phis]
        (z0, lam0, c), chi2, cov, path = fit_plane(radii, thetas, HitNoise(d_th), geo.toroid.r_min, sides=sides)
        if cfg.scattering_in_errors:
            for _ in range(2):           # the scattering angles depend on the momentum found
                par = TrackParams(phi0, d0, z0, lam0, c)
                n_th, n_ph = self._scattering(par, radii, d_th, d_ph)
                (z0, lam0, c), chi2, cov, path = fit_plane(radii, thetas, n_th, geo.toroid.r_min,
                                                           start=(z0, lam0, c), sides=sides, iterations=3)
                phi0, d0, cov_phi = fit_phi(rhos, phis, n_ph)
        par = TrackParams(phi0, d0, z0, lam0, c)
        p = par.momentum(self.bl)
        return Track(par, silicon=[h.i for h in si_hits], tpc=[h.i for h in tpc_hits], chi2=chi2,
                     cov_plane=cov, cov_phi=cov_phi, p=p, pt=p * math.cos(lam0), charge=par.charge(),
                     origin=origin)

    def _scattering(self, par: TrackParams, radii, d_th, d_ph) -> tuple[HitNoise, HitNoise]:
        """Hit covariances with multiple scattering: a deflection at a layer of
        radius R_j moves every hit behind it by about (R_i - R_j) times the angle."""
        geo, cfg = self.geo, self.config
        p = min(1e4, par.momentum(self.bl))
        m = cfg.assumed_mass_gev
        beta = p / math.sqrt(p * p + m * m)
        cos_l = max(0.05, math.cos(par.lam0))
        layers = [(geo.beam_pipe.radius / cos_l, geo.beam_pipe.x_over_x0 / cos_l)]
        layers += [(l.radius, l.x_over_x0) for l in geo.silicon]
        t = geo.tpc
        per = t.n_rows / max(1, cfg.tpc_scatter_groups)
        for g in range(max(1, cfg.tpc_scatter_groups)):
            layers.append((t.row_radius(int((g + 0.5) * per)), per * t.x_over_x0_per_row))
        a = [[r - rj if r > rj + 1e-6 else 0.0 for rj, _ in layers] for r in radii]
        var = [(SCATTER_SCALE_GEV / (beta * p)) ** 2 * x0 for _, x0 in layers]
        return HitNoise(d_th, a, var), HitNoise(d_ph, a, var)

    # ---- cosmic rays ---------------------------------------------------------------

    def _cosmic_pass(self, tpc: list, si: list, used_t: set[int], used_s: set[int], tiles: set) -> list[Track]:
        cfg = self.config
        out = []
        tiles = set(tiles)
        outer = len(self.row_r) * 2 // 3
        free_t = [h for h in tpc if h.i not in used_t]
        tops = [h for h in free_t if h.y > 0 and h.layer >= outer]
        bottoms = [h for h in free_t if h.y < 0 and h.layer >= outer]
        tried = 0
        for a in tops:
            if a.i in used_t:
                continue
            for b in bottoms:
                if b.i in used_t or a.i in used_t:
                    continue
                tried += 1
                if tried > 4000:
                    return out
                got = self._cosmic_road(a, b, tpc, si, used_t, used_s, tiles)
                if got is None:
                    continue
                t_hits, s_hits = got
                used_t.update(h.i for h in t_hits)
                used_s.update(h.i for h in s_hits)
                out.append(Track(TrackParams(math.nan, math.nan, math.nan, math.nan, 0.0),
                                 silicon=[h.i for h in s_hits], tpc=[h.i for h in t_hits], origin="cosmic"))
                if not tiles:
                    return out                       # one cosmic for every lit tile at most
                break
        return out

    def _cosmic_road(self, a, b, tpc, si, used_t, used_s, tiles: set):
        cfg = self.config
        # a gently curved path: position = p0 + u t + w t^2, t the distance along a-b
        p0 = (a.x, a.y, a.z)
        length = math.dist(p0, (b.x, b.y, b.z))
        if length < 50.0:
            return None
        u = tuple((bb - aa) / length for aa, bb in zip(p0, (b.x, b.y, b.z)))
        w = (0.0, 0.0, 0.0)
        t_hits, s_hits = [], []
        for road in cfg.cosmic_road_cm:
            t_hits = [h for h in tpc if h.i not in used_t and _road_distance(h, p0, u, w) < road]
            s_hits = [h for h in si if h.i not in used_s and _road_distance(h, p0, u, w) < road]
            pts = t_hits + s_hits
            if len(pts) < cfg.cosmic_min_hits:
                return None
            p0, u, w = _fit_curve(pts, p0, u)
        above = sum(1 for h in t_hits if h.y > 0)
        below = len(t_hits) - above
        if len(t_hits) + len(s_hits) < cfg.cosmic_min_hits or min(above, below) < 8:
            return None
        # the path, carried straight up from its top, must meet a lit tile of the cap
        top = max(t_hits, key=lambda h: h.y)
        ux, uy, uz = _tangent(p0, u, w, top)
        if abs(uy) < 1e-3:
            return None
        k = (self.geo.cosmic_cap.y - top.y) / uy
        ch = self.geo.cap_channel(top.x + k * ux, top.z + k * uz)
        if ch is None:
            return None
        near = [(ch[0] + i, ch[1] + j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
        hit_tile = next((t for t in near if t in tiles), None)
        if hit_tile is None:
            return None
        tiles.discard(hit_tile)
        return t_hits, s_hits


def _tangent(p0, u, w, h) -> tuple[float, float, float]:
    """Direction of the fitted path at the point nearest to hit h."""
    t = sum((getattr(h, k) - p) * ui for k, p, ui in zip("xyz", p0, u))
    d = tuple(ui + 2 * wi * t for ui, wi in zip(u, w))
    n = math.sqrt(sum(v * v for v in d)) or 1.0
    return tuple(v / n for v in d)


def _road_distance(h, p0, u, w) -> float:
    d = (h.x - p0[0], h.y - p0[1], h.z - p0[2])
    t = sum(a * b for a, b in zip(d, u))
    q = tuple(p + ui * t + wi * t * t for p, ui, wi in zip(p0, u, w))
    return math.dist((h.x, h.y, h.z), q)


def _fit_curve(pts, p0, u):
    """Least squares of position against t (distance along u from p0):
    each coordinate = a + b t + c t^2."""
    ts = [sum((getattr(h, k) - p) * ui for k, p, ui in zip("xyz", p0, u)) for h in pts]
    n = len(ts)
    s1, s2, s3, s4 = sum(ts), sum(t * t for t in ts), sum(t ** 3 for t in ts), sum(t ** 4 for t in ts)
    mat = [[n, s1, s2], [s1, s2, s3], [s2, s3, s4]]
    coef = []
    for k in "xyz":
        vs = [getattr(h, k) for h in pts]
        rhs = [sum(vs), sum(v * t for v, t in zip(vs, ts)), sum(v * t * t for v, t in zip(vs, ts))]
        sol = solve(mat, rhs) or [sum(vs) / n, 0.0, 0.0]
        coef.append(sol)
    new_p0 = tuple(cf[0] for cf in coef)
    vel = tuple(cf[1] for cf in coef)
    norm = math.sqrt(sum(v * v for v in vel)) or 1.0
    new_u = tuple(v / norm for v in vel)
    new_w = tuple(cf[2] / norm ** 2 for cf in coef)
    return new_p0, new_u, new_w


def find_tracks(ev: Event, geo: Geometry, config: TrackingConfig = TrackingConfig()) -> list[Track]:
    return TrackFinder(geo, config).find(ev)
