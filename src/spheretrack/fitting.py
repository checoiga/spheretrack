"""Track model and fits for the toroidal field.

In an ideal toroidal field (field lines are circles around the beam) a
charged particle from the beam line stays in its plane of constant phi and
bends only in theta. So a track splits into two independent pictures:

- seen from along the beam it is a straight line: direction ``phi0`` and
  ``d0``, its signed distance from the beam (positive when the beam lies to
  the right of the direction of motion);
- in its own plane, with rho the distance from the beam and z along it, it
  leaves the beam line at ``z0`` with dip angle ``lam0`` (0 = perpendicular
  to the beam), goes straight while rho < r_min (no field there), then bends
  as d(lam)/ds = c / rho, s the path length in the plane. With the field
  B = B_ref r_ref / rho, ``c`` = 0.003 q B_ref r_ref / p: its sign is the
  charge and its size gives the momentum.

Every hit sits on a known sphere of radius R and measures two angles: theta
(the bending direction) and phi. Residuals are distances on the sphere:
R (theta - theta_model) and rho (phi - phi_model).

Hit errors can include multiple scattering: a deflection at one layer moves
every hit behind it, so the hits share a covariance (``HitNoise``), handled
without inverting a large matrix.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .propagation import CURVATURE_PER_GEV

TWO_PI = 2.0 * math.pi


# ---- small linear algebra -----------------------------------------------------------

def invert(mat: list[list[float]]) -> list[list[float]] | None:
    """Inverse of a small square matrix (elimination with pivoting)."""
    n = len(mat)
    m = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(mat)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-300:
            return None
        m[col], m[piv] = m[piv], m[col]
        f = m[col][col]
        m[col] = [v / f for v in m[col]]
        for r in range(n):
            if r != col and m[r][col] != 0.0:
                g = m[r][col]
                m[r] = [a - g * b for a, b in zip(m[r], m[col])]
    return [row[n:] for row in m]


def solve(a: list[list[float]], b: list[float]) -> list[float] | None:
    inv = invert(a)
    if inv is None:
        return None
    return [sum(inv[i][j] * b[j] for j in range(len(b))) for i in range(len(b))]


class HitNoise:
    """Covariance of the hit residuals: independent measurement errors plus
    deflections at thin scattering layers, shared by every hit beyond them.

        V = D + A T A^T,  D = diag(measurement variances),
        A[i][j] = lever arm of hit i behind layer j (0 if in front),
        T = diag(variance of the deflection angle at layer j).

    Products u^T V^-1 v use the Woodbury identity, so only an m x m matrix
    (m = number of layers) is ever inverted.
    """

    def __init__(self, d: list[float], a: list[list[float]] | None = None, t: list[float] | None = None):
        self.d = d
        a = a or [[] for _ in d]
        t = t or []
        keep = [j for j, v in enumerate(t) if v > 0 and any(row[j] for row in a)]
        self.m = len(keep)
        self.b = [[row[j] / di for j in keep] for row, di in zip(a, d)]          # D^-1 A
        if self.m:
            mat = [[sum(a[i][jj] * self.b[i][kk] for i in range(len(d)))
                    for kk in range(self.m)] for jj in keep]
            for k, j in enumerate(keep):
                mat[k][k] += 1.0 / t[j]
            self.minv = invert(mat)
            if self.minv is None:
                self.m = 0

    def project(self, u: list[float]):
        """Prepare a vector for ``dot`` (computes A^T D^-1 u once)."""
        if not self.m:
            return (u, None)
        n = len(u)
        return (u, [sum(u[i] * self.b[i][k] for i in range(n)) for k in range(self.m)])

    def dot(self, u, v) -> float:
        """u^T V^-1 v for plain lists or vectors from ``project``."""
        pu = u if isinstance(u, tuple) else self.project(u)
        pv = v if isinstance(v, tuple) else self.project(v)
        out = sum(x * y / di for x, y, di in zip(pu[0], pv[0], self.d))
        if not self.m:
            return out
        bu, bv = pu[1], pv[1]
        mi = self.minv
        return out - sum(bu[j] * sum(mi[j][k] * bv[k] for k in range(self.m)) for j in range(self.m))


# ---- the track model ------------------------------------------------------------

@dataclass
class TrackParams:
    phi0: float
    d0: float
    z0: float
    lam0: float
    c: float

    def momentum(self, b_ref_r_ref: float) -> float:
        """|p| in GeV (infinite for a straight track)."""
        return math.inf if self.c == 0 else CURVATURE_PER_GEV * b_ref_r_ref / abs(self.c)

    def charge(self) -> int:
        return 0 if self.c == 0 else (1 if self.c > 0 else -1)

    def phi_at(self, rho: float) -> float:
        """Azimuth of the track where it is rho away from the beam."""
        if rho <= abs(self.d0):
            return self.phi0
        return self.phi0 + math.asin(self.d0 / rho)


def plane_path(z0: float, lam0: float, c: float, radii: list[float], r_min: float,
               ds_max: float = 3.0) -> list[tuple[float, float, float] | None]:
    """Where the track meets each sphere (radii in increasing order), as
    (theta, rho, path length), or None where it never gets there."""
    out: list = [None] * len(radii)
    rho, z, lam, s = 0.0, z0, lam0, 0.0
    r_prev = abs(z0)
    j = 0
    while j < len(radii) and radii[j] <= r_prev:
        j += 1                                       # spheres the start point lies beyond
    for _ in range(4000):
        if j >= len(radii):
            break
        k1 = c / rho if rho >= r_min else 0.0
        ds = ds_max if k1 == 0.0 else min(ds_max, max(0.02, 0.08 / abs(k1)))
        if rho < r_min and math.cos(lam) > 1e-9:
            ds = min(ds, (r_min - rho) / math.cos(lam) + 1e-9)     # stop where the field starts
        rho_mid = rho + 0.5 * ds * math.cos(lam)
        lam_mid = lam + 0.5 * ds * k1
        k2 = c / rho_mid if rho_mid >= r_min else 0.0
        rho_new = rho + ds * math.cos(lam_mid)
        z_new = z + ds * math.sin(lam_mid)
        lam_new = lam + ds * k2
        r_new = math.hypot(rho_new, z_new)
        while j < len(radii) and r_prev < radii[j] <= r_new:
            t = (radii[j] - r_prev) / (r_new - r_prev)
            rr = abs(rho + t * (rho_new - rho))
            zz = z + t * (z_new - z)
            out[j] = (math.atan2(rr, zz), rr, s + t * ds)
            j += 1
        if r_new < r_prev:
            break                                    # turned back inwards
        if rho_new < 0.0:
            # crossed the beam axis (no field there): carry on on the other
            # side, seen in the mirrored half-plane
            rho_new, lam_new = -rho_new, math.pi - lam_new
        rho, z, lam, s, r_prev = rho_new, z_new, lam_new, s + ds, r_new
    return out


@dataclass
class Fit:
    params: TrackParams
    chi2: float
    cov_plane: list[list[float]] | None      # (z0, lam0, c)
    cov_phi: list[list[float]] | None        # (phi0, d0)
    path: list[float]                         # path length in the plane at each hit


def _wrap(a: float) -> float:
    return (a + math.pi) % TWO_PI - math.pi


def fit_phi(rhos, phis, noise: HitNoise, prior_d0: float | None = None):
    """Straight line seen along the beam: phi = phi0 + d0 / rho (small d0).
    A forward track can cross the beam axis and go on along the same line on
    the other side (phi0 + pi); there d0 counts with the opposite sign.
    Residuals are in cm along phi. Returns (phi0, d0, cov)."""
    # reference direction from the innermost hits (folded so both sides agree)
    order = sorted(range(len(rhos)), key=lambda i: rhos[i])
    ref = phis[order[0]]
    sides = [1.0 if abs(_wrap(p - ref)) < math.pi / 2 else -1.0 for p in phis]
    ref = math.atan2(sum(math.sin(p if sd > 0 else p + math.pi) for p, sd in zip(phis, sides)),
                     sum(math.cos(p if sd > 0 else p + math.pi) for p, sd in zip(phis, sides)))
    sides = [1.0 if abs(_wrap(p - ref)) < math.pi / 2 else -1.0 for p in phis]
    y = [r * _wrap(p - ref - (0.0 if sd > 0 else math.pi)) for r, p, sd in zip(rhos, phis, sides)]
    cols = (list(rhos), sides)
    pc = [noise.project(col) for col in cols]
    py = noise.project(y)
    a = [[noise.dot(pc[i], pc[j]) for j in range(2)] for i in range(2)]
    b = [noise.dot(pc[i], py) for i in range(2)]
    if prior_d0 is not None:
        a[1][1] += 1.0 / prior_d0 ** 2
    cov = invert(a)
    if cov is None:
        return ref, 0.0, None
    sol = [sum(cov[i][j] * b[j] for j in range(2)) for i in range(2)]
    return _wrap(ref + sol[0]), sol[1], cov


def _direction(radii, thetas, i, j):
    dr = radii[j] * math.sin(thetas[j]) - radii[i] * math.sin(thetas[i])
    dz = radii[j] * math.cos(thetas[j]) - radii[i] * math.cos(thetas[i])
    return math.atan2(dz, dr)


def start_candidates(radii, thetas, r_min: float, wide: bool = False) -> list[tuple[float, float, float]]:
    """Rough (z0, lam0, c) guesses from the hits: the dip angle near the inner
    hits, the change of sin(lam) against ln(rho) further out, and a few
    curvatures around it (the best one is kept by the fit)."""
    n = len(radii)
    rho = [max(r_min, r * math.sin(t)) for r, t in zip(radii, thetas)]
    if n >= 4:
        h = n // 2
        l_in, l_out = _direction(radii, thetas, 0, h - 1), _direction(radii, thetas, h, n - 1)
        r_in = math.sqrt(rho[0] * rho[h - 1])
        r_out = math.sqrt(rho[h] * rho[n - 1])
        c_est = (math.sin(l_out) - math.sin(l_in)) / max(1e-6, math.log(r_out / r_in))
    elif n >= 2:
        l_in, r_in, c_est = _direction(radii, thetas, 0, n - 1), rho[0], 0.0
    else:
        l_in, r_in, c_est = math.pi / 2 - thetas[0], rho[0], 0.0
    out = []
    # local directions between hits a few apart: sin(lam) = S + c ln(rho / r_min)
    pts = [(r * math.sin(t), r * math.cos(t)) for r, t in zip(radii, thetas)]
    gap = max(1, n // 6)
    xs, ys, ws = [], [], []
    for i in range(n - gap):
        (r1, z1), (r2, z2) = pts[i], pts[i + gap]
        d = math.hypot(r2 - r1, z2 - z1)
        if d <= 0 or r1 + r2 <= 2 * r_min:
            continue
        xs.append(math.log(max(r_min, 0.5 * (r1 + r2)) / r_min))
        ys.append((z2 - z1) / d)
        ws.append(d * d)
    if len(xs) >= 2 and not wide:
        sw = sum(ws)
        mx = sum(w * x for w, x in zip(ws, xs)) / sw
        my = sum(w * y for w, y in zip(ws, ys)) / sw
        sxx = sum(w * (x - mx) ** 2 for w, x in zip(ws, xs))
        if sxx > 0:
            c_lin = sum(w * (x - mx) * (y - my) for w, x, y in zip(ws, xs, ys)) / sxx
            s0 = max(-0.999, min(0.999, my - c_lin * mx))
            lam0 = math.asin(s0)
            model = plane_path(0.0, lam0, c_lin, list(radii), r_min)
            shifts = sorted(r * math.cos(t) - r * math.cos(m[0]) for r, t, m in zip(radii, thetas, model) if m)
            z0 = shifts[len(shifts) // 2] if shifts else 0.0
            out.append((z0, lam0, c_lin))
    grid = [0.0] + [sg * v for v in (0.005, 0.01, 0.02, 0.04, 0.07, 0.11, 0.16, 0.23, 0.32) for sg in (1, -1)]
    for c in ([c_est, 0.5 * c_est, 1.5 * c_est] if not wide else grid):
        s_in = math.sin(l_in) - c * math.log(max(1.0, r_in / r_min))
        lam0 = math.asin(max(-0.999, min(0.999, s_in)))
        model = plane_path(0.0, lam0, c, list(radii), r_min)
        shifts = sorted(r * math.cos(t) - r * math.cos(m[0]) for r, t, m in zip(radii, thetas, model) if m)
        z0 = shifts[len(shifts) // 2] if shifts else 0.0
        out.append((z0, lam0, c))
    return out


def first_side(sides) -> int:
    """Number of hits before the track first crosses the beam axis."""
    if not sides:
        return 0
    for i, sd in enumerate(sides):
        if sd != sides[0]:
            return i
    return len(sides)


def fit_plane(radii, thetas, noise: HitNoise, r_min: float, start=None, prior_z0: float | None = None,
              iterations: int = 8, sides=None):
    """Fit (z0, lam0, c) to the theta of hits on spheres of given radii
    (sorted). Residuals are R (theta - model) in cm. Returns
    ((z0, lam0, c), chi2, cov, path lengths)."""
    big = 50.0

    def resid(q):
        path = plane_path(q[0], q[1], q[2], radii, r_min)
        res = [R * (t - pt[0]) if pt is not None else big for R, t, pt in zip(radii, thetas, path)]
        return res, path

    def chi2_of(res, q):
        v = noise.dot(res, res)
        if prior_z0 is not None:
            v += (q[0] / prior_z0) ** 2
        return v

    k = first_side(sides) if sides else len(radii)
    k = max(k, min(3, len(radii)))
    def rank(cands):
        out = []
        for cand in cands:
            rc, pc_ = resid(cand)
            out.append((chi2_of(rc, cand), list(cand), rc, pc_))
        return sorted(out, key=lambda t: t[0])

    good = 4.0 * max(1, len(radii))                 # a chi-square that needs no second look
    if start is not None:
        return _descend(rank([start])[0], resid, chi2_of, noise, prior_z0, iterations)
    ranked = rank(start_candidates(radii[:k], thetas[:k], r_min))
    best = _descend(ranked[0], resid, chi2_of, noise, prior_z0, iterations)
    if best[1] < good:
        return best
    # a poor fit: try a grid of curvatures as well
    for cand in rank(start_candidates(radii[:k], thetas[:k], r_min, wide=True))[:2]:
        other = _descend(cand, resid, chi2_of, noise, prior_z0, iterations)
        if other[1] < best[1]:
            best = other
    return best


def _descend(first, resid, chi2_of, noise, prior_z0, iterations):
    """Damped Gauss-Newton steps (each step must lower the chi-square)."""
    chi, par, r0, path = first
    steps = (1e-3, 1e-5, 1e-5)
    cov = None
    lam_damp = 1e-3
    for _ in range(iterations):
        cols = []
        for j, st in enumerate(steps):
            q = list(par)
            q[j] += st
            rj, _ = resid(q)
            cols.append([(a - b) / st for a, b in zip(rj, r0)])
        pc = [noise.project(col) for col in cols]
        pr = noise.project(r0)
        jtj = [[noise.dot(pc[i], pc[j]) for j in range(3)] for i in range(3)]
        jtr = [-noise.dot(pc[i], pr) for i in range(3)]
        if prior_z0 is not None:
            jtj[0][0] += 1.0 / prior_z0 ** 2
            jtr[0] -= par[0] / prior_z0 ** 2
        cov = invert(jtj)
        improved, done = False, False
        for _ in range(6):
            damped = [[jtj[i][j] * (1.0 + lam_damp if i == j else 1.0) for j in range(3)] for i in range(3)]
            delta = solve(damped, jtr)
            if delta is None:
                break
            q = [a + d for a, d in zip(par, delta)]
            rq, pq = resid(q)
            cq = chi2_of(rq, q)
            if cq <= chi:
                par, r0, path, done = q, rq, pq, abs(chi - cq) < 1e-6 * max(1.0, chi)
                chi = cq
                lam_damp = max(1e-6, lam_damp / 10)
                improved = True
                break
            lam_damp *= 10
        if not improved or done:
            break
    return tuple(par), chi, cov, [pt[2] if pt is not None else math.nan for pt in path]


def params_from_state(x, y, z, px, py, pz, charge: int, b_ref_r_ref: float) -> TrackParams:
    """The exact parameters of a particle made at (x, y, z) (for comparisons)."""
    pt = math.hypot(px, py)
    p = math.sqrt(pt * pt + pz * pz)
    phi0 = math.atan2(py, px)
    d0 = -x * math.sin(phi0) + y * math.cos(phi0)
    c = CURVATURE_PER_GEV * charge * b_ref_r_ref / p if charge else 0.0
    return TrackParams(phi0, d0, z, math.atan2(pz, pt), c)
