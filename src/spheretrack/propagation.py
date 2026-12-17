"""Moving particles through the detector.

The field is an ideal toroid around the beam (see ``geometry.Toroid``), not
uniform, so charged particles are stepped numerically (fourth-order
Runge-Kutta, ``rk4_step``) and ``follow`` reports where they cross the
detector spheres and the beam-pipe tube. Neutral particles, and charged ones
where there is no field, go straight. Layers of material deflect charged
particles by a small random angle. The size of that angle is this project's
own choice: a Gaussian of width SCATTER_SCALE_GEV / (beta p) * sqrt(thickness
along the path, in radiation lengths), with a scale invented for this toy
world.

The helix helpers (``advance``, ``cylinder_crossings``, ``sphere_crossing``)
describe motion in a uniform field along z; with b = 0 they give straight
lines, which is what the detector simulation uses them for.

Units: cm, GeV, tesla. A particle of charge +-1 and momentum p in a field B
perpendicular to it curves with radius R = p / (0.003 B) cm.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

TWO_PI = 2.0 * math.pi
CURVATURE_PER_GEV = 0.003      # 1 / (R[cm] B[T]) for pT = 1 GeV, |q| = 1
SCATTER_SCALE_GEV = 0.021      # invented for this toy world


@dataclass
class State:
    """Where a particle is and where it goes."""

    x: float
    y: float
    z: float
    px: float
    py: float
    pz: float
    charge: int
    mass: float

    @property
    def pt(self) -> float:
        return math.hypot(self.px, self.py)

    @property
    def p(self) -> float:
        return math.sqrt(self.px ** 2 + self.py ** 2 + self.pz ** 2)

    @property
    def r(self) -> float:
        return math.hypot(self.x, self.y)

    def copy(self) -> "State":
        return State(self.x, self.y, self.z, self.px, self.py, self.pz, self.charge, self.mass)


def radius_of_curvature(pt: float, b: float) -> float:
    return math.inf if b == 0 else pt / (CURVATURE_PER_GEV * abs(b))


def advance(st: State, s: float, b: float) -> State:
    """The state after a transverse path length s in a uniform field b."""
    pt = st.pt
    if pt == 0:
        raise ValueError("no transverse motion")
    slope = st.pz / pt
    rad = radius_of_curvature(pt, b) if st.charge else math.inf
    phi = math.atan2(st.py, st.px)
    if math.isinf(rad):
        return State(st.x + s * math.cos(phi), st.y + s * math.sin(phi), st.z + s * slope,
                     st.px, st.py, st.pz, st.charge, st.mass)
    h = 1 if st.charge * b > 0 else -1
    cx = st.x + h * rad * math.sin(phi)
    cy = st.y - h * rad * math.cos(phi)
    phi_s = phi - h * s / rad
    return State(cx - h * rad * math.sin(phi_s), cy + h * rad * math.cos(phi_s), st.z + s * slope,
                 pt * math.cos(phi_s), pt * math.sin(phi_s), st.pz, st.charge, st.mass)


def cylinder_crossings(st: State, radius: float, b: float) -> list[float]:
    """Transverse path lengths s > 0 where the track meets |(x, y)| = radius.

    A circle meets the cylinder at most twice per turn; only the first turn
    counts (a curling track stops being followed after half a turn).
    """
    pt = st.pt
    if pt == 0:
        return []
    rad = radius_of_curvature(pt, b) if st.charge else math.inf
    phi = math.atan2(st.py, st.px)
    if math.isinf(rad):
        c, s_ = math.cos(phi), math.sin(phi)
        bq = st.x * c + st.y * s_
        delta = bq * bq - (st.x ** 2 + st.y ** 2 - radius * radius)
        if delta < 0:
            return []
        root = math.sqrt(delta)
        return sorted(s for s in (-bq - root, -bq + root) if s > 1e-9)
    h = 1 if st.charge * b > 0 else -1
    cx = st.x + h * rad * math.sin(phi)
    cy = st.y - h * rad * math.cos(phi)
    d = math.hypot(cx, cy)
    if d == 0 or radius > d + rad or radius < abs(d - rad):
        return []
    a = (radius * radius - rad * rad + d * d) / (2.0 * d)
    hl = math.sqrt(max(0.0, radius * radius - a * a))
    ux, uy = cx / d, cy / d
    r0x, r0y = st.x - cx, st.y - cy
    out = []
    for sign in (1.0, -1.0):
        qx = a * ux - sign * hl * uy
        qy = a * uy + sign * hl * ux
        vx, vy = qx - cx, qy - cy
        delta = math.atan2(r0x * vy - r0y * vx, r0x * vx + r0y * vy)
        turn = (-h * delta) % TWO_PI
        if 1e-12 < turn < math.pi:
            out.append(turn * rad)
    return sorted(out)


def sphere_crossing(st: State, radius: float, b: float, s_limit: float = 1e4) -> float | None:
    """Transverse path length s > 0 to where the track first reaches the
    sphere |(x, y, z)| = radius, or None if it does not within s_limit.

    Marches along the track in steps that can never jump over the sphere:
    in a transverse step ds the point moves at most ds * p / pT in space, so
    stepping by (radius - distance) * pT / p always stays on the near side.
    """
    pt = st.pt
    if pt == 0:
        return None
    speed = st.p / pt
    s = 0.0
    at = st
    for _ in range(200):
        gap = radius - math.sqrt(at.x * at.x + at.y * at.y + at.z * at.z)
        if gap < 1e-7:
            return s if s > 1e-9 else None
        s += gap / speed
        if s > s_limit:
            return None
        at = advance(st, s, b)
    return None


def plane_crossing(st: State, z_plane: float) -> float | None:
    """Transverse path length to reach z = z_plane, or None if moving away."""
    pt = st.pt
    if pt == 0 or st.pz == 0:
        return None
    s = (z_plane - st.z) * pt / st.pz
    return s if s > 1e-9 else None


def scatter(st: State, x_over_x0: float, rng: random.Random, scale_gev: float = SCATTER_SCALE_GEV,
            path_cos: float | None = None) -> None:
    """Deflect a charged particle crossing a thin layer, keeping |p|.

    ``path_cos``: cosine between the direction and the layer's normal (the
    path through the layer is thickness / path_cos); by default the layer is
    a tube along z, whose normal is transverse."""
    if st.charge == 0 or x_over_x0 <= 0:
        return
    p = st.p
    beta = p / math.sqrt(p * p + st.mass * st.mass)
    cos_in = max(1e-6, st.pt / p if path_cos is None else abs(path_cos))
    theta0 = scale_gev / (beta * p) * math.sqrt(x_over_x0 / cos_in)
    ux, uy, uz = st.px / p, st.py / p, st.pz / p
    # two unit vectors perpendicular to the direction
    ax, ay, az = (0.0, 0.0, 1.0) if abs(uz) < 0.9 else (1.0, 0.0, 0.0)
    e1 = (uy * az - uz * ay, uz * ax - ux * az, ux * ay - uy * ax)
    n1 = math.sqrt(sum(c * c for c in e1))
    e1 = tuple(c / n1 for c in e1)
    e2 = (uy * e1[2] - uz * e1[1], uz * e1[0] - ux * e1[2], ux * e1[1] - uy * e1[0])
    t1, t2 = rng.gauss(0.0, theta0), rng.gauss(0.0, theta0)
    nx, ny, nz = ux + t1 * e1[0] + t2 * e2[0], uy + t1 * e1[1] + t2 * e2[1], uz + t1 * e1[2] + t2 * e2[2]
    norm = math.sqrt(nx * nx + ny * ny + nz * nz)
    st.px, st.py, st.pz = p * nx / norm, p * ny / norm, p * nz / norm


# ---- general fields: numerical stepping -------------------------------------------

def _derivs(x, y, z, ux, uy, uz, k, field):
    """d(position)/ds and d(direction)/ds for path length s; k = 0.003 q / p."""
    bx, by, bz = field(x, y, z)
    return ux, uy, uz, k * (uy * bz - uz * by), k * (uz * bx - ux * bz), k * (ux * by - uy * bx)


def rk4_step(st: State, h: float, field) -> State:
    """Move a particle by a path length h (cm, in space) through a field given
    as a function (x, y, z) -> (Bx, By, Bz) in tesla. |p| is kept."""
    p = st.p
    k = CURVATURE_PER_GEV * st.charge / p
    y0 = (st.x, st.y, st.z, st.px / p, st.py / p, st.pz / p)
    k1 = _derivs(*y0, k, field)
    y1 = tuple(a + 0.5 * h * d for a, d in zip(y0, k1))
    k2 = _derivs(*y1, k, field)
    y2 = tuple(a + 0.5 * h * d for a, d in zip(y0, k2))
    k3 = _derivs(*y2, k, field)
    y3 = tuple(a + h * d for a, d in zip(y0, k3))
    k4 = _derivs(*y3, k, field)
    x, yy, z, ux, uy, uz = (a + h / 6.0 * (d1 + 2 * d2 + 2 * d3 + d4)
                            for a, d1, d2, d3, d4 in zip(y0, k1, k2, k3, k4))
    n = math.sqrt(ux * ux + uy * uy + uz * uz)
    return State(x, yy, z, p * ux / n, p * uy / n, p * uz / n, st.charge, st.mass)


def follow(st: State, field, strength, surfaces, on_cross, *, outward_only: bool = True,
           max_path: float = 800.0, r_stop: float = math.inf, step_max: float = 2.0) -> None:
    """Step a particle through a field and report every surface it crosses.

    ``surfaces``: (kind, shape, radius, index) with shape "sphere" (centred on
    the origin) or "tube" (around the z axis). At each crossing the particle is
    placed exactly on the surface and ``on_cross(kind, index, state)`` is
    called; it may change the state (multiple scattering) and returns False
    to stop. Stepping ends when the particle turns back inwards (if
    ``outward_only``), passes ``r_stop`` or has travelled ``max_path``.
    """
    def level(s, shape, radius):
        if shape == "sphere":
            return math.sqrt(s.x * s.x + s.y * s.y + s.z * s.z) - radius
        return math.hypot(s.x, s.y) - radius

    travelled = 0.0
    while travelled < max_path:
        b = strength(st.x, st.y, st.z) if st.charge else 0.0
        h = step_max
        if b > 0.0:
            h = min(step_max, max(0.01, 0.05 * st.p / (CURVATURE_PER_GEV * b)))
        elif st.charge:
            # a straight step must not run into the field unnoticed
            while h > 0.01:
                e = advance_straight(st, h)
                if strength(e.x, e.y, e.z) == 0.0:
                    break
                h *= 0.5
        new = rk4_step(st, h, field) if b > 0.0 else advance_straight(st, h)
        first, frac = None, 2.0
        for surf in surfaces:
            f0 = level(st, surf[1], surf[2])
            f1 = level(new, surf[1], surf[2])
            if f0 * f1 < 0 and abs(f0) > 1e-9:
                t = f0 / (f0 - f1)
                if t < frac:
                    first, frac = surf, t
        if first is None:
            st = new
            travelled += h
        else:
            p = st.p
            mx = st.px + frac * (new.px - st.px)
            my = st.py + frac * (new.py - st.py)
            mz = st.pz + frac * (new.pz - st.pz)
            n = math.sqrt(mx * mx + my * my + mz * mz)
            at = State(st.x + frac * (new.x - st.x), st.y + frac * (new.y - st.y), st.z + frac * (new.z - st.z),
                       p * mx / n, p * my / n, p * mz / n, st.charge, st.mass)
            # land exactly on the surface
            r_now = level(at, first[1], 0.0)
            if r_now > 0:
                scale = first[2] / r_now
                if first[1] == "sphere":
                    at.x, at.y, at.z = at.x * scale, at.y * scale, at.z * scale
                else:
                    at.x, at.y = at.x * scale, at.y * scale
            travelled += frac * h
            st = at
            if on_cross(first[0], first[3], st) is False:
                return
        r3 = math.sqrt(st.x * st.x + st.y * st.y + st.z * st.z)
        if r3 > r_stop:
            return
        if outward_only and st.x * st.px + st.y * st.py + st.z * st.pz < 0:
            return


def advance_straight(st: State, h: float) -> State:
    """Move by a path length h (in space) along a straight line."""
    p = st.p
    return State(st.x + h * st.px / p, st.y + h * st.py / p, st.z + h * st.pz / p,
                 st.px, st.py, st.pz, st.charge, st.mass)
