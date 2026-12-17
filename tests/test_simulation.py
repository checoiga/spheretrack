import math
import random
from statistics import pstdev

import pytest

from spheretrack import geometry, run
from spheretrack.cosmics import CosmicConfig, add_cosmics, draw_direction, draw_momentum
from spheretrack.generator import Particle, Truth
from spheretrack.geometry import Geometry, SiliconLayer, Tpc
from spheretrack.propagation import (State, advance, cylinder_crossings, follow, plane_crossing,
                                     radius_of_curvature, rk4_step, scatter)
from spheretrack.simulation import MIP_GEV, SimConfig, Simulator


def perfect_geometry() -> Geometry:
    g = Geometry()
    layers = tuple(SiliconLayer(**{**l.__dict__, "efficiency": 1.0, "x_over_x0": 0.0}) for l in g.silicon)
    tpc = Tpc(**{**g.tpc.__dict__, "efficiency": 1.0, "x_over_x0_per_row": 0.0})
    pipe = geometry.BeamPipe(g.beam_pipe.radius, 0.0)
    return Geometry(**{**g.__dict__, "silicon": layers, "tpc": tpc, "beam_pipe": pipe})


QUIET = SimConfig(silicon_noise_per_crossing=0.0, tpc_noise_per_crossing=0.0, trigger="none")


def particle(px, py, pz, charge=1, mass=0.14, pid=0, collision=0, at=(0.0, 0.0, 0.0), name="arcon"):
    return Particle(pid, collision, name, charge, mass, px, py, pz, *at)


# ---- propagation ------------------------------------------------------------------

def test_helix_radius_and_direction():
    assert radius_of_curvature(1.0, 0.5) == pytest.approx(666.67, rel=1e-4)
    st = State(0, 0, 0, 0.5, 0.0, 0.2, 1, 0.14)
    s = cylinder_crossings(st, 100.0, 0.5)[0]
    at = advance(st, s, 0.5)
    rad = radius_of_curvature(0.5, 0.5)
    assert at.r == pytest.approx(100.0)
    assert 100.0 == pytest.approx(2 * rad * math.sin(s / (2 * rad)))     # chord of the circle
    assert at.z == pytest.approx(s * 0.2 / 0.5)
    assert at.y < 0                                                    # + charge bends clockwise
    neg = advance(State(0, 0, 0, 0.5, 0.0, 0.2, -1, 0.14), s, 0.5)
    assert neg.y == pytest.approx(-at.y)
    assert at.pt == pytest.approx(0.5)                                 # |pT| kept


def test_straight_lines_and_planes():
    st = State(1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0, 0.0)
    assert cylinder_crossings(st, 10.0, 0.5) == pytest.approx([math.sqrt(99.0)])
    through = State(0.0, 50.0, 0.0, 0.0, -1.0, 0.0, 0, 0.0)            # from outside, straight down
    assert cylinder_crossings(through, 10.0, 0.0) == pytest.approx([40.0, 60.0])
    assert plane_crossing(State(0, 0, 0, 1.0, 0.0, 1.0, 1, 0.1), 50.0) == pytest.approx(50.0)
    assert plane_crossing(State(0, 0, 0, 1.0, 0.0, 1.0, 1, 0.1), -50.0) is None


def test_scattering_keeps_momentum_and_falls_with_it():
    rng = random.Random(1)

    def spread(p):
        angles = []
        for _ in range(3000):
            st = State(0, 0, 0, p, 0.0, 0.0, 1, 0.14)
            scatter(st, 0.01, rng)
            assert st.p == pytest.approx(p)
            angles.append(math.atan2(st.py, st.px))
        return pstdev(angles)

    assert spread(0.5) == pytest.approx(5 * spread(2.5), rel=0.15)


def test_stepping_in_a_uniform_field_matches_the_helix():
    st = State(0, 0, 0, 0.5, 0.0, 0.2, 1, 0.14)
    s = cylinder_crossings(st, 50.0, 0.5)[0]
    exact = advance(st, s, 0.5)
    path = s * st.p / st.pt
    stepped = st
    for _ in range(200):
        stepped = rk4_step(stepped, path / 200, lambda x, y, z: (0.0, 0.0, 0.5))
    assert (stepped.x, stepped.y, stepped.z) == pytest.approx((exact.x, exact.y, exact.z), abs=1e-4)
    assert stepped.p == pytest.approx(st.p)


def test_toroidal_field_keeps_phi_and_bends_by_charge():
    geo = perfect_geometry()
    t = geo.toroid
    assert geo.field_at(0.0, 20.0, 0.0) == pytest.approx(t.b_ref_t)
    assert geo.field_at(0.0, 40.0, 30.0) == pytest.approx(t.b_ref_t / 2)       # falls as 1 / rho
    assert geo.field_at(1.0, 0.0, 0.0) == 0.0                                   # none along the beam
    assert t.vector(10.0, 0.0, 0.0)[1] > 0 and t.vector(0.0, 10.0, 0.0)[0] < 0  # around the beam
    sim = Simulator(geo, QUIET, seed=1)
    thetas = {}
    for q in (1, -1):
        ev = sim.simulate(Truth([], [particle(0.8, 0.6, 0.2, charge=q)]))     # p about 1 GeV
        phis = {round(math.atan2(h.y, h.x) / (2 * math.pi / geo.tpc.n_phi)) for h in ev.tpc}
        assert len(ev.tpc) == geo.tpc.n_rows and len(phis) <= 2             # stays at its phi
        outer = max(ev.tpc, key=lambda h: h.channel[0])
        thetas[q] = math.atan2(math.hypot(outer.x, outer.y), outer.z)
    straight = math.atan2(1.0, 0.2)
    assert thetas[1] < straight - 0.05 < straight + 0.05 < thetas[-1]          # + towards +z, - away


def test_stiff_central_track_hits_every_layer_and_row():
    geo = perfect_geometry()
    sim = Simulator(geo, QUIET, seed=1)
    ev = sim.simulate(Truth([], [particle(50.0, 10.0, 3.0)]))
    assert len(ev.silicon) == len(geo.silicon)
    assert len(ev.tpc) == geo.tpc.n_rows
    assert all(lab == [0] for lab in ev.silicon_labels + ev.tpc_labels)
    # a 50 GeV track is nearly straight: every hit within a cell of the line
    ux, uy, uz = (v / math.sqrt(50 ** 2 + 10 ** 2 + 3 ** 2) for v in (50.0, 10.0, 3.0))
    for hit in ev.silicon:
        layer = geo.silicon[hit.channel[0]]
        assert math.dist((hit.x, hit.y, hit.z), (layer.radius * ux, layer.radius * uy, layer.radius * uz)) \
            < math.hypot(layer.pitch_rphi, layer.pitch_theta)
    assert sum(ev.calorimeter_truth.values()) == pytest.approx(MIP_GEV)


def test_soft_track_turns_back_before_the_outer_rows():
    geo = perfect_geometry()
    ev = Simulator(geo, QUIET, seed=2).simulate(Truth([], [particle(0.2, 0.0, 0.0)]))
    # sin(lam) grows as c ln(rho / r_min) until it reaches 1, at rho = r_min exp(1 / c)
    c = 0.003 * geo.toroid.b_ref_t * geo.toroid.r_ref / 0.2
    reach = geo.toroid.r_min * math.exp(1.0 / c)
    rhos = [math.hypot(h.x, h.y) for h in ev.tpc]
    assert rhos and max(rhos) < reach + 1.0
    # it then runs along the beam (towards +z, being positive) through the outer spheres
    outer = max(ev.tpc, key=lambda h: h.channel[0])
    assert outer.z > 0.5 * geo.tpc.r_outer


def test_glow_and_dark_neutrals():
    geo = perfect_geometry()
    sim = Simulator(geo, QUIET, seed=3)
    glow = particle(10.0, 0.0, 2.0, charge=0, mass=0.0, name="glint")
    dark = particle(10.0, 0.0, 2.0, charge=0, mass=0.94, pid=1, name="noctis")
    ev = sim.simulate(Truth([], [glow, dark]))
    assert not ev.silicon and not ev.tpc
    (tower, e_true), = ev.calorimeter_truth.items()
    assert e_true == pytest.approx(glow.energy)
    eta, phi = geo.calo_center(tower)
    assert abs(phi) < 2 * math.pi / geo.calorimeter.n_phi
    assert ev.calorimeter[tower] == pytest.approx(glow.energy, rel=0.15)


def test_only_the_beam_hole_lets_particles_through_unseen():
    geo = perfect_geometry()
    sim = Simulator(geo, QUIET, seed=4)
    along = particle(0.05, 0.0, 30.0, pid=0)          # eta about 7: stays in the beam hole
    ev = sim.simulate(Truth([], [along]))
    assert not ev.silicon and not ev.tpc and not ev.calorimeter_truth
    forward = particle(0.0, -0.3, 3.0, charge=-1, pid=1)   # eta about 3: still seen
    ev = sim.simulate(Truth([], [forward]))
    assert len(ev.tpc) >= 20 and sum(ev.calorimeter_truth.values()) > 0


def test_tracker_trigger():
    geo = perfect_geometry()
    central = [particle(1.0, 0.2 * i, 0.1, pid=i) for i in range(1, 4)]
    cfg = SimConfig(trigger="tracker", silicon_noise_per_crossing=0, tpc_noise_per_crossing=0)
    assert Simulator(geo, cfg, seed=5).simulate(Truth([], central)).triggered
    assert not Simulator(geo, cfg, seed=5).simulate(Truth([], central[:2])).triggered
    with pytest.raises(ValueError):
        Simulator(geo, SimConfig(trigger="sideways"))


def test_dead_channels_never_fire():
    geo = perfect_geometry()
    dead = geometry.draw_dead_channels(geo, 0.3, seed=1)
    sim = Simulator(geo, QUIET, dead=dead, seed=6)
    rng = random.Random(7)
    parts = [particle(rng.uniform(0.5, 3), rng.uniform(-3, 3), rng.uniform(-1, 1), pid=i) for i in range(60)]
    ev = sim.simulate(Truth([], parts))
    assert ev.silicon and ev.tpc
    assert not any(dead.is_dead("silicon", h.channel) for h in ev.silicon)
    assert not any(dead.is_dead("tpc", h.channel) for h in ev.tpc)
    full = Simulator(geo, QUIET, seed=6).simulate(Truth([], parts))
    assert len(ev.tpc) < 0.85 * len(full.tpc)


def test_cosmic_crosses_both_sides_and_lights_the_cap():
    geo = perfect_geometry()
    cos = particle(0.0, -20.0, 1.0, charge=1, mass=0.11, collision=-1, at=(5.0, geo.cosmic_cap.y, 10.0),
                   name="skyron")
    ev = Simulator(geo, QUIET, seed=8).simulate(Truth([], [cos]))
    ys = [h.y for h in ev.tpc]
    assert sum(y > 0 for y in ys) == geo.tpc.n_rows and sum(y < 0 for y in ys) == geo.tpc.n_rows
    assert len(ev.cap) == 1
    assert sum(ev.calorimeter_truth.values()) == pytest.approx(2 * MIP_GEV)


def test_cosmic_draws():
    rng = random.Random(9)
    c = CosmicConfig(max_zenith_deg=90.0)
    cos_z = [-draw_direction(rng, c)[1] for _ in range(20000)]
    assert sum(cos_z) / len(cos_z) == pytest.approx(0.75, abs=0.01)     # cos^2 law
    ps = sorted(draw_momentum(rng, CosmicConfig(p_max=1e6)) for _ in range(20000))
    assert ps[len(ps) // 2] == pytest.approx(2 ** (1 / 1.7), rel=0.03)
    truth = Truth()
    n = sum(add_cosmics(truth, rng, CosmicConfig(mean_per_crossing=1.5), Geometry().cosmic_cap) for _ in range(2000))
    assert n / 2000 == pytest.approx(1.5, rel=0.05)
    assert all(p.collision == -1 and p.py < 0 for p in truth.particles)


def test_hits_sorted_by_channel_and_labels_point_to_charged_particles():
    ev = next(run.events(run.RunConfig(), 1, seed=3))
    chans = [h.channel for h in ev.tpc]
    assert chans == sorted(chans)
    charged = {p.pid for p in ev.truth.particles if p.charge and p.final}
    for labels in ev.silicon_labels + ev.tpc_labels:
        assert labels == [-1] or set(labels) <= charged


def test_streams_are_separate():
    a = next(run.events(run.RunConfig(), 1, seed=4))
    b = next(run.events(run.RunConfig(geometry=perfect_geometry()), 1, seed=4))
    assert a.truth.particles == b.truth.particles
    assert len(a.tpc) != len(b.tpc)
