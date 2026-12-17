import math
import random

import pytest

from spheretrack import evaluation, io, matching, run
from spheretrack.cli import main
from spheretrack.fitting import HitNoise, fit_phi, fit_plane, params_from_state, plane_path
from spheretrack.generator import Truth
from spheretrack.geometry import Geometry
from spheretrack.propagation import State, follow
from spheretrack.simulation import Simulator
from spheretrack.tracking import TrackFinder

from test_simulation import QUIET, particle, perfect_geometry

GEO = Geometry()
BL = GEO.toroid.b_ref_t * GEO.toroid.r_ref
RADII = [l.radius for l in GEO.silicon] + [GEO.tpc.row_radius(row) for row in range(GEO.tpc.n_rows)]


def stepped_hits(q, p, lam, phi, z0=0.0):
    """Exact crossings of every sphere, stepped through the field."""
    pt = p * math.cos(lam)
    st = State(0.0, 0.0, z0, pt * math.cos(phi), pt * math.sin(phi), p * math.sin(lam), q, 0.14)
    hits = []
    surfaces = [("s", "sphere", r, i) for i, r in enumerate(RADII)]
    follow(st, GEO.toroid.vector, GEO.toroid.strength, surfaces,
           lambda kind, i, at: hits.append((RADII[i], at)) or True, r_stop=101.0)
    return st, hits


# ---- the track model ------------------------------------------------------------

@pytest.mark.parametrize("q,p,lam", [(1, 0.5, 0.3), (-1, 0.5, 0.3), (1, 2.0, -0.8), (-1, 0.25, 0.0), (1, 5.0, 0.6)])
def test_model_follows_the_stepped_particle(q, p, lam):
    st, hits = stepped_hits(q, p, lam, 1.0, z0=0.4)
    true = params_from_state(0.0, 0.0, 0.4, st.px, st.py, st.pz, q, BL)
    model = plane_path(true.z0, true.lam0, true.c, [r for r, _ in hits], GEO.toroid.r_min)
    for (r, at), m in zip(hits, model):
        theta = math.atan2(math.hypot(at.x, at.y), at.z)
        assert m is not None and abs(r * (theta - m[0])) < 0.15
        assert math.atan2(at.y, at.x) == pytest.approx(1.0)      # the particle keeps its phi


@pytest.mark.parametrize("q,p,lam", [(1, 0.4, 0.2), (-1, 1.0, -0.5), (1, 8.0, 0.9), (-1, 0.3, 0.7)])
def test_fit_recovers_the_track(q, p, lam):
    st, hits = stepped_hits(q, p, lam, -2.0, z0=-0.7)
    true = params_from_state(0.0, 0.0, -0.7, st.px, st.py, st.pz, q, BL)
    radii = [r for r, _ in hits]
    thetas = [math.atan2(math.hypot(a.x, a.y), a.z) for _, a in hits]
    (z0, lam0, c), chi2, cov, _ = fit_plane(radii, thetas, HitNoise([0.01] * len(hits)), GEO.toroid.r_min)
    assert c == pytest.approx(true.c, rel=0.03)
    assert lam0 == pytest.approx(true.lam0, abs=0.01) and z0 == pytest.approx(-0.7, abs=0.2)
    rhos = [math.hypot(a.x, a.y) for _, a in hits]
    phi0, d0, _ = fit_phi(rhos, [math.atan2(a.y, a.x) for _, a in hits], HitNoise([1e-4] * len(hits)))
    assert phi0 == pytest.approx(-2.0, abs=1e-6) and d0 == pytest.approx(0.0, abs=1e-4)


# ---- finding ------------------------------------------------------------------------

@pytest.mark.parametrize("p,q", [(0.5, 1), (1.5, -1), (3.0, 1)])
def test_one_clean_track_is_found_once(p, q):
    geo = perfect_geometry()
    lam, phi = 0.2, 2.0
    pt = p * math.cos(lam)
    ev = Simulator(geo, QUIET, seed=1).simulate(
        Truth([], [particle(pt * math.cos(phi), pt * math.sin(phi), p * math.sin(lam), charge=q, pid=7)]))
    tracks = TrackFinder(geo).find(ev)
    assert len(tracks) == 1
    tr = tracks[0]
    assert len(tr.silicon) == 5 and len(tr.tpc) == len(ev.tpc) == geo.tpc.n_rows
    assert tr.charge == q
    assert tr.p == pytest.approx(p, rel=0.25)          # coarse cells: a few % at 0.5 GeV, more when stiff
    assert tr.phi == pytest.approx(phi, abs=0.02)
    assert matching.match_tracks(ev, tracks)[0].pid == 7


def test_soft_track_is_found():
    geo = perfect_geometry()
    ev = Simulator(geo, QUIET, seed=1).simulate(Truth([], [particle(0.14, 0.0, 0.0, pid=3)]))
    tracks = TrackFinder(geo).find(ev)
    assert len(tracks) == 1 and tracks[0].charge == 1
    assert matching.match_tracks(ev, tracks)[0].pid == 3


def _measure(cfg, n, seed=2, eta_max=0.8, pt_min=0.2):
    finder = TrackFinder(cfg.geometry)
    den = num = tracks = fakes = dups = wrong = 0
    for ev in run.events(cfg, n, seed):
        trs = finder.find(ev)
        ms = matching.match_tracks(ev, trs)
        tracks += len(trs)
        fakes += sum(m.pid is None for m in ms)
        dups += sum(m.duplicate for m in ms)
        best = {m.pid: m.track for m in ms if m.pid is not None and not m.duplicate}
        for p in ev.truth.particles:
            if matching.is_primary(p) and abs(p.eta) < eta_max and p.pt > pt_min:
                den += 1
                if p.pid in best:
                    num += 1
                    wrong += best[p.pid].charge != p.charge
    return num / den, fakes / tracks, dups / tracks, wrong / max(1, num)


def test_efficiency_on_the_default_run():
    eff, fake, dup, wrong = _measure(run.load("examples/run_default.toml"), 8)
    assert eff > 0.93 and fake < 0.08 and dup < 0.12 and wrong < 0.02


def test_efficiency_with_simultaneous_collisions():
    eff, fake, dup, wrong = _measure(run.load("examples/run_simultaneous.toml"), 3)
    assert eff > 0.9 and fake < 0.2 and dup < 0.12 and wrong < 0.03


def test_reconstruction_reads_only_the_measured_hits(tmp_path):
    cfg = run.load("examples/run_default.toml")
    evts = list(run.events(cfg, 2, 5))
    path = tmp_path / "ev.jsonl"
    io.write(path, evts)
    finder = TrackFinder(cfg.geometry)
    for full, measured in zip(io.read(path), io.read(path, measured_only=True)):
        assert not measured.truth.particles and not measured.tpc_labels
        a = [(t.silicon, t.tpc, round(t.p, 9)) for t in finder.find(full)]
        b = [(t.silicon, t.tpc, round(t.p, 9)) for t in finder.find(measured)]
        assert a == b and a


def test_cli_reconstruct(capsys):
    assert main(["reconstruct", "examples/run_default.toml", "-n", "2"]) == 0
    out = capsys.readouterr().out
    assert "efficiency" in out and "fake tracks" in out


# ---- errors and pulls ---------------------------------------------------------------

def test_pulls():
    cfg = run.load("examples/run_default.toml")
    res = evaluation.evaluate(run.events(cfg, 12, 6), TrackFinder(cfg.geometry))
    for rng, store in res.pulls.items():
        assert len(store["d0"]) > 30
        # first version: errors right within a factor of about 2 (open work)
        upper = 2.2
        for name in evaluation.PULL_NAMES:
            assert 0.7 < evaluation.robust_width(store[name]) < upper, (rng, name)


# ---- cosmic rays --------------------------------------------------------------------

def test_one_cosmic_is_one_track_through_both_sides():
    geo = perfect_geometry()
    sky = particle(0.0, -5.0, 0.3, charge=-1, mass=0.11, pid=9, collision=-1,
                   at=(10.0, geo.cosmic_cap.y, 5.0), name="skyron")
    ev = Simulator(geo, QUIET, seed=1).simulate(Truth([], [sky]))
    assert ev.cap and len(ev.tpc) >= 50
    tracks = TrackFinder(geo).find(ev)
    assert len(tracks) == 1 and tracks[0].origin == "cosmic"
    tr = tracks[0]
    assert len(tr.tpc) >= 0.9 * len(ev.tpc)
    assert min(ev.tpc[i].y for i in tr.tpc) < 0 < max(ev.tpc[i].y for i in tr.tpc)


def test_cosmic_only_run_finds_most_cosmics_whole():
    cfg = run.load("examples/run_cosmics_only.toml")
    res = evaluation.evaluate(run.events(cfg, 80, 8), TrackFinder(cfg.geometry))
    assert res.cosmics_crossing > 20
    assert res.cosmics_both_sides / res.cosmics_crossing > 0.85


def test_collision_tracks_are_not_taken_for_cosmics():
    cfg = run.load("examples/run_default.toml")
    finder = TrackFinder(cfg.geometry)
    for ev in run.events(cfg, 4, 9):
        parts = {p.pid: p for p in ev.truth.particles}
        for m in matching.match_tracks(ev, finder.find(ev)):
            if m.track.origin == "cosmic":
                assert m.pid is not None and parts[m.pid].collision == -1
