import math
import random
from statistics import mean, pvariance

import pytest

from spheretrack import particles
from spheretrack.generator import (Generator, GeneratorConfig, eta_shape, invariant_mass,
                                   two_body)
from spheretrack.particles import Species
from spheretrack.sampling import Tabulated, negative_binomial, poisson


def crossings(n, seed=1, **cfg):
    gen = Generator(GeneratorConfig(**cfg), seed=seed)
    return [gen.crossing() for _ in range(n)]


def test_sampling():
    rng = random.Random(1)
    xs = [poisson(rng, 40.0) for _ in range(20000)]
    assert mean(xs) == pytest.approx(40.0, rel=0.02) and pvariance(xs) == pytest.approx(40.0, rel=0.06)
    ys = [negative_binomial(rng, 50.0, 1.5) for _ in range(30000)]
    assert mean(ys) == pytest.approx(50.0, rel=0.03)
    assert pvariance(ys) == pytest.approx(50 + 50 ** 2 / 1.5, rel=0.08)
    t = Tabulated.build(lambda x: math.exp(-x), 0.0, 30.0)
    assert t.mean == pytest.approx(1.0, rel=1e-3)
    assert mean(t.draw(rng) for _ in range(20000)) == pytest.approx(1.0, rel=0.03)


def test_catalogue_is_valid_and_invented():
    assert particles.problems() == []
    kinds = {s.kind for s in particles.CATALOGUE}
    assert kinds == set(particles.KINDS)


@pytest.mark.parametrize("bad,word", [
    (Species("x", 0.2, False, "decaying", 1.0, 0.1, 6.0, 1.0, ("arcon", "arcon")), "energy"),
    (Species("x", 2.0, False, "decaying", 1.0, 0.1, 6.0, 1.0, ("arcon", "glint")), "charge"),
    (Species("x", 2.0, True, "decaying", 1.0, 0.1, 6.0, 1.0, ("arcon", "arcon")), "neutral"),
    (Species("x", 0.1, False, "glow", 1.0, 0.1, 6.0), "massless"),
])
def test_catalogue_rejects_broken_physics(bad, word):
    base = [s for s in particles.CATALOGUE if s.name in ("arcon", "glint")]
    cat = tuple(Species(**{**s.__dict__, "share": 0.0}) for s in base) + (bad,)
    probs = particles.problems(cat)
    assert any(word in p for p in probs), probs


def test_multiplicity_eta_and_species_shares():
    truth = crossings(2000, seed=2)
    prim = [[p for p in t.particles if p.parent < 0] for t in truth]
    assert mean(len(x) for x in prim) == pytest.approx(55.0, rel=0.05)
    flat = [p for x in prim for p in x]
    for s in particles.CATALOGUE:
        share = sum(p.name == s.name for p in flat) / len(flat)
        assert share == pytest.approx(s.share, abs=0.01), s.name
    central = sum(abs(p.eta) < 0.5 for p in flat) / len(truth)
    assert central == pytest.approx(55.0 / (2 * 3.5 + 0.0) * 0.9, rel=0.15)
    assert eta_shape(3.5, 3.5, 0.8) == pytest.approx(0.5)


def test_mean_pt_grows_with_mass():
    gen = Generator(seed=1)
    assert gen.mean_pt("arcon") < gen.mean_pt("berion") < gen.mean_pt("corvex")


def test_every_collision_conserves_charge_energy_and_momentum():
    for truth in crossings(300, seed=3, extra_collisions_mean=2.0):
        for coll in truth.collisions:
            prim = [p for p in truth.particles if p.collision == coll.index and p.parent < 0]
            assert sum(p.charge for p in prim) + coll.remnant_charge == 2
            e = sum(p.energy for p in prim) + coll.remnant_p4[0]
            px = sum(p.px for p in prim) + coll.remnant_p4[1]
            pz = sum(p.pz for p in prim) + coll.remnant_p4[3]
            assert e == pytest.approx(40000.0, abs=1e-6)
            assert px == pytest.approx(0.0, abs=1e-9) and pz == pytest.approx(0.0, abs=1e-6)
            assert coll.remnant_mass > 0


def test_decays_conserve_everything_and_fly_the_right_distance():
    gen = Generator(seed=4)
    flights = {"zerion": [], "lumbra": []}
    duon_masses = []
    for _ in range(400):
        truth = gen.crossing()
        by_pid = {p.pid: p for p in truth.particles}
        kids: dict[int, list] = {}
        for p in truth.particles:
            if p.parent >= 0:
                kids.setdefault(p.parent, []).append(p)
        for mid, ds in kids.items():
            mother = by_pid[mid]
            assert len(ds) == 2 and not mother.final
            assert sum(d.charge for d in ds) == mother.charge == 0
            assert invariant_mass(*ds) == pytest.approx(mother.mass, rel=1e-6)
            assert sum(d.px for d in ds) == pytest.approx(mother.px, abs=1e-9)
            assert sum(d.pz for d in ds) == pytest.approx(mother.pz, abs=1e-6)
            assert all((d.vx, d.vy, d.vz) == mother.decay_vertex for d in ds)
            if mother.name == "duon":
                duon_masses.append(invariant_mass(*ds))
                assert mother.decay_vertex == (mother.vx, mother.vy, mother.vz)   # decays at once
            else:
                s = gen.species[mother.name]
                flight = math.dist((mother.vx, mother.vy, mother.vz), mother.decay_vertex)
                flights[mother.name].append(flight / (s.ctau_cm * mother.p / mother.mass))
    assert duon_masses and all(m == pytest.approx(0.16, rel=1e-6) for m in duon_masses)
    for name, f in flights.items():
        assert len(f) > 100
        assert mean(f) == pytest.approx(1.0, abs=0.15), name    # exponential, mean beta gamma c tau


def test_two_body_at_rest_is_back_to_back():
    rng = random.Random(5)
    k1, k2 = two_body(rng, 0.55, 0.14, 0.14, (0.0, 0.0, 0.0))
    assert [a + b for a, b in zip(k1, k2)] == pytest.approx([0, 0, 0], abs=1e-12)
    q = math.sqrt(0.55 ** 2 / 4 - 0.14 ** 2)
    assert math.sqrt(sum(a * a for a in k1)) == pytest.approx(q)


def test_simultaneous_collisions_have_their_own_vertices():
    truth = crossings(1500, seed=6, extra_collisions_mean=3.0)
    assert mean(len(t.collisions) for t in truth) == pytest.approx(4.0, rel=0.05)
    t = truth[0]
    for p in t.particles:
        coll = t.collisions[p.collision]
        if p.parent < 0:
            assert (p.vx, p.vy, p.vz) == (coll.vx, coll.vy, coll.vz)
    zs = [c.vz for tr in truth for c in tr.collisions]
    assert pvariance(zs) ** 0.5 == pytest.approx(1.0, rel=0.05)


def test_charges_and_reproducibility():
    a = crossings(3, seed=7)
    b = crossings(3, seed=7)
    assert [t.particles for t in a] == [t.particles for t in b]
    flat = [p for t in crossings(300, seed=8) for p in t.particles]
    for p in flat:
        s = particles.by_name()[p.name]
        assert (p.charge != 0) == s.charged
    charged = [p for p in flat if p.charge]
    assert sum(p.charge > 0 for p in charged) / len(charged) == pytest.approx(0.5, abs=0.02)


def test_cli_generate(capsys):
    from pathlib import Path
    from spheretrack import cli
    ex = Path(__file__).resolve().parents[1] / "examples" / "generator_simultaneous.toml"
    assert cli.main(["generate", str(ex), "-n", "50"]) == 0
    out = capsys.readouterr().out
    assert "collisions" in out and "zerion" in out
