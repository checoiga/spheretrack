import math
import random
from pathlib import Path

import pytest

from spheretrack import cli, geometry
from spheretrack.geometry import CosmicCap, Geometry, SiliconLayer, Toroid, Tpc

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_default_geometry_is_valid_and_nested():
    geo = Geometry()
    assert geo.problems() == []
    radii = ([geo.beam_pipe.radius] + [l.radius for l in geo.silicon]
             + [geo.tpc.r_inner, geo.tpc.r_outer, geo.calorimeter.r_inner, geo.calorimeter.r_outer,
                geo.toroid.r_max])
    assert radii == sorted(radii)


def test_example_file_matches_default():
    assert geometry.load(EXAMPLES / "geometry_default.toml") == Geometry()


@pytest.mark.parametrize("change,word", [
    ({"tpc": Tpc(r_inner=15.0)}, "silicon"),
    ({"toroid": Toroid(r_max=130.0)}, "field sphere"),
    ({"cosmic_cap": CosmicCap(y=150.0)}, "above the field sphere"),
    ({"silicon": (SiliconLayer(10.0, 10, 10), SiliconLayer(5.0, 10, 10))}, "increasing"),
    ({"silicon": (SiliconLayer(1.1, 10, 10),)}, "beam hole"),
])
def test_bad_geometries_are_reported(change, word):
    geo = Geometry(**{**Geometry().__dict__, **change})
    assert any(word in p for p in geo.problems())
    with pytest.raises(ValueError):
        geometry.from_dict({"tpc": {"r_inner": 90.0, "r_outer": 80.0}})


def test_toroidal_field():
    geo = Geometry()
    t = geo.toroid
    assert geo.field_at(t.r_ref, 0.0, 0.0) == pytest.approx(t.b_ref_t)
    assert geo.field_at(0.0, 2 * t.r_ref, 50.0) == pytest.approx(t.b_ref_t / 2)
    assert geo.field_at(0.5 * t.r_min, 0.0, 10.0) == 0.0         # along the beam
    assert geo.field_at(0.0, 150.0, 150.0) == 0.0                # outside the field sphere
    bx, by, bz = t.vector(0.0, 50.0, 10.0)
    assert bz == 0.0 and by == 0.0 and bx < 0                    # circles around the beam


def test_every_detector_is_a_sphere_with_beam_holes_only():
    geo = Geometry()
    rng = random.Random(1)
    for _ in range(2000):
        # a random direction away from the beam holes
        cos_t = rng.uniform(-0.99, 0.99)
        phi = rng.uniform(-math.pi, math.pi)
        sin_t = math.sqrt(1 - cos_t * cos_t)
        layer = rng.randrange(len(geo.silicon))
        l = geo.silicon[layer]
        x, y, z = l.radius * sin_t * math.cos(phi), l.radius * sin_t * math.sin(phi), l.radius * cos_t
        ch = geo.silicon_channel(layer, x, y, z)
        if geo.in_hole(x, y):
            assert ch is None
            continue
        cx, cy, cz = geo.silicon_center(ch)
        if geo.in_hole(cx, cy):
            continue                    # a cell cut by the edge of the hole
        # the centre is on the sphere, within one cell of the point, and maps back to the same cell
        assert math.sqrt(cx * cx + cy * cy + cz * cz) == pytest.approx(l.radius)
        assert math.dist((x, y, z), (cx, cy, cz)) <= math.hypot(l.pitch_rphi, l.pitch_theta)
        assert geo.silicon_channel(layer, cx, cy, cz) == ch
        row = rng.randrange(geo.tpc.n_rows)
        r_row = geo.tpc.row_radius(row)
        tch = geo.tpc_channel(row, x * r_row / l.radius, y * r_row / l.radius, z * r_row / l.radius)
        tx, ty, tz = geo.tpc_center(tch)
        assert math.sqrt(tx * tx + ty * ty + tz * tz) == pytest.approx(r_row)
        assert geo.tpc_channel(row, tx, ty, tz) == tch
    # only the beam holes are open: along the beam, nothing; just beside it, every detector
    assert geo.silicon_channel(4, 0.0, 0.0, 23.0) is None
    assert geo.calo_channel(0.0, 1.0, 110.0) is None
    assert geo.calo_channel(0.0, 1.5, 110.0) is not None
    assert geo.silicon_channel(4, 1.5, 0.0, math.sqrt(23.0 ** 2 - 1.5 ** 2)) is not None


def test_calorimeter_towers():
    geo = Geometry()
    c = geo.calorimeter
    ch = geo.calo_channel(c.r_inner, 0.0, 0.0)
    eta, phi = geo.calo_center(ch)
    assert abs(eta) <= math.pi / c.n_theta + 1e-9 and abs(phi) <= math.pi / c.n_phi + 1e-9
    assert geo.calo_channel(110 * math.cos(phi), 110 * math.sin(phi), 110 * math.sinh(eta)) == ch


def test_cosmic_cap_tiles():
    geo = Geometry()
    c = geo.cosmic_cap
    assert geo.cap_channel(0.0, 0.0) == (c.n_x // 2, c.n_z // 2)
    x, y, z = geo.cap_center((0, c.n_z - 1))
    assert y == c.y and x < 0 < z
    assert geo.cap_channel(c.half_x + 1, 0.0) is None


def test_channel_counts():
    geo = Geometry()
    counts = geo.channel_counts()
    assert counts["silicon"] == sum(l.n_phi * l.n_theta for l in geo.silicon)
    assert counts["tpc"] == 32 * 135 * 270
    assert set(counts) == {"silicon", "tpc", "calorimeter", "cosmic_cap"}     # nothing on the end caps


def test_dead_channels_fraction_and_reproducibility():
    geo = Geometry()
    a = geometry.draw_dead_channels(geo, 0.02, seed=3)
    b = geometry.draw_dead_channels(geo, 0.02, seed=3)
    c = geometry.draw_dead_channels(geo, 0.02, seed=4)
    assert a == b and a != c
    counts = a.counts()
    assert counts["silicon"] == sum(round(l.n_phi * l.n_theta * 0.02) for l in geo.silicon)
    assert counts["calorimeter"] == round(40 * 64 * 0.02)
    # a dead TPC card kills every theta pad of its row and phi pad
    row, iphi = next(iter(a.tpc))
    assert all(a.is_dead("tpc", (row, iphi, iz)) for iz in (0, 135, 269))
    assert geometry.draw_dead_channels(geo, 0.0).counts() == {k: 0 for k in counts}
    with pytest.raises(ValueError):
        geometry.draw_dead_channels(geo, 1.5)


def test_cli(capsys):
    assert cli.main(["geometry"]) == 0
    assert cli.main(["geometry", str(EXAMPLES / "geometry_default.toml"), "--dead-fraction", "0.01"]) == 0
    out = capsys.readouterr().out
    assert "TPC" in out and "cosmic cap" in out and "dead channels" in out
