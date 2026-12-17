from pathlib import Path

import pytest

from spheretrack import cli, io, run

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize("name", sorted(p.name for p in EXAMPLES.glob("run_*.toml")))
def test_run_examples(name):
    cfg = run.load(EXAMPLES / name)
    evts = list(run.events(cfg, 5, seed=2))
    assert len(evts) == 5


def test_cosmic_only_and_dead_runs():
    cos = list(run.events(run.load(EXAMPLES / "run_cosmics_only.toml"), 200, seed=3))
    assert all(p.collision == -1 for e in cos for p in e.truth.particles)
    assert all(e.cap for e in cos if e.triggered)
    alive = list(run.events(run.RunConfig(), 30, seed=4))
    dead = list(run.events(run.load(EXAMPLES / "run_dead_channels.toml"), 30, seed=4))
    assert sum(len(e.tpc) for e in dead) < sum(len(e.tpc) for e in alive)


def test_round_trip(tmp_path):
    evts = list(run.events(run.load(EXAMPLES / "run_simultaneous.toml"), 3, seed=5))
    path = tmp_path / "ev.jsonl"
    assert io.write(path, evts) == 3
    back = list(io.read(path))
    assert [len(e.tpc) for e in back] == [len(e.tpc) for e in evts]
    assert back[1].truth.particles[0].pz == pytest.approx(evts[1].truth.particles[0].pz)
    assert back[2].tpc_labels == evts[2].tpc_labels
    blind = list(io.read(path, measured_only=True))
    assert blind[0].truth.particles == [] and len(blind[0].silicon) == len(evts[0].silicon)


def test_cli(tmp_path, capsys):
    out = tmp_path / "ev.jsonl"
    assert cli.main(["simulate", str(EXAMPLES / "run_default.toml"), "-n", "10", "-o", str(out)]) == 0
    assert cli.main(["summary", str(out)]) == 0
    text = capsys.readouterr().out
    assert "TPC hits" in text and "crossings/s" in text
