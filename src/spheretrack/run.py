"""A run: generator + cosmics + detector simulation, from one TOML file."""

from __future__ import annotations

import random
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Iterator

from . import geometry as geo_mod
from .cosmics import CosmicConfig, add_cosmics
from .generator import Generator, GeneratorConfig, Truth
from .simulation import Event, SimConfig, Simulator


@dataclass(frozen=True)
class RunConfig:
    geometry: geo_mod.Geometry = field(default_factory=geo_mod.Geometry)
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    cosmics: CosmicConfig = field(default_factory=CosmicConfig)
    simulation: SimConfig = field(default_factory=SimConfig)
    collisions: bool = True            # false: cosmic-only run
    dead_fraction: float = 0.0
    dead_seed: int = 0


def from_dict(data: dict) -> RunConfig:
    run = data.get("run", {})
    return RunConfig(
        geometry=geo_mod.from_dict(data.get("geometry", {})),
        generator=GeneratorConfig(**data.get("generator", {})),
        cosmics=CosmicConfig(**data.get("cosmics", {})),
        simulation=SimConfig(**data.get("simulation", {})),
        collisions=bool(run.get("collisions", True)),
        dead_fraction=float(run.get("dead_fraction", 0.0)),
        dead_seed=int(run.get("dead_seed", 0)),
    )


def load(path: str | Path) -> RunConfig:
    with open(path, "rb") as fh:
        return from_dict(tomllib.load(fh))


def events(cfg: RunConfig, n: int, seed: int = 1) -> Iterator[Event]:
    """Simulate n crossings. Generator, cosmics and detector use separate
    random streams, so changing one never changes the others for a seed."""
    gen = Generator(cfg.generator, seed=seed)
    sky = random.Random(seed * 104729 + 7)
    dead = geo_mod.draw_dead_channels(cfg.geometry, cfg.dead_fraction, cfg.dead_seed) if cfg.dead_fraction else None
    sim = Simulator(cfg.geometry, cfg.simulation, dead, seed=seed * 7919 + 1)
    for i in range(n):
        truth = gen.crossing() if cfg.collisions else Truth()
        add_cosmics(truth, sky, cfg.cosmics, cfg.geometry.cosmic_cap)
        yield sim.simulate(truth, i)


def summary(evts) -> str:
    evts = list(evts)
    n = len(evts)

    def avg(f):
        return mean(f(e) for e in evts) if evts else 0.0

    noise_si = avg(lambda e: sum(1 for lab in e.silicon_labels if lab == [-1]))
    noise_tpc = avg(lambda e: sum(1 for lab in e.tpc_labels if lab == [-1]))
    lines = [
        f"crossings            {n}",
        f"triggered            {sum(e.triggered for e in evts)} ({sum(e.triggered for e in evts) / max(1, n):.1%})",
        f"collisions           {avg(lambda e: len(e.truth.collisions)):.2f} per crossing",
        f"cosmics              {avg(lambda e: sum(1 for p in e.truth.particles if p.collision == -1)):.3f} per crossing",
        f"charged final        {avg(lambda e: sum(1 for p in e.truth.particles if p.final and p.charge)):.1f}",
        f"silicon hits         {avg(lambda e: len(e.silicon)):.1f} (noise {noise_si:.1f})",
        f"TPC hits             {avg(lambda e: len(e.tpc)):.1f} (noise {noise_tpc:.1f})",
        f"calorimeter towers   {avg(lambda e: len(e.calorimeter)):.1f}, "
        f"{avg(lambda e: sum(e.calorimeter.values())):.1f} GeV",
        f"cap tiles lit        {avg(lambda e: len(e.cap)):.2f}",
    ]
    return "\n".join(lines)
