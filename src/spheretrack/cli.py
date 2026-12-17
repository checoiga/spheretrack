"""Command line: ``spheretrack geometry``, ``generate``, ``simulate``, ``summary`` and ``reconstruct``."""

from __future__ import annotations

import argparse
import sys

from statistics import mean

import time

from . import __version__, evaluation, generator, geometry, io, particles, run, tracking


def cmd_geometry(args) -> int:
    geo = geometry.load(args.file) if args.file else geometry.Geometry()
    probs = geo.problems()
    print(geo.describe())
    if args.dead_fraction:
        dead = geometry.draw_dead_channels(geo, args.dead_fraction, args.seed)
        print("dead channels: " + ", ".join(f"{k} {v:,}" for k, v in dead.counts().items())
              + " (TPC counted in readout cards of one row and one phi pad)")
    for p in probs:
        print(f"PROBLEM: {p}")
    return 1 if probs else 0


def cmd_generate(args) -> int:
    cfg = generator.load_config(args.file) if args.file else generator.GeneratorConfig()
    gen = generator.Generator(cfg, seed=args.seed)
    rows = []
    for _ in range(args.crossings):
        truth = gen.crossing()
        final = [p for p in truth.particles if p.final]
        rows.append((
            len(truth.collisions),
            sum(c.produced for c in truth.collisions),
            sum(1 for p in final if p.charge),
            sum(1 for p in final if p.charge == 0),
            sum(1 for p in truth.particles if not p.final),
        ))
    print(f"{args.crossings} crossings at sqrt(s) = {cfg.sqrt_s_gev:g} GeV, "
          f"{cfg.extra_collisions_mean:g} extra simultaneous collisions on average")
    labels = ("collisions", "produced", "charged final", "neutral final", "decays")
    for i, label in enumerate(labels):
        print(f"  {label:<14} {mean(r[i] for r in rows):8.2f} per crossing")
    print("species: " + ", ".join(f"{s.name} {s.mass:g} GeV ({s.kind})" for s in particles.CATALOGUE))
    return 0


def cmd_simulate(args) -> int:
    cfg = run.load(args.file) if args.file else run.RunConfig()
    t0 = time.perf_counter()
    evts = list(run.events(cfg, args.crossings, args.seed))
    dt = time.perf_counter() - t0
    if args.output:
        io.write(args.output, evts)
        print(f"wrote {len(evts)} crossings to {args.output}")
    print(run.summary(evts))
    print(f"speed                {len(evts) / dt:.0f} crossings/s")
    return 0


def cmd_summary(args) -> int:
    print(run.summary(io.read(args.events)))
    return 0


def cmd_reconstruct(args) -> int:
    """Find tracks from the measured hits, then compare with the truth."""
    cfg = run.load(args.file) if args.file else run.RunConfig()
    evts = io.read(args.events) if args.events else run.events(cfg, args.crossings, args.seed)
    res = evaluation.evaluate(evts, tracking.TrackFinder(cfg.geometry), args.eta_max)
    print(evaluation.report(res, args.eta_max))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="spheretrack", description=__doc__)
    parser.add_argument("--version", action="version", version=f"spheretrack {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("geometry", help="describe and check the detector geometry")
    g.add_argument("file", nargs="?", help="TOML geometry (default: built-in)")
    g.add_argument("--dead-fraction", type=float, default=0.0, help="share of channels to switch off")
    g.add_argument("--seed", type=int, default=0)
    g.set_defaults(func=cmd_geometry)
    n = sub.add_parser("generate", help="generate crossings and summarise them")
    n.add_argument("file", nargs="?", help="TOML with a [generator] table (default: built-in)")
    n.add_argument("-n", "--crossings", type=int, default=200)
    n.add_argument("--seed", type=int, default=1)
    n.set_defaults(func=cmd_generate)
    m = sub.add_parser("simulate", help="generate and simulate crossings through the detector")
    m.add_argument("file", nargs="?", help="TOML run file (default: built-in)")
    m.add_argument("-n", "--crossings", type=int, default=100)
    m.add_argument("-o", "--output", help="write the events to a JSON Lines file")
    m.add_argument("--seed", type=int, default=1)
    m.set_defaults(func=cmd_simulate)
    u = sub.add_parser("summary", help="summarise an event file")
    u.add_argument("events")
    u.set_defaults(func=cmd_summary)
    r = sub.add_parser("reconstruct", help="find tracks and measure efficiency against the truth")
    r.add_argument("file", nargs="?", help="TOML run file (default: built-in)")
    r.add_argument("-n", "--crossings", type=int, default=50)
    r.add_argument("--events", help="read events from a JSON Lines file instead of simulating")
    r.add_argument("--eta-max", type=float, default=0.8)
    r.add_argument("--seed", type=int, default=1)
    r.set_defaults(func=cmd_reconstruct)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
