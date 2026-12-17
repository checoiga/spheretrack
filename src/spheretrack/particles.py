"""The particle catalogue: invented names and masses, charges and decays.

Every particle here is invented for the toy. What is kept from real physics
is the bookkeeping: each decay conserves electric charge, energy and
momentum, and the daughters always weigh less than the mother (the rest of
its mass becomes their kinetic energy).

Kinds of behaviour in the detector:

- charged: bends in the field, leaves hits in the silicon and the TPC;
- glow: massless and neutral, invisible to the trackers, deposits all its
  energy in the electromagnetic calorimeter;
- dark: massive and neutral, crosses everything without a signal;
- decaying neutrals: fly a random distance (or decay at once) into two
  daughters, opposite-charge pairs or two glows.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Species:
    name: str
    mass: float                 # GeV/c^2
    charged: bool               # produced with charge +1 or -1
    kind: str                   # "charged", "glow", "dark" or "decaying"
    share: float                # share of produced particles
    spectrum_t: float           # GeV, slope of the power-law pT spectrum
    spectrum_n: float           # power of the pT spectrum
    ctau_cm: float = 0.0        # mean proper decay length (0 with daughters: decays at once)
    daughters: tuple[str, ...] = ()


CATALOGUE: tuple[Species, ...] = (
    Species("arcon", 0.14, True, "charged", 0.60, 0.110, 6.6),
    Species("berion", 0.49, True, "charged", 0.09, 0.140, 6.6),
    Species("corvex", 0.94, True, "charged", 0.05, 0.160, 7.5),
    Species("glint", 0.0, False, "glow", 0.08, 0.100, 6.6),
    Species("noctis", 0.94, False, "dark", 0.04, 0.160, 7.5),
    Species("duon", 0.16, False, "decaying", 0.08, 0.110, 6.6, 0.0, ("glint", "glint")),
    Species("zerion", 0.55, False, "decaying", 0.04, 0.140, 6.6, 3.0, ("arcon", "arcon")),
    Species("lumbra", 1.20, False, "decaying", 0.02, 0.170, 7.5, 8.0, ("corvex", "arcon")),
)

KINDS = ("charged", "glow", "dark", "decaying")


def by_name(catalogue=CATALOGUE) -> dict[str, Species]:
    return {s.name: s for s in catalogue}


def problems(catalogue=CATALOGUE) -> list[str]:
    """Every rule a catalogue must keep, including the conservation laws."""
    out = []
    names = by_name(catalogue)
    if len(names) != len(catalogue):
        out.append("species names must be unique")
    total = sum(s.share for s in catalogue)
    if abs(total - 1.0) > 1e-9:
        out.append(f"shares must add to 1, they add to {total:.4f}")
    for s in catalogue:
        if s.kind not in KINDS:
            out.append(f"{s.name}: unknown kind {s.kind!r}")
        if s.mass < 0:
            out.append(f"{s.name}: negative mass")
        if s.kind == "glow" and (s.mass != 0 or s.charged):
            out.append(f"{s.name}: a glow is massless and neutral")
        if s.kind == "charged" and not s.charged:
            out.append(f"{s.name}: kind 'charged' needs charged = true")
        if s.kind in ("dark", "decaying") and s.charged:
            out.append(f"{s.name}: a {s.kind} species is neutral")
        if s.kind == "decaying":
            ds = [names.get(d) for d in s.daughters]
            if len(ds) != 2 or None in ds:
                out.append(f"{s.name}: needs two known daughters, has {s.daughters}")
                continue
            if any(d.kind == "decaying" for d in ds):
                out.append(f"{s.name}: daughters must be stable")
            charged = [d.charged for d in ds]
            if charged not in ([True, True], [False, False]):
                out.append(f"{s.name}: neutral mother needs two charged daughters (+1 and -1) "
                           f"or two neutral ones (charge conservation)")
            if sum(d.mass for d in ds) >= s.mass:
                out.append(f"{s.name}: daughters weigh {sum(d.mass for d in ds):g} GeV, not less than "
                           f"{s.mass:g} GeV (energy conservation)")
            if s.ctau_cm < 0:
                out.append(f"{s.name}: negative decay length")
        elif s.daughters:
            out.append(f"{s.name}: only decaying species have daughters")
    return out
