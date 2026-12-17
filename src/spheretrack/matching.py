"""Matching reconstructed tracks to the generated particles (evaluation only).

A track belongs to the particle that made most of its hits, if that
particle made at least ``purity`` of them; otherwise it is a fake. A
particle matched by more than one track has duplicates (the best track,
with most hits, counts as the match).

Reconstruction never reads anything here: the labels come from the truth
part of the event.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .generator import Particle
from .simulation import Event
from .tracking import Track

PURITY = 0.75


@dataclass
class Match:
    track: Track
    pid: int | None          # None: fake
    purity: float
    duplicate: bool = False


def match_tracks(ev: Event, tracks: list[Track], purity: float = PURITY) -> list[Match]:
    out = []
    for tr in tracks:
        counts: Counter = Counter()
        for i in tr.silicon:
            for pid in ev.silicon_labels[i]:
                counts[pid] += 1
        for i in tr.tpc:
            for pid in ev.tpc_labels[i]:
                counts[pid] += 1
        counts.pop(-1, None)
        if not counts:
            out.append(Match(tr, None, 0.0))
            continue
        pid, n = counts.most_common(1)[0]
        frac = n / max(1, tr.n_hits)
        out.append(Match(tr, pid if frac >= purity else None, frac))
    best: dict[int, Match] = {}
    for m in out:
        if m.pid is None:
            continue
        other = best.get(m.pid)
        if other is None or m.track.n_hits > other.track.n_hits:
            if other is not None:
                other.duplicate = True
            best[m.pid] = m
        else:
            m.duplicate = True
    return out


def is_primary(p: Particle, r_max_cm: float = 1.0) -> bool:
    """Charged, reaching the detector, made at a collision (not by a decay far away)."""
    return (p.final and p.charge != 0 and p.collision >= 0
            and (p.vx ** 2 + p.vy ** 2) ** 0.5 < r_max_cm)
