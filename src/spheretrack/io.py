"""Event files, one JSON object per line.

``measured`` holds only what the detector records (hits by channel with
their positions, calorimeter towers, cap signals, trigger) and is
all that reconstruction may read. ``truth`` holds the generated particles,
collisions and the labels of every hit, for measuring efficiencies.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterator

from .generator import Collision, Particle, Truth
from .simulation import Event, Hit


def _key(ch: tuple) -> str:
    return ",".join(str(i) for i in ch)


def _unkey(key: str) -> tuple:
    return tuple(int(i) for i in key.split(","))


def to_dict(ev: Event) -> dict:
    return {
        "event": ev.number,
        "measured": {
            "silicon": [[*h.channel, round(h.x, 4), round(h.y, 4), round(h.z, 4)] for h in ev.silicon],
            "tpc": [[*h.channel, round(h.x, 3), round(h.y, 3), round(h.z, 3)] for h in ev.tpc],
            "calorimeter": {_key(k): round(v, 4) for k, v in ev.calorimeter.items()},
            "cap": {_key(k): round(v, 4) for k, v in ev.cap.items()},
            "triggered": ev.triggered,
        },
        "truth": {
            "collisions": [asdict(col) for col in ev.truth.collisions],
            "particles": [asdict(p) for p in ev.truth.particles],
            "silicon_labels": ev.silicon_labels,
            "tpc_labels": ev.tpc_labels,
            "calorimeter": {_key(k): round(v, 4) for k, v in ev.calorimeter_truth.items()},
        },
    }


def from_dict(data: dict) -> Event:
    m, t = data["measured"], data.get("truth", {})
    parts = []
    for p in t.get("particles", []):
        if p.get("decay_vertex") is not None:
            p = {**p, "decay_vertex": tuple(p["decay_vertex"])}
        parts.append(Particle(**p))
    colls = [Collision(**{**c, "remnant_p4": tuple(c["remnant_p4"])}) for c in t.get("collisions", [])]
    return Event(
        number=int(data["event"]),
        silicon=[Hit(tuple(r[:3]), *r[3:]) for r in m["silicon"]],
        tpc=[Hit(tuple(r[:3]), *r[3:]) for r in m["tpc"]],
        calorimeter={_unkey(k): v for k, v in m["calorimeter"].items()},
        cap={_unkey(k): v for k, v in m["cap"].items()},
        triggered=bool(m["triggered"]),
        truth=Truth(colls, parts),
        silicon_labels=t.get("silicon_labels", []),
        tpc_labels=t.get("tpc_labels", []),
        calorimeter_truth={_unkey(k): v for k, v in t.get("calorimeter", {}).items()},
    )


def write(path: str | Path, events) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for ev in events:
            fh.write(json.dumps(to_dict(ev), separators=(",", ":")) + "\n")
            n += 1
    return n


def read(path: str | Path, measured_only: bool = False) -> Iterator[Event]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                data = json.loads(line)
                if measured_only:
                    data.pop("truth", None)
                yield from_dict(data)
