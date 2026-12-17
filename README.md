# spheretrack

A toy spherical collider detector, written from scratch in Python (standard
library only), to measure how efficiently a detector reconstructs what
happens in high-energy proton-proton collisions: tracks, vertices, decays and
neutral particles, with simultaneous collisions, cosmic rays and dead
channels in the way.

The generated truth is known exactly, so every reconstructed object can be
matched against it and every efficiency measured. The detector, the field,
the particles and all numbers are invented; the aim is a detector to study,
not a real experiment to imitate.

## What is here (v0.1.0)

**Detector geometry** (`spheretrack.geometry`). Every detector is a sphere
centred on the collision point, so particles leave through detector material
in every direction. The only openings are the two holes where the beam pipe
goes through. From the beam outwards:

| Element | Layout | Readout |
|---|---|---|
| Beam pipe | tube along the beam, r = 1 cm | material only; holes of r = 1.3 cm in every sphere |
| Silicon tracker | 5 spheres, r = 4, 7, 11, 16, 23 cm | cells of about 2 mm (theta) x 4 mm (phi) |
| Gas tracker (TPC) | spherical shell, r = 30 to 100 cm | 32 spherical pad rows of 270 x 135 pads, staggered from row to row |
| Electromagnetic calorimeter | spherical shell, r = 110 to 135 cm | 40 x 64 towers, scintillator readout |
| Field | ideal toroid around the beam | B = 1 T x (20 cm / rho), rho = distance from the beam, inside r = 200 cm |
| Cosmic cap | flat plate 250 cm above the centre, 4 x 4 m | 8 x 8 tiles |

The field lines are circles around the beam. A charged particle from the beam
line stays in its plane of constant phi and bends only in theta: positive
particles towards the +z pole, negative ones away from it. The momentum is
measured from how much the polar angle changes on the way out.

Every readout element has a channel id; points map to channels and channels
back to their centres. Runs can switch off a random share of the channels
(dead channels); in the TPC whole readout cards (one row, one phi pad, all
theta) fail at once.

**Particles** (`spheretrack.particles`): an invented catalogue. Charged:
arcon (0.14 GeV), berion (0.49), corvex (0.94). Neutral: glint (massless,
seen only by the calorimeter), noctis (0.94, invisible). Decaying neutrals:
duon (0.16, at once to two glints), zerion (0.55, c tau 3 cm, to an arcon
pair of opposite charge), lumbra (1.20, c tau 8 cm, to corvex and arcon of
opposite charges). The catalogue is checked: every decay conserves charge,
energy and momentum and its daughters weigh less than the mother.

**Collisions** (`spheretrack.generator`): proton-proton at sqrt(s) = 40 TeV;
a main collision plus a Poisson number of extra simultaneous collisions per
crossing, each at its own vertex in a compact region at the centre (sigma 1
cm along the beam). Negative-binomial multiplicity, a pseudorapidity plateau,
power-law transverse momenta, isotropic two-body decays boosted to the lab.
Each collision conserves charge (+2) and four-momentum (sqrt(s), 0, 0, 0)
exactly: what the produced particles do not carry goes to the beam remnants,
which continue unseen along the beam.

**Cosmic rays** (`spheretrack.cosmics`): an invented penetrating particle
(skyron) from the sky, cos^2 law around the vertical, power-law momenta. It
starts on the cosmic cap and crosses the detector top to bottom, every
sphere twice.

**Detector simulation** (`spheretrack.simulation`, `spheretrack.propagation`):
the field is not uniform, so charged particles are stepped numerically
(fourth-order Runge-Kutta) and every sphere they cross is found on the way;
neutral particles go straight. Multiple scattering in the beam pipe, the
silicon and the TPC gas, with a scattering scale invented for this toy world.
A hit in every cell crossed (efficiencies per layer, dead channels never
fire), merged when two particles share a cell; noise hits; calorimeter
deposits with an energy resolution, noise and a threshold; cap signals; a
trigger on the innermost silicon sphere or on the cosmic cap. Hits are
written sorted by channel, so their order says nothing about which particle
made them. Event files keep the measured data and the truth apart.

**Track reconstruction** (`spheretrack.tracking`, `spheretrack.fitting`),
from the measured hits only. Each hit is read as (sphere radius, theta, phi):

- cosmic pass, only when the cosmic cap fired: a gently curved path through
  the detector, collected along a road and checked against the lit tile;
- TPC pass: seeds of three hits with the same phi and a smooth theta,
  followed row by row inwards and outwards;
- extension of each TPC track inwards through the silicon spheres, with
  windows that open up for soft tracks;
- silicon pass on the hits left over, for soft tracks that turn back before
  the TPC;
- final fit: a straight line seen along the beam (phi0, d0) and the bending
  in the track's own plane (z0, dip angle lam0, and c, whose sign is the
  charge and whose size gives the momentum). The hit errors include multiple
  scattering: a deflection at one layer moves every hit behind it, so the
  hits share a covariance, handled without inverting a large matrix.

**Matching and evaluation** (`spheretrack.matching`, `spheretrack.evaluation`,
evaluation only): a track belongs to the particle that made at least 75 % of
its hits, otherwise it is a fake; a second track on the same particle is a
duplicate. `spheretrack reconstruct` prints efficiency and resolution by pT,
fake, duplicate and wrong-charge rates, pulls of the five track parameters
and the cosmic-ray results.

```bash
pip install -e ".[dev]"
spheretrack geometry --dead-fraction 0.01
spheretrack generate examples/generator_simultaneous.toml -n 200
spheretrack simulate examples/run_simultaneous.toml -n 50 -o events.jsonl
spheretrack reconstruct examples/run_default.toml -n 40
spheretrack reconstruct examples/run_default.toml -n 40 --eta-max 2.5
spheretrack reconstruct examples/run_many_dead.toml -n 40
spheretrack reconstruct examples/run_cosmics_only.toml -n 200
pytest -q
```

## First results

Efficiency for primary charged particles, by pT in GeV (`spheretrack
reconstruct`):

| Run | pT 0.05-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-1 | > 1 | Fakes | Duplicates |
|---|---|---|---|---|---|---|---|---|
| default, \|eta\| < 0.8 (40 crossings) | 0.28 | 0.86 | 0.99 | 0.99 | 1.00 | 1.00 | 6.6 % | 6.8 % |
| default, \|eta\| < 2.5 (40) | 0.35 | 0.77 | 0.93 | 0.98 | 0.97 | 0.93 to 1.00 | 6.6 % | 6.8 % |
| 3 simultaneous collisions, \|eta\| < 0.8 (12) | 0.18 | 0.82 | 0.96 | 0.96 | 0.98 | 1.00 | 12.8 % | 4.7 % |
| 3 % dead channels, \|eta\| < 0.8 (40) | 0.28 | 0.87 | 0.99 | 0.98 | 1.00 | 1.00 | 6.4 % | 5.6 % |
| 20 % dead channels, \|eta\| < 0.8 (40) | 0.17 | 0.80 | 0.91 | 0.96 | 0.98 | 1.00 | 7.8 % | 2.7 % |

What these say about the detector:

- below about 0.1 GeV the strong field near the beam (it grows as 1/rho)
  turns particles back before they cross four silicon spheres, so they are
  lost; this is the detector's low-momentum edge;
- forward particles are bent towards or away from the poles according to
  their charge, so the forward acceptance is not the same for both charges;
- most fakes are forward tracks that picked up hits of a neighbour, where
  many tracks share the coarse pads near the poles; they grow with the
  number of simultaneous collisions;
- momentum resolution sigma(pT)/pT is 4 % to 5 % between 0.2 and 2 GeV.

Pulls, (fitted - true) / error, width of the central 68 % (default run):

| pT (GeV) | q/p | phi0 | d0 | z0 | lam0 |
|---|---|---|---|---|---|
| 0.1 - 0.5 | 1.60 | 1.49 | 1.38 | 1.87 | 1.66 |
| 0.5 - 20 | 1.19 | 0.94 | 0.99 | 1.20 | 1.02 |

Above 0.5 GeV the errors are about right. Below, they are too small: the
multiple-scattering model uses straight lever arms and the lightest charged
mass, while soft tracks bend strongly and heavier ones scatter more.

Cosmic rays (cosmic-only run, 200 crossings): of the cosmics leaving at least
10 TPC hits above and 10 below the beam, 94 % are found as one track through
both sides and 3 % only as one half. In collision runs no collision track was
taken for a cosmic in the tests.

Speed: about 10 crossings/s simulated; reconstruction about 1 crossing/s
(3 simultaneous collisions: 0.9 crossings/s).

## The hard problem: reconstruction and its efficiency

Everything above exists so that reconstruction can be measured.
Reconstruction reads only the measured hits:

1. **Track finding and fitting** (first version done): from thousands of
   sorted hits per crossing, find the tracks and measure momentum and charge
   from the bending in theta. Still to do: honest errors for soft tracks,
   fewer fakes near the poles, tracks that cross the beam axis.
2. **Vertices**: find the collision vertices along the beam, separate the
   simultaneous collisions, and drop vertices too far from the centre.
3. **Decays**: pair opposite-charge tracks that meet away from the collision
   (zerion, lumbra) and pair calorimeter clusters (duon), and reconstruct
   the invariant-mass peaks. Displaced tracks do not stay in a plane of
   constant phi, so they need the full stepped model.
4. **Cosmic rejection**: cosmic tracks are already found when the cap fires;
   what remains is to decide which tracks to keep out of collision events.
5. **Efficiencies**: every reconstructed object is matched to its true
   particle (shared hits of the same particle id), so efficiency, fakes and
   resolution are measured separately instead of being mixed in a ratio of
   spectra.

## What is measured (pre-detector truth vs reconstructed)

Every quantity is written as a table (CSV and plain text) and drawn as a
plot (SVG written with the standard library), for each run: normal,
simultaneous collisions, cosmics only and dead channels.

| Group | Measurement |
|---|---|
| Spectra | Charged multiplicity and transverse-momentum spectra, generated and reconstructed |
| Spectra | Multiplicity response matrix (true vs reconstructed), used to correct the measured spectrum |
| Tracking | Efficiency against pT, eta and phi (dead channels show as holes in phi) |
| Tracking | Efficiency against multiplicity and number of simultaneous collisions |
| Tracking | Efficiency against eta separately for each charge (the toroid bends them to opposite poles) |
| Tracking | Fake and duplicate rates against pT and multiplicity |
| Tracking | Momentum resolution sigma(pT)/pT against pT, and pulls of the fitted parameters |
| Tracking | Charge misassignment against pT |
| Vertices | Collision-finding efficiency against the z separation between collisions |
| Vertices | Vertex resolution in xy and z |
| Decays | Invariant-mass peaks (zerion 0.55, lumbra 1.20, duon 0.16 GeV from two calorimeter clusters): position, width, efficiency |
| Decays | Decay reconstruction efficiency against decay radius |
| Calorimeter | Energy resolution for glints against energy |
| Trigger | Trigger efficiency against multiplicity |
| Cosmics | Fraction of cosmic tracks surviving the rejection |

## How success is checked

| Stage | Check |
|---|---|
| Geometry (done) | Spheres nested inside the field sphere; channel to centre and back gives the same channel; only the beam holes are open; field around the beam, falling as 1/rho |
| Generator (done) | Every collision conserves charge and four-momentum exactly; decays conserve charge, energy and momentum; flight lengths follow beta gamma c tau; multiplicity and shares match their inputs |
| Simulation (done) | Stepping matches the exact helix in a uniform field; in the toroid a particle keeps its phi and bends towards the pole that its charge picks; soft tracks turn back where the field says; only particles inside the beam hole escape unseen; dead channels never fire; cosmics cross both sides |
| Tracking (first version) | The track model follows stepped particles within 1.5 mm; exact tracks are fitted back; one clean track is found once with all its hits; reconstruction gives the same tracks with the truth removed; efficiency above 93 % for pT > 0.2 GeV, fakes below 8 %, duplicates below 12 %; pulls between 0.7 and 2.2 |
| Tracking (to do) | Pulls of width 1 at all momenta; fakes below 3 % with 3 simultaneous collisions; reconstructed spectra corrected with the response matrix and efficiency agree with the generated ones within statistical errors |
| Vertices and decays | Vertex positions within resolution; mass peaks at 0.16, 0.55 and 1.20 GeV |
| Cosmics | 94 % found whole (done); fraction of cosmic tracks kept in collision events below a stated target (to do) |
| Speed | Crossings per second measured at each multiplicity |

## Planned sessions

Each session starts from a failing check in the table above and ends when it
passes, with tests:

1. **Vertices**: find the collision vertices along the beam from the tracks,
   separate simultaneous collisions, drop vertices far from the centre;
   measure finding efficiency against the z separation and the resolution.
2. **Decays**: pair opposite-charge tracks meeting away from the collision
   (zerion, lumbra) and calorimeter clusters (duon); mass peaks, widths and
   efficiency against the decay radius.
3. **Cosmic rejection**: use the cosmic cap and the reconstructed cosmic
   tracks to keep cosmics out of collision events; measure what survives.
4. **Measurement tables and plots**: every quantity in "What is measured" as
   CSV and SVG for each run, the multiplicity response matrix, and the
   corrected spectra compared with the generated ones.
5. **Honest errors and fewer fakes**: bring every pull to 1 at low momentum,
   cut the fakes near the poles, and keep the speed acceptable.

## Provenance

All code was written from scratch for this project. Particles, masses,
detector dimensions, the field and the scattering scale are invented; the
physics used is textbook material.

## License

Apache-2.0
