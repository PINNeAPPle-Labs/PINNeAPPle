# Hull resistance and hull fields: a FastPhysics-style surrogate, from geometry to a signed parecer

This guide builds the thing a shipyard builds when it says "eight hours of CFD, under a minute": a family of hulls, a
resistance case in OpenFOAM for each of them, a surrogate trained on those cases, and — the part that decides whether
anyone believes the number — a verification and validation record for both the CFD and the surrogate.

The reference for the goal is a shipyard's own account of doing it: Damen's *FastPhysics* predicts pressure, friction
and the wave pattern of a hull it never saw, with total resistance within 1.5 % at roughly 500 times the speed of the
CFD it learned from, and says in the same post that it does not replace CFD
(<https://www.linkedin.com/posts/damen-shipyards_navalarchitecture-cfd-machinelearning-activity-7284500000000000000>).
The shape of the claim — fields, resistance, speed-up, and an explicit statement of what it is not — is what this
guide reproduces, not the numbers, which belong to their data and their hull.

## What is here

| Piece | Where | What it is |
|---|---|---|
| The hull family | `pinneapple_simulation.naval.hull_form` | one analytic family of displacement hulls; the classical Wigley hull is its corner |
| The resistance case | `pinneapple_simulation.naval.ship_resistance` | interFoam free-surface case, run and read back: `Rt`, its pressure and friction parts, `Cp`/`Cf` on a fixed template, the wave elevation |
| The screening case | `pinneapple_simulation.naval.ship_double_body` | steady RANS on the hull mirrored at the waterline: minutes per case, `Ct = (1 + k) Cf`, no wave resistance |
| The study simulator | `pinneapple_autolab.domains.ship` | the family as a `Simulator` for the study framework (campaign, dataset, benchmark), on either route |
| The parecer | `pinneapple_autolab.domains.ship_verdict` | the VeriPhysics record of a run and of a surrogate: checks, references, provenance, status |
| The page | `pinneapple_autolab.domains.ship_figures`, `ship_report` | the pictures of a case (Cp, Cf, waves, history) and the self-contained dashboard with the 3-D scene and the parecer |
| The app | `apps/hull_studio` | the case built in conversation, run (or replayed), and shown in three panes |

Run it: `python examples/end_to_end/hull_resistance/02_studio_pipeline.py` writes the dashboard, the scene and the
dossier from a finished case without starting a solver; `01_cfd_campaign.py` is the campaign that solves.

## The geometry

The half-breadth is a product of a waterline curve and a section curve:

```
y(s, eta) = (B/2) * (1 - |s|^k)^a * (1 - eta^e)^(1/n),    s = 2x/L in [-1, 1],  eta = -z/T in [0, 1]
```

so `Cb = mean(W) * mean(S)`, `Cp = mean(W)` and `Cm = mean(S)` come out in closed form through the beta function, and
a design is described by what a naval architect reads directly: `L`, `L/B`, `B/T`, `Cb` and the Froude number. With
`k = 2, a = 1, n = 1, e = 2` the form is exactly the Wigley hull, `y = (B/2)(1 - s^2)(1 - eta^2)`, whose resistance
towing tanks have measured for eighty years — which is what makes it the validation case and not a design point.

```python
from pinneapple_simulation.naval.hull_form import HullForm

wigley = HullForm()                       # L 3 m, B 0.3 m, T 0.1875 m, Cb 4/9
assert wigley.check() == []               # watertight, outward, volume against cb L B T
V, F = wigley.surface()                   # closed triangulation, deck at the waterline included
```

Two honest limits of the family: no transom, no bulb, no flare, no skeg, and every form is symmetric fore and aft
(LCB amidships). Each is a parameter that costs its own geometry work.

## The case

`ShipResistance` writes a complete interFoam case from a hull and a speed: a background box with named outer patches
(inlet, outlet, atmosphere, bottom, two sides), the hull as an obstacle with prism layers, refinement on the hull and
over the wave zone, a stratified inlet (water below the level, air above — a uniform liquid inlet floods the domain and
the hull ends up submerged), scotch decomposition, and the read-back.

```python
from pinneapple_simulation.naval.ship_resistance import ShipResistance, qa_checks

sim = ShipResistance(speed=1.465, mesh="campaign", end_time=10.0, procs=8)
assert sim.check() == []                  # geometry, Froude range, run length
meta = sim.run("runs/wigley_fr27")         # mesh + solve + read back
print(meta["Ct"], meta["Cf"], meta["Cf_ittc57"], meta["wave_amplitude"])
print(qa_checks(meta))                     # what the number needs before it is used
```

The open boundaries follow the `DTCHull` tutorial of the same OpenFOAM installation
(`tutorials/multiphase/interFoam/RAS/DTCHull`), which is the recipe that holds a free surface in a tank: the inlet is
pinned to liquid, the outlet lets the mixture out at the phase mean velocity (`outletPhaseMeanVelocity`) while its
liquid fraction follows the phase height (`variableHeightFlowRate`), and the atmosphere fixes the *static* pressure
(`totalPressure`). Two failures found on the way are worth stating, because each produced a plausible-looking number:

- with a `p_rgh` boundary at the open sides, the outlet becomes a drain: the level falls, the hull ends the run out of
  the water and the resistance decays to zero — a still-water case, where the level must not move, is what detects it;
- with a step start, the impulsive start excites the longitudinal seiche of the tank (period `2L/sqrt(g h)`, seconds
  here): the level sloshes, the pressure integral swings by tens of times its own value and never settles. The inlet
  velocity is ramped over two seconds.

The resistance comes from the wall faces of the hull: the VOF solver's `p_rgh` turned into static pressure with the
local mixture density, plus the wall shear the wall function imposes on the first cell. The **deck is excluded**: it is
the waterline plane, it carries no water, and its no-slip faces would add a friction the ship does not have. The
coefficients use the closed-form wetted area of the form, not the discretised one.

| Mesh | Background cell | Surface level | Layers | Cells |
|---|---|---|---|---|
| `L0` | 0.60 m | 3 | 2 | about 76 000 |
| `L1` = `campaign` | 0.42 m | 4 | 3 | about 81 000 |
| `L2` | 0.30 m | 5 | 4 | about 150 000 |

## The parecer, which is the point

A number without its record is what gets a supplier asked "and how do you know?". `ship_verdict` assembles the
VeriPhysics record for a run:

```python
from pinneapple_autolab.domains.ship import BASELINE
from pinneapple_autolab.domains.ship_verdict import parecer_of_run

p = parecer_of_run(BASELINE, meta, out_html="runs/wigley_fr27/veriphysics.html")
print(p["status"], p["reason"])
```

The status is one of `validated`, `review required`, `unvalidated`, `failed`, and it is decided by the evidence, not
by this code:

- **checks** — mesh quality, `y+` inside the wall-function range, the resistance settled over the last third of the
  run, grid convergence when a second mesh exists. A check that could not be asked is recorded as *not run*, never as
  a pass. One mesh means the discretisation error is unquantified, and the document says so.
- **references** — the ITTC-57 friction line against the measured `Cf` (10 % band: a wall-function RANS answers the
  friction to a few percent, and a 3 % band around a flat-plate correlation would reject the run for being what it
  is), and a finer mesh for `Ct` (the declared 3 %). The bands are declared before the run, not widened after.
- **provenance, uncertainty, applicability** — the solver and its version, a digest of the case, the machine, the
  tolerances, the spread of `Rt` (a disagreement bar, explicitly uncalibrated) and the design ranges the campaign
  covers.
- **what is missing** — no independent towing-tank measurement exists for this parametric family; the only
  independent reference is the ITTC-57 line. The record says that rather than inventing one. `validated` also needs an
  authorised engineer's approval inside a documented scope: this code never writes it.

The same record exists for a surrogate (`parecer_of_surrogate`): its held-out error against the CFD dataset, the
coverage of its conformal interval, whether the queried design is inside the data's convex hull — and the statement
that its reference is a *numerical* one and not independent, because it learned the solver rather than the sea.

## Where this stands, measured

What works, and what was verified by running it:

- **the geometry**: watertight, outward, volume within 0.2 % of `Cb L B T` for every form of the family, Wigley exact
  at its corner (12 tests);
- **the case**: meshes clean (`checkMesh` OK, 98 548 cells on the campaign mesh, y+ 58-260 on 96 % of the hull),
  the level of the free surface holds, and the case costs about **200 s of solver time for 14 s of physical time on
  eight cores** — a design of experiments of tens of cases is an afternoon;
- **the friction**: early in the run the measured `Cf` lands on the ITTC-57 line within 7 % (0.00317 against 0.00341
  at Re 4.4e6), which is what a wall-function RANS on this mesh should give. Read again at t = 30 s of the same case,
  the same hull gives 0.00266, 24 % below the line: the friction of a tank that is still sloshing is not a settled
  number either, and the read-back now quotes `Cp` against the hydrostatic head so that the pressure field is not
  buried under `rho g z`;
- **the parecer**: it produces a filed document and a status, and on the runs done here the status is **failed** on
  `resistance_settled` — correctly.

What does not work yet, and why the parecer says failed:

- the **total resistance does not settle**. The domain is a rectangular tank with slip sides, a slip bottom and open
  ends; the longitudinal seiche of that tank (period `2L/sqrt(g h)` ≈ 5-7 s here) is excited at the start and does not
  decay within 30 s: the pressure integral swings ±40 N around a resistance of a few newtons, in a wave of period
  about five seconds that is still growing at t = 30 s. Every number of `Ct` produced so far is that seiche, not the
  ship. The checks refuse it, which is the point of the checks;
- the DTCHull tutorial of the same OpenFOAM, which is the reference for this setup, runs its case to `endTime 4000` —
  hundreds of ship lengths — before quoting resistance, and it is meshed far finer. Matching that with VOF is a
  campaign of hours per case, not minutes.

Both routes are now in place, because the trade-off between them is real and the answer is "both", in this order:

### The screening route: the double body

```python
from pinneapple_simulation.naval.hull_form import HullForm
from pinneapple_simulation.naval.ship_double_body import ShipDoubleBody

hull = HullForm()                                   # the Wigley corner, 3 m
case = ShipDoubleBody(hull, speed=hull.speed_for_froude(0.30), mesh="L1")
print(case.check())                                 # y+, Froude range, geometry, before any solver time
out = case.run("pin-runs/db-wigley", procs=8, log=print)
out["resistance"]      # Rt, Rp, Rv, Ct, Cf_field, Cf_ittc57, form_factor, y+ band coverage
```

The waterline is a plane of symmetry, so the hull is meshed **and its mirror image**, welded at the waterline
(`HullForm.surface_double_body`): no free surface, no wave resistance, no transient — a steady RANS that costs minutes.
The reference area is the wetted area, so `Ct` is the ship's coefficient and the form factor falls out as
`(1 + k) = Ct / Cf`, which is the number the ITTC-78 route needs (`Ct = (1 + k) Cf` with `Cf` from ITTC-57). What it
cannot give is the wave pattern, and above Froude ~0.35 the wave part dominates and the route stops being the one to
quote — `check()` says so before the run.

The mirror costs twice the cells compared with a `symmetryPlane` patch, and buys the case writer the whole
hull-crossing-the-plane special case: there is no freeboard to build and no patch to clip.

### The reference route: keeping the VOF free surface, and paying for it

The seiche that keeps `Rt` from settling is removed by an absorption zone at the outlet, not by waiting:

```python
from pinneapple_simulation.naval.ship_resistance import ShipResistance

sim = ShipResistance(mesh="campaign", end_time=60.0, damping=2.0, damping_length=0.15)
```

The zone is a Darcy sink written as `constant/fvOptions` (`explicitPorositySource`, selected **geometrically** so no
`topoSet` run or cellZone is needed before the solver); interFoam weights it by the liquid fraction, so it damps the
water and leaves the air alone. `d` has to be tuned on the mesh in use — start near `2/t_wave` and raise it until the
resistance history flattens; too strong and the zone reflects the wave back. It is off by default for that reason, and
`damping_length` is checked to be 0.02-0.5 L. The wave band around the hull is refined at the far level over the length
the waves occupy and one level coarser beyond it.

Both routes are the same family, the same checks and the same parecer; what changes is the physics the surrogate
learns, and the campaign should say which one it trained on.

### The page and the app

`examples/end_to_end/hull_resistance/02_studio_pipeline.py` reads a finished case back and writes a self-contained
dashboard: the figures, the resistance breakdown, the 3-D scene (`web_viewer(single_file=True)`, so it opens from
`file://`), the ValidationDossier and the next steps with their cost. It starts no solver, which is why it can be run
on a laptop while the campaign is still being planned.

`apps/hull_studio` puts the same thing behind a conversation: the case is built by describing it ("resistência de um
casco Wigley a Fr 0,27, quero ver a onda"), the app asks only for what is still missing, and the run comes back in
three panes — the 3-D scene, the page, the parecer. With `HULLSTUDIO_LIVE=1` it solves; without it, it replays a
recorded run, so the interface can be shown anywhere.

## References

- Wigley, W.C.S. (1941). *Calculated and measured wave resistance of a series of forms defined algebraically.* The
  family here is a generalisation of Wigley's form.
- ITTC (1957). Recommended procedure 7.5-02-03-01.4: `Cf = 0.075 / (log10(Re) - 2)^2`, the friction line the measured
  `Cf` is compared against.
- Damen Shipyards, *FastPhysics* (LinkedIn post, 2025): the claim this reproduces in shape — pressure, friction and
  waves predicted from a hull the model never saw, resistance within 1.5 %, hundreds of times faster, explicitly not
  a replacement for CFD.
- NAVASTO / NAVPACK, as presented by Autodesk (<https://blogs.autodesk.com/design-studio/2024/12/10/welcome-navasto/>):
  the same idea wrapped for designers — models trained on the customer's own data, real-time results in the design
  tool, with metrics that guide the iteration.
- DAKOTA / pyDAKOTA (<https://github.com/NLRWindSystems/pyDAKOTA>): the study driver kept apart from the simulator by
  a callback, which is the same separation this repository's `Simulator` protocol makes — and the vocabulary of
  design of experiments, surrogate-based optimisation and uncertainty quantification the campaign is described in.
