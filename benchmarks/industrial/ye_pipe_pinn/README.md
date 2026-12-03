# Ye et al. (2024): transient pipe-network state from two pressure sensors

[Paper (CC BY)](https://doi.org/10.1016/j.watres.2024.121648) · Water Research 257 (2024) 121648 ·
Jiawei Ye, Wei Zeng, Nhu Cuong Do, Martin Lambert · [Tracking issue](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/3150)

A PINN reconstructs the pressure heads and flows of a whole pipe network from head readings at two
of its nodes. The network's topology enters the loss as the incidence matrix of an elastic water
column (EWC) model, so one network output vector holds every flow and every node head at one
instant, and the physics residual is that ODE system evaluated by automatic differentiation.

## What this reproduction claims, and what it does not

**Methodological replication, simulation reference.** The paper's dataset is *"made available on
request"* (its own data statement), so the reference is regenerated here with the method the
authors used to make theirs — the method of characteristics (MOC) — at the paper's time step. Every
number below therefore measures *our* PINN against *our* MOC. It is the comparison the paper
reports, on a reference built from the same published parameters, but it is not a rerun of the
authors' files and no claim of bitwise agreement is made.

**In scope:** the 7-pipe numerical case of §3.1 — the EWC discretisation study of Table 1, the
head reconstruction of Table 2 at the paper's three noise levels, and the sensor placement
(nodes 1 and 4, head only, no flow data).

**Out of scope, and why:**

- the 19-pipe case of §3.2 — a second network; the machinery here takes any topology, but the run
  is not part of this benchmark;
- the laboratory experiment of §4 — the experimental traces are not published, and a reproduction
  cannot invent a validation experiment;
- the authors' training budget — 1,000,000 Adam steps then 50,000 L-BFGS-B steps, around 12 h on a
  GTX 1080 Ti. This run uses the reduced budget recorded in `RESULTS.md`.

## The network and its parameters (paper §3.1.1, Fig. 2a)

| Quantity | Value |
|---|---|
| Topology | reservoir 6 → P1 → node 1 → P2 → node 2 → P3 → node 3 → P4 → node 4 → P5 → reservoir 7; P6 joins nodes 1 and 5, P7 joins nodes 5 and 2 |
| Reservoirs | 50 m upstream, 48 m downstream |
| Pipes | 50 m long, 0.2 m internal diameter, a = 1000 m/s, f = 0.012 (all seven) |
| Demand | at node 3, opening from zero; Fig. 2b |
| Sensors | nodes 1 and 4, pressure head only |
| MOC reference | ΔT = 0.00125 s, 4000 steps over T = 5 s (40 reaches per pipe, Courant 1) |
| EWC model | 3 elements per pipe → 21 elements, 19 heads, 40 states |
| Network | 12 layers (input + 10 hidden × 60 + output), tanh, 39,160 parameters |
| Loss | `L = L_data + w_y L_ODE`, `w_y = 1`; the momentum equation of the element fed by reservoir 6 and the continuity equation at node 3 are excluded (unknown reservoir level, unknown demand) |

## What moved, and why

Three departures, all recorded in `RESULTS.md` with their effect:

1. **The demand curve is digitised from Fig. 2b** (`demand_digitized.json`, axes calibrated on the
   figure frame, ~1400 samples). The area schedule of the authors' orifice is not published, so the
   demand is applied as a prescribed nodal outflow rather than as a pressure-dependent orifice. The
   consequence is visible and is reported: the head swings of the regenerated reference are smaller
   than those of the paper's Fig. 3 (see `RESULTS.md`).
2. **The residual weights are balanced, not taken from eq. (11) as printed.** Eq. (11) weights each
   residual by one over the squared range of its variable; on this network that leaves the ODE term
   about 400 times the data term at initialisation, the sensors are ignored and the run does not
   learn. `--weighting eq11` reproduces that behaviour; the default `auto` keeps the relative
   scaling between flow and head residuals and balances the total against the initial data loss.
   The paper itself reports selecting its weights by sensitivity analysis.
3. **Reduced training budget** — see `RESULTS.md`. Timing is local CPU, not a speed claim.

## Reproduce

```bash
python benchmarks/industrial/ye_pipe_pinn/run.py --out /tmp/ye-pipe --noise all --discretisation-study

python -m pytest benchmarks/industrial/ye_pipe_pinn/test_network.py -q
```

`run.py` writes `results.json`, `figures/*.png` and a reloadable artifact with its model card
(`model/pinn_pipe_network.pt`, `model/card.json`, SHA-256 and the reload parity check). Nothing
downstream is downloaded: the reference is generated locally and the only external input is the
digitised demand curve committed here.

## Checks

`test_network.py` holds the physics, not the metrics: the Darcy-Weisbach head loss of every pipe in
the steady state, flow balance at every junction, a steady network that stays steady, the
characteristic impedance of the first step after a demand change (`Δh = -B ΔQ / 2`), the Courant-1
grid at the paper's ΔT, the EWC state count the paper reports, and that refining the EWC brings it
closer to the MOC.
