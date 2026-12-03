# Results — Ye et al. (2024), 7-pipe network

Status: **incomplete, stopped deliberately.** The physics side is implemented and verified; the
network side is implemented and runs, but no training pass reached the paper's accuracy, and no model
artifact met the bar to be kept. Everything measured is below, with the runs that produced it.

| What | State | Evidence |
|---|---|---|
| Full text and protocol | read (CC BY, repository copy) | `README.md`, the parameter table |
| MOC reference | implemented, verified against theory | `test_network.py` (12 checks, pass) |
| EWC model the PINN embeds | implemented, 40 states as the paper reports | `test_network.py::ElasticWaterColumn` |
| Demand at node 3 | digitised from Fig. 2b | `demand_digitized.json` |
| PINN | implemented, trains, **below the paper's accuracy** | §"The network arm" below |
| Independent checks | implemented, **fail on the partial model** | `checks.py`, §"Checks" |
| Model artifact | not kept — see §"Artifact" | — |
| 19-pipe case (§3.2), laboratory arm (§4) | out of scope | `README.md` |

## The reference

The paper trains and scores against its own MOC simulation; its data statement is *available on
request*, so the reference is regenerated here from the published parameters at the paper's time step
(ΔT = 0.00125 s, 40 reaches per pipe, Courant 1, 4001 samples over T = 5 s).

The solver is checked against the physics rather than against the paper's figure:

- a demand step of 0.01 m³/s at node 3 drops the head by **16.229 m** on the first step, and the
  characteristic impedance predicts `-B ΔQ / 2 = -16.229 m` — exact;
- every pipe of the steady state satisfies Darcy-Weisbach to 1e-8 m;
- a network held at its steady demand does not move over 200 steps (max drift < 1e-9 m).

Regenerated head envelope at the junctions (m), from `figures/fig_reference_vs_paper.json`:

| | node 1 | node 2 | node 3 | node 4 | node 5 |
|---|---|---|---|---|---|
| min | 41.25 | 39.89 | 38.29 | 41.99 | 38.89 |
| max | 57.16 | 58.08 | 56.21 | 52.82 | 59.08 |

**Where this differs from the paper's Fig. 3, and why.** The published MOC swings between roughly
28 and 65 m at node 1; this reference swings between 41 and 57 m. The cause is the demand's opening
speed, which the figure does not resolve and whose orifice area is not published. Playing the same
digitised curve five times faster gives **26.3–72.4 m at node 1, 18.5–82.5 m at node 2, 17.5–79.8 m
at node 4** — the paper's range. `run.py --demand-speed` reproduces it. The shape and phase match;
the amplitude is a function of an unpublished input, and that is stated rather than tuned away.

The comparison figure: `figures/fig_reference_vs_paper.png` (the published Fig. 3 above, this
reproduction below, same nodes and axes).

## The EWC model

Three elements per pipe give **21 elements, 19 heads (5 junctions + 14 element interfaces) and 40
states** — the count the paper reports. Excluding the momentum equation of the element fed by
reservoir 6 and the continuity equation at node 3 (unknown upstream level, unknown demand) leaves 38
equations in the loss. The paper reports 42, which counts the two reservoir levels as states; here
they are boundary values, never unknowns.

Discretisation study, EWC against the regenerated MOC (relative L2, %):

| elements per pipe | elements | flow (this / paper) | head (this / paper) |
|---|---|---|---|
| 1 | 7 | 0.56 / 7.2 | 1.88 / 2.6 |
| 3 | 21 | 0.40 / 1.5 | 1.24 / 0.4 |
| 5 | 35 | 0.34 / 0.7 | 1.04 / 0.2 |

The coarse scheme lands close to the published head error (1.88 against 2.6 %) and both fall with
refinement, which is the behaviour Table 1 reports. The exact numbers differ: the paper does not
publish its L2 definition (state-point or full field), and its reference has about twice the
amplitude of this one. Reported as agreement in order and trend, not as a match.

## The network arm

Architecture as published: 12 layers (input + 10 hidden × 60 + tanh + output), **39,160 parameters**,
one input (time), 40 outputs (21 flows + 19 heads), data loss on the heads at nodes 1 and 4.

Two runs were made, both stopped short of a result:

| run | budget | L2 at nodes 2 / 3 / 5 (%) | average | paper |
|---|---|---|---|---|
| eq. (11) weights | 1,500 Adam + 150 L-BFGS | 9.03 / 7.83 / 9.94 | 8.94 | 2.83 |
| balanced weights | 1,200 Adam, no L-BFGS | 6.61 / 5.80 / 7.28 | 6.56 | 2.83 |

A production run (12,000 Adam + 800 L-BFGS) was started and stopped at the user's request before it
reported; its loss was still falling when it was killed. **No claim of reproduction is made.** The
paper's budget is 1,000,000 Adam steps then 50,000 L-BFGS-B steps (about 12 h on a GTX 1080 Ti); this
machine is CPU-only at roughly 0.3 s per step, which puts that budget at days, not hours.

One finding worth keeping: with the paper's eq. (11) weights as printed, the ODE term starts about
**400 times** the data term (4382 against 10.6), the sensors are effectively ignored and the error
stays at the initial value after 1,500 steps. Balancing the two — same relative scaling between flow
and head residuals, total matched to the initial data loss — is what makes the run learn at all.
That is why `--weighting auto` is the default and `--weighting eq11` exists; the paper reports
selecting its weights by sensitivity analysis rather than using (11) as printed.

## Checks

`checks.py` asks the finished model the questions its loss never asked — in particular the demand at
node 3, whose continuity equation was excluded from training. On the balanced-weights run:

| check | result | measured |
|---|---|---|
| artifact reloads and predicts finite values | **pass** | — |
| mass balance at the constrained nodes | **fail** | 6.1 % of the flow scale (tolerance 1 %) |
| demand at node 3 implied by the predicted flows | **fail** | L2 107 %, correlation −0.27 against the demand that drove the reference |
| extremes at nodes 2 / 3 / 5 | **fail** | worst peak error 5.38 m (tolerance 5 m) |
| physicality (positive heads, finite fields) | **pass** | heads 41.6–56.2 m |

The checks do their job: a partially trained network passes physicality and fails everything that
requires the fluxes to be right. They are the reason the result above is reported as incomplete rather
than rounded up.

## Artifact

`run.py` writes `model/pinn_pipe_network.pt` with a model card carrying the SHA-256 and a reload
parity check. **None is committed**: the only artifacts produced so far sit at 6.5 % average L2 with
three of five checks failing, which is not a model worth keeping in the repository. The writer and the
checks stay, so the artifact can be committed by the run that reaches the published accuracy.

## What it would take to finish

1. A training budget on a GPU, or a longer CPU night at the published architecture.
2. A decision on the demand: pressure-dependent orifice (as the paper's Fig. 2b caption says) versus
   the prescribed outflow used here — the amplitude of the reference depends on it.
3. The 19-pipe case (§3.2) with the same machinery, and the laboratory arm (§4) only if the authors
   release the measured traces.
