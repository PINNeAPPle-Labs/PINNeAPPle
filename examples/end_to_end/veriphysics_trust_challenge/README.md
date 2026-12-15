# Looking right doesn't mean being right

An Ahmed body, one OpenFOAM reference, two surrogates that answer the same design — and a third question the evidence
does not reach. The point is not that Physics AI can produce a convincing field. It is that *convincing* is not a
criterion, and that a verification layer can say which of two fields a decision may rest on, with the evidence and the
numbers attached.

```
                       same geometry · same conditions · same camera
        ┌───────────────────────────────┐   ┌───────────────────────────────┐
        │            MODEL A            │   │            MODEL B            │
        │  POD-GP, every design the     │   │  POD-GP, the designs measured │
        │  campaign solved              │   │  before the separated band    │
        └───────────────────────────────┘   └───────────────────────────────┘
                        │                                   │
                        └──────────────► VeriPhysics ◄───────┘
                                   mass · continuity · momentum
                          pressure bounds · field-vs-scalars
                          reference agreement · validated domain
                        │                                   │
                  APPROVED                             REJECTED
                        │
                 and a third query → UNVERIFIED
```

## What runs here

| stage | what it does | needs |
|---|---|---|
| `01_reference_campaign.py` | solves the designs on this machine with the shared Ahmed simulator and keeps the **volume** (velocity and pressure on a fixed lattice), not only the skin: 14 maximin designs, the six measured slant angles, the repeatability probe and four reinforcement designs | OpenFOAM (`FOAM_BASHRC`), ~10-20 min per design on 4 ranks |
| `02_models.py` | builds the dataset, holds the measured slant sweep back, fits **A** and **B**, and measures both by k-fold cross-validation (the evidence the domain is built from) | minutes |
| `03_reference_quality.py` | re-solves nothing: pairs the local runs with the committed campaign, measures the reference's own reproducibility, and calibrates the thresholds on the **reference's** residual level | minutes |
| `04_scenarios.py` | the three decisions, and the fault campaign (five perturbations at five intensities) | minutes |
| `04b_fallback.py` | optional: solves the design model C was asked about, keeps the case, runs the physics linter on it, adds the measurement as evidence and decides again | one CFD run |
| `05_visuals.py` | the 2-D figures and the Blender stills, from the same JSON | Blender for the 3-D stills |
| `06_dashboard.py` | a local page: the three decisions side by side, the check table, and a query box that reruns the inference, the checks and the 3-D scene | — |
| `07_video.py` | the film (main cut, short cut, 9:16, 1:1, GIF, thumbnail) | ffmpeg |
| `08_report.py` | `results/report.html`, `report.md`, `evidence.zip` (SHA-256 manifest) and `experiment.json` | — |

```bash
export FOAM_BASHRC=/Volumes/OpenFOAM-v2606/etc/bashrc       # or /Applications/OpenFOAM-v2606.app/...
python examples/end_to_end/veriphysics_trust_challenge/01_reference_campaign.py --workers 3

python examples/end_to_end/veriphysics_trust_challenge/02_models.py
python examples/end_to_end/veriphysics_trust_challenge/03_reference_quality.py
python examples/end_to_end/veriphysics_trust_challenge/04_scenarios.py
python examples/end_to_end/veriphysics_trust_challenge/05_visuals.py
python examples/end_to_end/veriphysics_trust_challenge/06_dashboard.py --port 8130
python examples/end_to_end/veriphysics_trust_challenge/07_video.py --out ~/Downloads/veriphysics-trust
python examples/end_to_end/veriphysics_trust_challenge/08_report.py
```

`run_campaign.sh` starts stage 1 detached (it survives the shell that launched it); every stage is resumable and reads
what the previous one wrote, and a stage that did not run reads as "not measured" in the report.

## Reused, not rebuilt

| what | where it already was |
|---|---|
| the Ahmed body, its meshes, its validation curve and its simulator | `pinneapple_autolab.domains.ahmed` (`AhmedAero`, `field_vertices`, `template_faces`, `pressure_drag_from_cp`) |
| the OpenFOAM case writer and reader, the wall forces and the skin fields | `pinneapple_simulation.numerical_solvers.external_flow` (`ExternalFlow`, `CaseFields`, `FlowResult`) |
| the reference campaign and its committed records | `examples/end_to_end/ahmed_body` (84 runs, kept as the independent reference for the reproducibility study) |
| POD + GP / MLP / RBF field surrogates, GP scalars | `pinneapple_autolab.surrogates`, `pinneapple_autolab.study.dataset` |
| the mass-flux operator the checks use | `pinneapple_check.balances.grid_mass` (the operator `pinneapple check` applies to a stored field) |
| the check record, the statuses, the contract and its verdict | `pinneapple_veriphysics.check_record`, `contracts`, `findings` |
| the validated domain and its conservative assessment | `pinneapple_veriphysics.validated_domain` |
| relative L2, the field gates | `pinneapple_veriphysics.surrogate_gates` |
| the 3-D scenes, the Blender renderer, the browser viewer | `pinneapple_tools.visualization.studio` |

Two changes to the library were needed and are in the branch:

* `pinneapple_simulation/numerical_solvers/external_flow.py`: `CaseFields.wall` returned no `area`, which made
  `ExternalFlow.read` raise `KeyError: 'area'` after the solver had already run — every consumer of a solved case was
  broken. One key added, and the run that found it is the one in this example's campaign.
* `pinneapple_veriphysics/contracts.py`: the contract's alias table knew solid-mechanics and history-model checks and
  had no names for a flow field. Nine aliases were added (`mass_conservation`, `continuity`, `momentum_balance`,
  `pressure_bounds`, `wall_condition`, `field_scalar_consistency`, `reference_field`, `reference_drag`,
  `validated_domain`) so a contract can require them.

Everything else in `vp_trust/` is the assembly: the sampling lattice, the check battery, the three scenarios, the
figures, the film and the page.

## What the decision is made of

Every check is a `CheckResult`: the value, the threshold, the unit, what it measured and the evidence behind it. The
thresholds live in `configs/challenge.json` **with the evidence each came from**, and `03_reference_quality.py` raises
a threshold to twice the level the *reference itself* leaves if the declared one would be tighter than the reference's
own discretisation — calibrated on the solver's fields, before any model is judged. The result is written to
`results/tolerances.json` and frozen.

The verdict comes from `PhysicsContract`, not from this example: a required check that failed rejects; a required check
that did not run leaves the case inconclusive (`UNVERIFIED`), never a pass; a query outside the validated domain is
`conditional` unless a check actually fails. The three states are the package's `accepted` / `rejected` /
`inconclusive`, rendered as APPROVED / REJECTED / UNVERIFIED.

## What it decided

The three answers, from `results/scenarios.json`. Every number below was written by a stage; none is quoted from
anywhere else.

| | design | verdict | why |
|---|---|---|---|
| **A** — POD-GP on every measured design | 14.97° / 0.034 m / 49.4 m/s | **APPROVED** | CD 0.2486 against 0.2551 (2.5%), field 2.1%, every conservation and consistency check inside its threshold, and the validated domain covers the design |
| **B** — the same family on the separated-slant half only | the same design | **REJECTED** | CD 0.3112 (22.0% off) while its *velocity field* is 2.6% from the reference — it looks right — and its pressure field contradicts its own CD_pressure by 32.2% |
| **C** — model A on a design nobody measured | 0.0° / 0.08 m / 60 m/s | **UNVERIFIED** | every check that needs no reference passes; the reference checks cannot run and the domain has no measured company within one design spacing — absence of evidence, which is not a violation |

The comparison is one design, one geometry, one camera. What separates A from B is not how the field looks: both are
smooth, both are plausible, and their streamlines differ by a few percent. What separates them is what the evidence
says about them.

**Then the fallback ran** (`04b_fallback.py`). Model C's design had never been measured, so the pipeline asked the
solver for the number instead of guessing: the case was solved (307 s), sampled on the same lattice and
put back into the domain. The measurement is CD 0.2716, the model had said 0.2687
(1.1% off), and the verdict moved from *unverified* to
**approved** — with the new run as the evidence that let it. The physics linter also ran on the case itself and found
one warning (the moving road, which is the right boundary condition for this case and undeclared to the linter) and
one error (the continuity residual of the solver's own field, 1.4 %, above the linter's 1 % default): the reference is
checked by the same tool the predictions are, and it does not come out perfect either.

## The decisions the run forced

Four things had to be decided while running it, and all four are recorded with the reason rather than the result:

* **The validated-domain radius is one design spacing of the *planned* campaign** (`campaign.doe` points only), not of
  every design that happens to be measured. The first rule — two spacings — was written before any verdict and then
  showed its own flaw: in a three-dimensional box twice the median spacing reaches most of the cube, so every query
  inherited the failure of the worst design near it and 15 of 20 measured designs failed their own coverage test. One
  spacing is what "local" means at this density. No tolerance changed with the correction, and A and B are decided
  identically under either radius — only the word *supported* rests on it. Both radii and the counts are in
  `results/models.json`.
* **Model B is the surrogate that only saw the separated-slant half** (slant ≥ 20°). The first version trained it on
  "everything measured before the high-slant band", which turned out to fail at the *high* end of the envelope — where
  the validated domain correctly refuses to certify anything, because the RANS reference itself is 47 % from the wind
  tunnel at 35°. A failure that lands outside the domain cannot test the domain. Trained on the separated half, B fails
  in the attached regime, inside the domain, which is the failure the checks have to catch.
* **The wall-velocity check is not decided on the lattice.** A no-slip condition is a condition on the surface, and the
  sampling lattice has no point on it: the first fluid cell is centimetres away, outside the boundary layer, so a
  velocity of order U∞ there is correct and says nothing. The check is therefore reported as *not run* with that reason
  (`results/scenarios.json`), it is not in the contract's required set, and the wall condition is verified where it can
  be — on the solver's own mesh, through y+ and the no-slip patches of the case.
* **Four reinforcement designs were solved** (10° / 20° at two clearances around the query design) after the first
  domain assessment found a single measured design within one spacing of it. They are evidence only: the query design
  is never in training. This is the fallback mechanism of the challenge exercised on a real gap, and it is why the
  domain can certify the design A is asked about.

## What the checks cannot see

The fault campaign (`results/faults.json`) injects five perturbations at five intensities into a good prediction —
always labelled as an injection, never presented as a model failure — and measures what fires. Noise is caught at every
intensity, a global speed scaling at 40 %, and blur, a wake fill and a constant pressure bias at none. Those blind spots
are real and are not fixed by loosening anything: a volume-averaged field comparison dilutes a structural error confined
to the wake, a constant pressure bias differentiates away in the momentum equation and integrates to no net force on a
closed body, and smoothing preserves the equations. The report says so; the checks that do fire are the ones the
demonstration rests on.

## Honesty rules this example follows

* **Perturbations are labelled.** Scenario B is a *model* failure — a surrogate trained on less evidence — and the
  fault campaign says so in every row: it injects perturbations into a good prediction to measure what the checks can
  see, and never presents one as a spontaneous model failure.
* **Out of domain is not wrong.** Model C's design has no reference run; the verdict is `UNVERIFIED` unless a physical
  check fails on the prediction, and the stage that solves it afterwards reports what the evidence said, including when
  it says the prediction was wrong.
* **No metric without a measurement.** Every number in `results/report.html` was written by a stage from a file; the
  film, the figures and the page read those files and cannot say anything else.
* **The reference is not truth.** Its own reproducibility (same designs, another machine, another compiler) and its
  own residual level on the sampling lattice are measured and reported, and the predictions are judged against them.

## What is committed, and what is not

`results/` holds the JSON, the figures and the report; `_runs/` (the OpenFOAM cases, the volume fields and the fitted
pipelines) is not committed — it is tens of gigabytes of intermediate data, and the scripts regenerate it. The videos
are written to `~/Downloads` by default: twenty megabytes of film in a git history is not a review artefact, and the
scripts that make it are.

## Limitations, stated

Steady RANS with wall functions does not reproduce the drag peak just below 30° — a documented limitation of the model,
and the reason the separated-slant band is where model B breaks; the volume surrogate rests on the designs solved in
stage 1, not on the full committed campaign, because the committed campaign kept the skin field and the coefficients
but not the volume; conservation and momentum residuals are necessary conditions that a smooth field can satisfy while
being wrong (the fault campaign measures exactly that); and an approval is a documented judgement for the declared use,
not a proof of validity.
