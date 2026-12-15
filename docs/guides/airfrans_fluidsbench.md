# AirfRANS → FluidsBench: a submission campaign you can run again

`pinneapple_simulation.pipelines.airfrans_benchmark` takes the public AirfRANS release, fits a coordinate network, and
drives the FluidsBench participant workflow until a validated result package exists. It is the same experiment every
time: the dataset and the scoring support are fixed by the benchmark, the model and the budget are recorded, and the
metric values come from the benchmark's own evaluator.

```bash
python -m pinneapple_simulation.pipelines.airfrans_benchmark all spec.json work/airfrans-full
```

```json
{
 "dataset_root": "…/airfrans/Dataset",
 "support_root": "…/support/airfrans",
 "checkout": "…/fluidsbench-submission",
 "store_dir": "…/store",
 "submission_id": "pp-coordinate-net-full-v1",
 "split_id": "full",
 "training": {"train_cases": 640, "epochs": 30, "physics_weight": 0.0}
}
```

## The four stages

| stage | what it does | what it needs |
|---|---|---|
| `prepare` | extracts every case of the release into the feature store, one `.npz` per case, `parallel=4` by default | the pinned AirfRANS/VTK stack (`airfrans==0.1.5.1`, `pyvista==0.48.4`, `vtk==9.6.2`) |
| `train` | fits the network on one split's training cases and writes `model.pt` + `training.json` | a store |
| `predict` | runs it over the official test cases and packs `<entry>/predictions/<case>.npz` | a store, weights |
| `submit` | writes the entry and the package configuration, then runs the benchmark's `validate-entry` → `evaluate-entry` → `package` → `verify-package` → `validate_submission.py`, and finally re-checks the package and recomputes the domain metrics | the three paths, and the participant interpreter for the benchmark's tools |

Every stage is resumable: an existing store, run directory or entry is reused. `store_dir` can point at a shared store,
because the extraction is the expensive stage and every campaign on the same release reads the same arrays.

## What the model is, exactly

Eleven input channels per point: `x/c`, `y/c`, the AirfRANS signed distance divided by the chord and its signed
logarithm, the wall normals, the surface flag, the unit freestream vector (the case's angle of attack) and `log|U∞|`.
Three outputs, scaled by the freestream: `u/U∞`, `v/U∞`, `p/U∞²`. A point-wise MLP of four SiLU layers (256 wide by
default), fitted with AdamW on sampled points — a quarter of every sample comes from the wall and the boundary-layer
band, because that is where the wall-derived metrics are read.

`physics_weight > 0` adds two differentiable residuals: no penetration on the airfoil wall, and Bernoulli's relation in
the outer domain. Measured on the full split, that trade is small and in one direction: field errors up by about 1 %
relative, wall shear down 12 %, `|Cd R²|` down 32 %, `overall_score` 28.49 → 28.55.

## The wall-aware variant, and why it exists

The benchmark never reads a submitted wall shear or a submitted force coefficient: it re-integrates both from the
submitted velocity and pressure, through the point-based velocity gradient at the surface nodes. Measured on the plain
coordinate network, the wall velocity — which must be exactly zero — came out at 3.7 % of `U∞`, the first mesh cell of
the release sits at `y⁺ ≈ 0.2`, the reconstructed viscous drag came out 5.6× the reference value, and 73 % of the
pressure-drag error sat ahead of 10 % chord. No amount of capacity fixes that; the field near the wall is wrong by
construction.

`WallAwareNet` addresses it with three additions:

- **an exact no-slip wall layer**, `U = A(d)·U_outer + (1−A(d))·s·d` with `A(d) = 1 − exp(−(d/λ)²)` and `λ` the
  viscous-sublayer height. The wall value is zero by construction, and the first derivative at the wall *is* the slope
  the evaluator reconstructs. Blending the true field into this layer with `du_t/dd = +τ_w/ν` reproduces the evaluator's
  wall shear to 0.85–1.7 % on two cases;
- **a separate wall network**: the slope is predicted by its own small MLP over the raw point channels, not by a head on
  the shared trunk. Measured three ways on the wall slope — linear probe 74 %, standalone MLP 60 %, head on the trunk
  330 % — the trunk smooths away exactly the near-wall detail the readout needs;
- **a per-case shape descriptor**: the airfoil's upper and lower surfaces on 32 chord bins, 64 channels. A point-wise
  network cannot tell two airfoils apart at the same location, and that ambiguity is worth 75.7 % → 42.1 % on a
  nearest-neighbour probe of the wall slope.

`WallSpec` / `train_wall` fit it with three objectives: the data term, a robust relative squared error on the wall
slope, and the squared error of the drag and lift reconstructed from the predicted curve through
`wall.curve_coefficients` — the evaluator's own polyline quadrature, reproduced to five decimals against
`Simulation.force_coefficient` and asserted in `tests/test_airfrans_benchmark.py`.

Two properties of the *objective* had to be measured rather than assumed, because both look like a capacity problem
and are not:

- **the gradient clip has to be per group.** `clip_grad_norm_` over every parameter measures ~140 at initialisation —
  the force term dominates the trunk — and its 0.007 scale factor landed on the slope head too, training it at 1/140 of
  its learning rate. The head then could not fit its own training cases (356 % relative error on the training set) while
  the same readout trained alone reaches 6 %. `clip_wall_gradients` clips the trunk and the readout against separate
  norms;
- **the relative error has to be flattened on the median, not the RMS.** The wall slope has rms 26 500 and median
  6 500, the top 1 % of nodes carrying 39 % of its energy. A floor on the RMS (or none) turns the term into a
  tail-weighted MSE: the training error falls to 3–13 % while the held-out error *rises* to 970–1 240 % and the
  predicted magnitude runs to 3.6× the truth. Five reductions on one fixed slice, 60-case held-out set: the median floor
  is the only one that keeps improving, ending at 145 % against 970 %.

Neither of those fixes moved the wall shear on the holdout, and neither did removing the force term or detaching the
readout from the data term. What did move it is taking the magnitude *out of the network*: `slope_prior=True` has the
readout predict a log-correction to `flat_plate_slope`, the turbulent flat-plate skin friction `Cf = 0.0576 Re_x^{-1/5}`
at the predicted edge speed. The untrained law already sits at 168 % relative error with a magnitude ratio of 1.08, and
on the 20-case `full` holdout the trained model reaches **38.5 %** wall shear against 43.5 % for the entry without it,
with `Cd R²` moving from −5.03 to −1.88. Two unit traps are worth remembering: the freestream channels travel as a unit
direction and `x_over_chord` is dimensionless, so the law has to be fed metres per second and metres (without the inlet
factor it comes out a thousand times short and training diverges), and standardising the readout on wall nodes sends a
far-field row to a huge z-score, which the exponent then turns into an inf — both the z and the correction are clamped.

**What the wall shear actually measures, found the hard way.** Splitting the budgets — freeze the readout and fit the
field, then freeze the field and refit the readout — gives the best near-wall numbers of the campaign (wall shear
43.5 % → 30.9 %, `Cd R²` −5.03 → −0.97 on the 20-case holdout) but costs field accuracy (velocity 4.31 % → 5.80 %).
The informative part is the pattern: the wall shear is a property of the *pair* (field, readout), not of the readout.
Freezing the readout while the field trains keeps the near-wall layer consistent with the law by construction and is
what buys the gain; refitting the readout afterwards changes almost nothing (30.9 → 29.6), and refitting it on a trunk
that was trained with a *co-adapting* readout makes it much worse (38.5 % → 75.4 %), because the readout then disagrees
with the field it sits in. Chasing the readout's own slope error is therefore the wrong lever, which is worth knowing
before spending another run on it.

On the `full` split this takes `overall_score` from 29.44 to **63.20** (field components 16.09 %/758.6 %/12.15 %/34.41 %
→ 2.93 %/78.7 %/4.49 %/3.66 %, Cl R² 0.988 → 0.9995, profile R² 0.782 → 0.968, `field_score` 0 → 58.03).

**Where the last twelve points came from.** Splitting the budgets — the field trained with the readout held at the law,
then the readout refitted once on that frozen trunk — is what carries the rest: 63.20 → 65.26 when the field gets 28
epochs instead of 14, → 70.07 when the readout is refitted on the frozen trunk, → 72.50 when the refit's loss is tilted
towards the leading edge, → **75.44** when the tilt is the square of the chord distance (`1 + 2(1 − x/c)²`), which
concentrates it on the first percent of chord where the slope the evaluator integrates varies fastest. The tuning of
that readout is closed by measurement: a cubic weight (29.9 % wall shear) and 24 epochs (26.8 %) are both worse than the
quadratic at 16 on the same holdout. The same recipe refitted from scratch in the AoA regime gives **67.24** there (from
55.01), with `Cd R²` +0.702, the best drag of the campaign in any split.

**The residual wall-shear error is a shape error, not a magnitude one** — measured, because it decides whether the next
run should calibrate or should redesign. The per-case distribution of the packaged entries is uniform (on `full`: mean
36.95 %, median 36.45 %, p90 49.2 %, and the ten worst cases carry 8.3 % of the sum; on AoA: mean 48.71 %, median
48.83 %, the ten worst 8.0 %), so it is not a tail. Weighting every case by its own least-squares scale — the best any
calibration could do per case — takes the mean per-case error from 32.67 % to only **28.13 %** on `full` and from
32.80 % to 23.79 % on AoA, and a single constant shared by all cases makes it *worse* than doing nothing (33.05 % and
31.34 %). The magnitude is barely biased on `full` (mean scale 1.025) and drifts case to case (σ 0.20–0.28). So the
traction is roughly the right size and the wrong shape, which is why no scale, no per-case normalisation and no
re-weighting of the readout's loss has moved it: what is left is how the shear is distributed along the surface.
`campaign/diag_wall_scale.py` reproduces the measurement on any checkpoint and case list.

**And the field does not set it either.** Doubling the near-wall sampling (`wall_fraction` 0.25 → 0.50, nothing else
changed, same split, same seed, same two stages) makes the field 2.5× worse — velocity 3.13 % → 7.96 %, `Cd R²`
+0.449 → −0.437 — and the wall shear moves by 1.3 points (22.05 % → 23.38 %). A field that is far worse near the wall
leaves the wall-shear metric almost where it was, so the metric is set by the readout stage rather than by the resolved
field. Together with the scale measurement this closes the two cheap families of ideas at once: it is not calibration,
and it is not near-wall resolution. What remains is a structural change to the readout itself.

**And a chord curve splits the two metrics apart rather than solving both.** The truth's wall slope *is* well
represented by two short curves per case: binning the true slope into 33 cells per surface reproduces it to **12.1 %**
(65 cells: 7.3 %, 16 cells: 17.2 %), so the shape is capturable by a smooth function of chord position. Projecting the
trained readout onto that class — estimated on the wall nodes, evaluated everywhere, linearly interpolated between bin
centres — takes the holdout wall shear from 22.05 % to **78.7 %** while the drag R² goes from +0.449 to **+0.875**. The
curve carries the level the polyline force integral wants and destroys the node-wise structure the evaluator's
least-squares gradient reads, which is the sharpest evidence in this campaign that the two metrics read different
things: `Cd` is a chord-scale integral, the wall shear is a local derivative. `curve_projection` and
`campaign/eval_wall_curve.py` reproduce it.

**Where the field error lives, and the prior that answers it.** Nineteen of twenty points of this campaign's gap to the
first entry of the leaderboard sit in two components: the domain velocity (3.94 % against 0.42 %) and the wall shear
(36.95 % against 1.22 %). Measured against the distance to the surface, the velocity error is not spread out — 47 % of
the release's nodes are within 0.01 chords of the wall and they carry **89.5 % of the error energy** (5.79 % relative L2
there against 1.61 % in the far field), and the far field carries 3.3 % of it. The leader's own `submission.json` says
what it does about that: a *potential-flow (panel-method) prior as an input*. The reason it works is that the outer
problem has a closed form — the edge velocity, the pressure and the far field are inviscid — so a network given that
field only has to learn the viscous correction, which is what the boundary layer is.

`:mod:`.panel` is that prior, written and validated before it is used. It is the constant-strength source plus
constant-strength vortex method (Hess–Smith): one unknown source strength per panel, one vortex strength for the body,
no penetration at every panel midpoint. Its checks are against closed forms, in the repository's test suite:

- the exact circular-cylinder solution to **0.17 % at 60 panels and 0.046 % at 240**, in the same measure the
  repository's `examples/fluidsbench_airfrans` uses, and **identically for either contour orientation** — the solve
  normalises the direction, and a contour walked the other way is the same body;
- Kutta–Joukowski: the lift integrated from the solved pressure is `2Γ/(U·c)` to 0.02 over unity chord;
- on a NACA 0012 the surface pressure peaks at `Cp = −0.41` at zero incidence and `−5.4` at ten degrees, against the
  textbook `−0.45` and `−5.5`, and the no-penetration residual on the collocation points is 3·10⁻⁴ of the freestream
  (the trailing-edge corner, where the potential field is genuinely singular, is the only exception);
- the wall the prior shares with the target is exact: `|v·n|` at the collocation points is 8·10⁻¹³ of the freestream,
  because the circulation enters the *solve* rather than being added to the field afterwards.

Four things about it were measured rather than assumed, and three of them were the intuitive answer's opposite:

- **The circulation must be inside the solve.** Adding the vortex sheet to the sources' field afterwards leaves the wall
  open by an amount of the order of the freestream (measured: eight times it), because the sheet induces a normal
  velocity of its own that nothing cancels. It is a one-line change to the right-hand side and it is the difference
  between a prior and noise.
- **The self-influence has a side.** A collocation point lies exactly on its own panel, where the induced normal
  velocity is ±½ depending on which side the point is approached from. The analytic influence coefficients in this
  module's own frame therefore carry a sign, and hard-coding the diagonal as +½ makes the *solve* and the *evaluation*
  disagree by a whole panel strength. With the diagonal taken from the coefficients — the fluid side, pinned to −0
  before the sign of a rounding residue can decide it — the residual above falls from 4·`U∞` to 8·10⁻¹³.
- **Uniform panels beat panels clustered at the edges.** The cosine spacing that resolves a leading-edge singularity is
  the obvious choice and the worse one: on 125 cases of the release the lift error is **0.035 median uniform against
  0.041 clustered**, and the worst case is **0.25 against 3.45** — the clustered contour shortens its leading-edge
  panels below the release's own node spacing and the solve has less to work with, not more.
- **The contour is the whole problem, and the field is not the symptom when it goes wrong.** Two constructions that
  look right — ordering the cloud by the angle around the chord's midpoint, and ordering each surface by chord
  position — cross the contour over itself on the more distorted sections, and the field they solve is off by five
  orders of magnitude while still being finite, smooth and plausible. What catches it is the algebra: with the wall
  condition imposed and the self-term consistent, `|v·n|` at the collocation points is `8·10⁻¹³` of the freestream.
  Against the release's own coefficients the prior's lift correlates at **0.996** over 167 cases, with a median error of
  0.041 on a range of 2.4, and the 1 000 sections' no-penetration systems are conditioned at 18 (median) and 1.7·10⁴
  (worst) — a plain solve, exactly.

The prior is three extra input channels — the inviscid velocity in units of the freestream and the kinematic pressure in
units of its dynamic head, which is exactly the scaling the targets use — so a network that starts from it predicts a
correction in its own output units. `point_features(..., panel=True)` appends them, `CoordinateNet(..., panel=True)` and
`WallAwareNet(..., panel=True)` take them, and `TrainingSpec.panel` / `WallSpec.panel` carry the flag into the recorded
methodology, the feature cache key and the checkpoint, so a model trained with the prior cannot be loaded without it.
The velocity is clipped at 4.5 times the freestream: the release's own flow never exceeds 4.2 (its lowest pressure is
−8.7 U²), and the discretised corner at the leading edge reaches 28 times it on 0.2 % of the nodes.

**And on this pipeline it does not help — which is the measurement that decides whether the two points of gap above
are worth more work.** Two arms, same split, same seed, same budget (200 cases, Fourier and shape channels, scored on
the 20-case holdout):

| budget | arm | velocity | pressure | p surface | wall shear | `Cd R²` |
|---|---|---|---|---|---|---|
| 16 epochs, 4 096 pts | without | 12.87 % | 10.95 % | 5.55 % | 82.7 % | −8.65 |
| 16 epochs, 4 096 pts | with | 12.45 % | 24.50 % | 22.40 % | 60.9 % | −4.24 |
| 28 + 16 epochs, 6 144 pts | without | 7.66 % | 4.75 % | 5.26 % | 127.3 % | −3.08 |
| 28 + 16 epochs, 6 144 pts | with | 8.68 % | 27.57 % | 11.77 % | 46.1 % | −1.78 |
| 28 epochs, no refit | without | 8.02 % | 4.75 % | 5.26 % | 38.2 % | −1.89 |
| 28 epochs, no refit | with | 9.21 % | 27.57 % | 11.77 % | 46.6 % | −1.44 |

The wall, the drag and the lift improve with the prior; the *field* gets worse, and the pressure worst of all. Dropping
the prior's pressure channel does not fix it (26.0 % against 10.9 % at the short budget), so it is not that one channel.
The reason is measurable and it is the opposite of the leaderboard's situation: **the prior is a worse answer than the
network already gives**. Its absolute error is 4.4 % of the freestream in the far field and 0.72 U inside one percent of
chord, against 1.61 % and 5.79 % for this pipeline's own field — an inviscid field two to three times further from the
truth than the prediction it is offered to. For an entry at 0.42 % velocity it is a starting point; for one at
1.6–5.8 % it is a second thing to learn around. The gap to the leader is therefore not the prior, and closing it means
a field whose error is already below the prior's — which is the architecture question, not the feature question.

The flag is off by default, the four measurements above are the argument for leaving it that way, and `--panel` /
`--no-panel-pressure` in the campaign reproduce either arm.

**A holdout that can predict a score.** Twenty cases did not: on the AoA split the 20-case holdout said 22.5 % wall
shear where the official test measured 48.7 %, and on the scarce split it said 8.02 % velocity where the official said
8.73 % — both optimistic, both in the same direction. `campaign/make_holdout60.py` draws 61 cases from the far half of
the same shuffled pool — so every training slice up to 400 cases stays disjoint from it — stratified on inlet velocity
and incidence, three levels of each. It matches the release's own composition (34 % of its cases above 8° against 31 %,
33 % above 70 m/s against 37 %) and, more importantly, it *corrected a conclusion*: on 20 cases the arm with the panel
prior looked better on the wall shear (46.1 % against 127.3 %); on 61 cases the plain field wins (44.9 % against 62.1 %).
That is what a holdout is for, and it is why every row below is quoted on the larger one.

**How many cases the recipe needs, measured — and it matters more than any of the tricks above.** The refit of the
readout on a frozen trunk is what took the `full` split from 65.26 to 75.44, and it is a regression with few cases.
Measured on the 61-case holdout, same recipe, three budgets: at **200** cases the wall shear goes 44.9 % → **84.2 %**
after the refit, at **340** it goes 37.5 % → **61.8 %**, and at **560** (a 600-case split) it goes 35.8 % → **33.6 %** on
the final checkpoint and **24.6 %** on the validation-selected one. So the boundary sits between 340 and 560: below
~400 cases use the **field stage alone** — which is what took the `scarce` entry from 24.59 to 52.53 — and above ~550 use
the pair. The 600-case field stage is also better than the 200-case recipe on every field channel (velocity 4.38 %
against 8.57 %, pressure 2.07 % against 4.47 %, wall pressure 2.12 % against 2.97 %, `Cd R²` −0.58 against −1.97), which
is the campaign's plainest result: on this benchmark, **data budget moves the answer more than the architecture does**.

The AoA split confirms the boundary and adds what the refit is actually buying. At 560 of its own training cases the
pair beats the field stage, and the gain is almost entirely the drag: `Cd R²` −0.44 → **+0.40**, with the wall shear
moving 37.38 % → 36.79 %. It is the same asymmetry the `full` split shows — the refit buys drag, not the wall — and it
is why the AoA entry that exists stays the one with 764 cases rather than this one.

**Selecting the checkpoint by the score, not by a capped term.** `best.pt` used to follow the validation wall slope,
and the wall shear is past its cap on every entry that works — so the criterion optimises a term that scores zero. On
the 61-case holdout the two criteria do not pick the same epoch, and the first pair measured looks exactly like the
prediction: at the 200-case field stage the slope-selected checkpoint gives 32.2 % wall shear against 44.9 % for the
final epoch, and that 12.7-point gain is worth **nothing** (both past the 20 % cap) while the field it gives up (9.18 %
velocity against 8.57 %, 5.26 % pressure against 4.47 %) is worth **1.5 points**, so the composite proxy prefers the
final epoch by 1.46.

`composite_proxy` is the benchmark's composite on the six terms that can be measured during training, and
`WallSpec.select="composite"` makes `best.pt` follow it. The second pair, at the 340-case readout stage, is the caution
that belongs next to the first: there the slope selects an epoch with a *better* drag (`Cd R²` +0.083 against −0.39) and
a worse wall shear (79.3 % against 70.7 %), and on the holdout that pair scores 39.3 against 38.1 — the slope wins, and
the composite-selected checkpoint merely ties the final epoch (38.08 against 38.05). With twenty validation cases the
`Cd R²` of the proxy is itself noisy, so the composite did not see the epoch the holdout likes. The rule that transfers
is the narrower one, and it is still worth stating: **optimising a term that is already past its cap is negative-sum** —
what the criterion should do is not visible from the validation slope alone, and the composite is a better-motivated
default than the slope, not a demonstrated improvement.

**An integral boundary layer for the wall, and the first measurement of it.** What a flat-plate law cannot express is
why the traction varies along the chord: the pressure gradient thins and thickens the layer and separates it on the aft
surface. `boundary_layer.py` carries the classical answer — Thwaites' laminar closure, Head's turbulent one with
Ludwig–Tillmann's skin friction, Michel's criterion for transition — and it is validated against the forms that precede
it: on a constant edge velocity Thwaites reproduces Blasius to **1.2 %** and Head reproduces the `0.0576 Re_x^{-1/5}`
law the campaign has been using to **6 %**, with the shape factor staying in its physical band (1.40–1.49) instead of
running to its bounds, which is the failure mode that takes the skin friction down by a factor of three.

Driven along the whole chord by the panel solve's edge velocity — geometry and freestream alone, no truth — it reaches
**109.7 %** on the release's node-wise wall shear, worse than the flat-plate law it would replace, while correlating at
0.58 with it per chord bin and a median 30 % error there. The reading is the campaign's oldest finding applied to a new
tool: the node-wise metric is dominated by the leading edge, and that is exactly where an integral method is weakest.
The next form to try is therefore not the full-field prior but a *shape correction* — the law's level multiplied by the
integral method's variation along the chord — which keeps what the law already gets right and adds only the part it
cannot say.

**The shape correction, and what one measurement says about it.** `panel_shape_correction` builds that channel: the
panel solve supplies the edge velocity along the section, the integral boundary layer turns it into `τ(x)`, and the
channel is the integral model's variation over the flat-plate law's at the same edge speed. Three things had to be
measured before it was worth a training run, and the first two were bugs the measurement found.

The panel's edge velocity travels in units of the freestream, and the integral method needs metres per second: fed as it
was, every case ran at a Reynolds number some thirty times too low, which moves transition and thickens the layer.
Separately, the channel's side lookup read the raw per-point block's columns 4:6 — `(n_y, surface)`, not the wall
normals — and the release only fills the normals on the surface nodes themselves, so every off-wall node fell through
to the default and the channel was a constant one over the whole field. Both are fixed; the side now comes from the
node's nearest contour point, which is unambiguous where the channel acts and inert where it does not.

With those fixed, the three measurements: the law's shape error along the chord, at the edge speed the flow actually
has, is **rms log 0.401** on 24 training cases and 13,178 nodes — a typical 40 % bias that varies along the chord. The
integral model's variation correlates with that error at **0.568**, so the direction is right. And one constant fitted
on those cases, `log R = α · log c`, removes **17.7 %** of it at **α = 0.322** (0.401 → 0.330): the model's variation is
about three times too large in amplitude, which is what the gain means. Applied raw, without the gain and without
dividing out the per-surface median, the channel does the opposite of help — 0.296 → 0.924 rms on held-out cases — which
is the integral method's own level leaking into a law whose level was already right.

So the channel now carries only the variation, damped by the fitted constant, and `CORRECTION_GAIN` records where the
constant came from. Whether it earns its place in the network is a question only training answers, and the training was
run: the same 200-case field-stage recipe as the reference arm, twice, differing only in the flag, scored on the 61-case
holdout.

| arm (200 cases, field stage only) | velocity | pressure | wall pressure | wall shear | `Cd R²` |
|---|---|---|---|---|---|
| `tuned-plain-field` | **8.58 %** | **4.47 %** | 2.97 % | 44.90 % | −1.97 |
| `corr-field` (with the channel) | 8.63 % | 4.49 % | **2.70 %** | **44.56 %** | **−1.05** |

The answer is **neutral**: 0.8 % of relative wall shear, which on 61 cases is inside the noise, and the field channels
move by hundredths. That is what 17.7 % of a 40 % shape error buys against a readout whose own error is 45 % — the
arithmetic was never favourable, and the honest reading is that the design's premise was right in direction and too
small in magnitude to matter. The channel stays, off by default, with the measurement next to it, and the wall shear's
remaining gap belongs to the readout's near-wall resolution rather than to the law's shape.

The run also left an operational caution worth recording: under `--freeze-readout` the validation slope of this arm is
best at **epoch 1** (1.08 against 5.08 at the end), because the readout's prior reads the trunk's own edge velocity and
moves with it. A `best.pt` chosen by that criterion is an almost-untrained checkpoint — it scores 37.2 % velocity and
69.6 % wall shear against 8.63 % and 44.56 % for the final one. Below ~400 cases the field stage submits `model.pt`.

**The stream function, and the measurement that justified trying it.** The two remaining candidates for the wall shear
were an architecture change and more data. The architecture question reduces to what the network is free to get wrong,
and continuity is the clearest answer: the release's flow is incompressible to the solver's tolerance, while nothing in
the training objective says the predicted field has to be. Measured on the 600-case model — reconstructing the
divergence mesh-lessly, by a least-squares plane over each node's nearest neighbours on the release's own point cloud —
outside the wall layer the prediction's divergence is **16 to 52 times** the release's: 0.44–0.76 against
0.008–0.041 in units of `(c/U∞)·∇·u`, with the release sitting on the reconstruction's own noise floor. So continuity
is a constraint the network violates freely.

The cheaper way to impose it was tried and rejected first, and the rejection is the useful part: the inner layer's
`u = a(x)d` implies `v = −½ a′(x) d²`, and the release's *own* flow violates that relation by a factor of 17 in the band
2·10⁻³–2·10⁻² chords. It is not a relation a real flow satisfies at that scale, so a readout built to enforce it would
be fitting an artefact. What survives is the outer flow: `WallAwareNet(stream=True)` makes `u` and `v` the curl of one
scalar, which costs an extra derivative of the trunk and removes a head output, leaves the wall layer and no-slip
untouched, and makes `∇·u = 0` exact — the residual in a finite-difference check is three parts in a thousand of the
field's own magnitude, against 0.91 for the same weights read as two free channels.

Trained at the reference budget and scored on the 61 cases, it is the clearest example in the campaign of a metric's
*shape* deciding an experiment: the stream arm brings the wall shear from 44.90 % to **32.65 %** — the largest wall gain
of any arm at 200 cases — and loses 7.5 proxy points, because `S = clip(100(1 − τ/20))` scores the two as equal (both
zero) while the field it gives up is scored: velocity 8.58 % → 11.87 %, pressure 4.47 % → 7.87 %, `Cd R²` −1.97 →
−5.37. A divergence-free field is not a cheaper field, and the 12.3 points of wall shear are worth nothing above the cap.
That pointed at exactly one experiment, and it settled the question: at 560 cases, where the plain arm reaches 35.8 %
(24.6 % on the validation-selected checkpoint), a relative wall gain of the same size would have put the stream arm
under the 20 % cap, where the term is worth its full 15 points. It does not reproduce — **38.07 % against 35.80 %**,
worse than without it, and the wall pressure goes the wrong way too (2.12 % → 2.56 %). The 12.3 points at 200 cases were
a **small-data effect**: a divergence-free field regularises the near-wall layer when the data is scarce, and the effect
is gone once the field itself is good (4.4 % velocity). The architecture is not what is missing.

**Averaging the readout reduces the variance, not the error that matters.** The leaderboard's first entry is an
ensemble of four networks, and it was the last idea in its repertoire not yet measured here. Four readouts trained from
the same frozen trunk at 560 cases, differing only in seed, averaged in the field they predict and scored on the clean
60-case holdout: the four final checkpoints give 33.63 / 34.16 / 33.79 / 33.30 % wall shear and their average **30.16 %**
— 3.6 points below the average member, which is the classic ensemble gain and is small because the members share trunk,
data and recipe. What it does *not* do is beat the best member: `best.pt` of the first seed is **24.63 %**, better than
the average of the four finals, of the four `best.pt` (28.43 %) and of all eight (26.27 %). Averaging buys robustness —
30.16 % without depending on which seed came out ahead — not the 4.6 points that separate the best clean number from
the cap.

**The binned target: a real local gain that did not transfer, and what that says about the holdout.** The wall readout
is trained against each node's own slope, and that target carries the node-to-node variation the evaluator's gradient
reconstruction amplifies and a per-case MLP cannot know. `WallSpec.slope_bins` replaces it by the mean of each chord bin —
the truth curve is representable to 12.1 % by 33 bins, so the question becomes answerable. On the 60-case holdout the
*first* thing in the campaign to move the final checkpoint without any epoch selection: wall shear 33.63 % → 27.22 % at
48 bins, → **23.80 %** at 24 bins with 32 epochs, and `Cd R²` from −0.14 to **+0.39**, which is +5.9 points of the
composite proxy.

Then it was packaged — 760 cases, the same trunk as the 75.44 entry, `pp-coordinate-net-wall-binned-full-v1` — and the
official test said **68.09**: wall shear 51.12 % (against 36.95 %) and `Cd R²` 0.178 (against 0.668). The local proxy
predicted +5.9 points and the official number moved −7.35. That is the single most useful thing this line produced, and
it is not about binning: **the holdout can rank variants but cannot predict a drag gain.** `Cd R²` is a cross-case
covariance and sixty cases drawn from the training distribution do not cover the range where the official test fails.

The same arithmetic also says the wall shear is the wrong thing to chase. Decomposing both entries against the
leaderboard's first place (97.78 reproduced against 97.76 published, 75.47 against 75.44): wall shear 9.39 points of gap,
drag 4.65, velocity 4.40, wall pressure 1.81, pressure 1.41, profile 0.65, lift 0.00. But `S = clip(100(1 − τ/20))` is
linear past the cap, so crossing 20 % is worth **0.5 points** — reaching 10 % would be worth 5, and the leader's 1.22 %
worth 9.4. Nothing in this campaign came near, and the families that tried are the seven listed above.

## The boundary operator: the campaign's second architecture

Every entry at the top of the AirfRANS board builds its prediction from the body's boundary — a panel method, a
boundary-element operator, or an operator fed the inviscid panel solution. `operator.BoundaryOperator` gives this
pipeline that structure:

    u(x) = u_pot(x) + Σ_j σ_j·K_source(x, j) + Σ_j γ_j·K_vortex(x, j) + δ(x)

`u_pot` is the case's own panel solution, the two kernels are the closed-form constant-strength source and vortex
influence coefficients re-derived in torch (so `σ` and `γ` receive gradients), the per-panel strengths come from a small
pre-norm transformer over the contour's segments, and `δ` is a point-wise correction trunk. The near-wall velocity is
composed exactly as in `WallAwareNet` — `U = A(d)·U_outer + (1 − A(d))·s·d` — so no slip holds to the last digit and the
read-out slope is the first derivative the evaluator reconstructs. `OperatorSpec` / `train_operator` /
`predict_operator` fit it on whole cases (the strengths are per case, so a batch that mixed two cases would average two
different boundaries into one sheet) and write the same four native arrays the coordinate path writes.

Five measurements set its defaults, all taken on the release:

- **The panel solution alone is not a prediction.** On 40 cases it scores velocity 48.2 %, pressure 30.2 % and surface
  Cp 134.5 % relative L2 — an inviscid field has no boundary layer and no wake. It is an input, and the operator is
  wrong to start from it as though it were an answer.
- **A wall node must be queried off the sheet.** The induced velocity of a panel *on* itself is two-valued, and rounding
  decides which side is picked: 10⁻⁶ chords along the surface normal takes surface Cp from 1.385 to 0.537 on one case and
  from 1.481 to 0.634 on another. `panel_prior(..., wall_clearance=…)` does that displacement, and `case_inputs` does the
  same for the kernel.
- **The Kutta closure does not work on this release**, measured rather than assumed: with `kutta=True` the whole field
  goes to 234 % velocity and 1 227 % surface Cp, because the sections have a finite-thickness trailing edge. The
  thin-airfoil circulation stays.
- **The prior is worth caching.** It is 0.15 s of every 0.46 s of a training step, and it does not change between epochs:
  `write_priors` writes one `<case>_prior.npy` per case (1 000 cases in 1 782 s, 0 failures) and the sample then reads
  rows out of a memory map.
- **A step at 32 768 points costs 0.16 s and a step at 8 192 costs 0.065 s**, so the larger sample is 30 % cheaper per
  point on the same device. The budget, not the architecture, is what the campaign is short of: 90 steps of an earlier
  build reached 30 % velocity error, and the board starts at 12 %.

The wall shear is still the metric that decides the split, and the operator's slope read-out can be supervised directly:
`OperatorSpec(wall_store=…, slope_weight=…)` adds the scored wall truth (`write_wall_store`) to the loss, as a squared
error on `s` divided by the case's own median slope — the same median floor the coordinate campaign arrived at after
measuring five reductions.

Measured end to end against `fluidsbench-dec2026-v1`, the operator scores **16.44** on 250 cases and 30 epochs, and
**40.27** with the slope supervision on 720 cases and 50 epochs — velocity 6.89 %, pressure 10.73 %, surface Cp 16.23 %,
wall shear 61.62 %, `cl_r2` 0.984 and profile R² 0.848, packaged as `validated_package` and verified as `valid_package`.
The second number is the toolchain's own, not a sum of components. Surface Cp is 1.2 points over its cap and the wall
read-out is 3× over, so both still score zero: the remaining headroom on this machine is specific, and the operator pays
off as an input to the wall-aware coordinate network rather than as a replacement. `write_entry` records the operator's
own methodology — stages, checkpoints, features, fields, and the encoder/trunk parameter counts measured from the model —
because the benchmark's validator refuses a record that still describes the coordinate MLP.

## What the `dec2026-v1` release changed in the workflow

- The support release moved: the November install is refused with `installed native support changed`, so
  `scripts/airfrans.py fetch-support --destination <new dir>` has to run against the new tag (1.4 GB, verified on
  install).
- `entry.json` may not carry an unknown key — the empty `submitted_at` this pipeline used to write is now an error.
- The benchmark CLI reads its subcommand positionally, so `OfficialToolchain` must put it on the command line; it used to
  pass it only as the step's name, which made argparse read the entry path as the subcommand.

## What the campaign guarantees, and what it does not

- The package is written and validated by the benchmark's own tooling; the campaign only drives it.
- It checks the result twice: `pinneapple_arena.fluidsbench.validate_package` (digest chain, every relative L2 against its
  sufficient statistics, the aggregate against the macro-average, `overall_score` against its composite) and an
  independent recomputation of the six domain metrics from the same predictions — agreement at 1e-10.
- It never claims a split's result is an extrapolation test unless the model was fitted in that split's own regime: the
  methodology record states which `*_train` key the cases came from.

## Related

- [`fluidsbench_leaderboard_map.md`](fluidsbench_leaderboard_map.md) — the `dec2026-v1` board these entries are ranked on:
  263 entries over 28 splits, the composites behind the score, and what the leaders run.
- [`fluidsbench_datasets.md`](fluidsbench_datasets.md) — what each of the other open FluidsBench datasets costs, and
  what this machine can carry.
- [`fluidsbench.md`](fluidsbench.md) — the adapter: the contract, the support chain, the reductions, the trust decision.
- [`examples/fluidsbench_airfrans`](../../examples/fluidsbench_airfrans/README.md) — the same path rehearsed on an exact
  reference (potential flow around a cylinder), with no dataset download.
- `pinneapple-engineering-api` exposes this pipeline as the `engineering.fluidsbench_campaign` job capability
  (`POST /v1/fluidsbench/jobs`).
- `pinneapple_simulation/pipelines/airfrans_benchmark/panel.py` — the inviscid prior, and the four measurements above.
- `pinneapple_simulation/pipelines/airfrans_benchmark/boundary_layer.py` — the integral method, and what it does to the
  wall shear on the release.
