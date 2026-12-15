# The geometry-token operator: one latent per shape, read by queries that never meet

`pinneapple_neural.architectures.neural_operators.geotokens.GeometryTokenOperator` answers a field at any set of points,
from a raw point cloud, without a mesh, a neighbourhood graph or a fixed query set. It is registered as `geotokens`
and appears as a row of the field-surrogate benchmark (`pinneapple_arena.fieldbench.library`), together with
`geotokens_tuned` — the same operator at the configuration its own ablation selects, which this guide measures beside
it rather than in place of it.

It is an independent implementation of the four ideas published for a commercial physics-AI platform-SMART (Hagnberger & Niepert, *SMART:
Scalable Mesh-free Aerodynamic Simulations from Raw Geometries*, arXiv:2601.18707), re-derived from the paper's
equations and its ablation tables. No code from that paper's reference implementation was read or used, and no
weights of it are involved; the reference implementation is under a noncommercial licence, and this one is this
repository's.

```python
import torch
from pinneapple_neural.architectures.neural_operators.geotokens import GeometryTokenOperator

op = GeometryTokenOperator(out_dim=3, dim=128, blocks=4, latent_tokens=256, sample_points=1024, n_params=2)
geometry = torch.rand(1, 40_000, 3)                  # the shape: a surface cloud, no mesh
queries = torch.rand(1, 500_000, 3)                  # where you want the field, at any resolution
conditions = torch.tensor([[0.3, 5.0]])              # Mach, angle of attack -- or any design vector

field = op(queries, geometry=geometry, params=conditions).y      # (1, 500_000, 3)
```

Because the encoder and the decoder are separate, a study that answers several query sets against one shape pays for
the geometry once:

```python
latent = op.encode(geometry, params=conditions)                   # one pass over the cloud
surface = op.decode(surface_points, latent, params=conditions)
volume = op.decode(volume_points, latent, params=conditions)
```

## The four ideas

| # | Idea | Why it is there | What it costs to remove |
|---|---|---|---|
| 1 | **the latent is a coarse scaffold of the cloud**, not learnable tokens | the latent starts *on* the shape | +181 % surface, +148 % volume error (their Table 16) |
| 2 | **every block re-draws the points it reads** | no block leans on one lucky subset; the cost per block is bounded by the subset, not the cloud | the cloud is unreadable past a few thousand points |
| 3 | **the decoder reads every intermediate latent**, block by block | geometry and field are refined together, and depth supplies the scale hierarchy | +140 % / +145 % (their Table 18) — the load-bearing part |
| 4 | **queries are independent** | a prediction depends on its own point and the geometry, never on which other points were asked for | the field would only be resolvable at the resolution it was trained on |

Idea 4 is structural and this repository asserts it exactly: in `tests/pinneapple_neural/test_geotokens.py`,
permuting the query set permutes the output and changes nothing else, and answering for a subset returns what the full
call returned for those points. That is what makes a million-point query set answerable in chunks, and what lets the
same trained model be scored on a lattice it never saw (see *Mesh independence* below).

## What is this repository's, and is measured rather than asserted

* **The scaffold is drawn by voxel cover, not uniformly at random.** One representative per occupied cell of the
  coarsest grid that still yields `K` cells gives the latent an even start; a uniform draw of the same size can miss a
  whole side of a thin shape. `scaffold="random"` restores the paper's choice and the study reports both.
* **The positional encoding's bands open upwards.** The paper writes the transformer's `1/10000**(2i/d)`, which is
  built for an integer position running to thousands. On a coordinate normalised to the unit box only the first two
  bands varied across a case and the rest were numerically `1.0` — a low-rank feature matrix, and a model that could
  not learn anything (measured: a plain MLP on those features stalls at the variance of the target). The bands now run
  from one period across the domain to `max_frequency` of them, which is the Fourier-feature construction
  (Tancik et al. 2020) rather than the sequence one.
* **The condition is read from the benchmark's design channels by a masked mean**, so a padded batch does not change
  it, and both FiLM paths initialise a hundredth away from the identity rather than exactly at it — a deviation of
  zero is a symmetry that has to be broken before the condition can matter at all, and a deviation drawn from the
  default initialiser is large enough to erase the positional encoding.
* **The blocks keep a residual around their attention.** Without it the decoder's output is a convex combination of
  the geometry tokens — the same for every query — and the model answers one constant field for the whole batch while
  reporting a small relative L2. Both of these were found by measuring, and both are recorded in the module.

## Using it in a study

It is a row of the field benchmark, so a study picks it by name:

```bash
python -m pinneapple_arena.fieldbench run bench/pump/dataset.json \
    --architectures geotokens,transolver,pointnet --epochs 60 --seeds 0,1,2 --budget 300 --out runs/pump
```

or through the surrogate factory:

```python
import pinneapple as pp
result = (pp.surrogates.SurrogateFactory("wing").data("simulations/")
          .architectures("geotokens", "geotransolver", "transolver")
          .training(epochs=60, seeds=(0, 1), budget_seconds=300)
          .verification(tolerance=0.05).run(out_dir="runs/wing"))
```

The operator assumes the coordinates have been mapped to O(1) numbers. `normalize_geometry` in
`pinneapple_arena.fieldbench.protocol` is the protocol's way of doing that — one affine map for the whole corpus,
recorded per sample — and the row in `point_operators.GeometryTokenRow` inherits whatever scaling the dataset carries.

## What the study measured

`benchmarks/geotokens_study.py` runs the comparison on three physics families whose ground truth is a closed-form
solution (`pinneapple_arena.fieldbench.physics_corpus`): a Joukowski airfoil in potential flow, conduction in a plate,
and conduction from three line sources. The split holds whole geometries out and keeps the last operating condition of
each family out of training. Every row is trained under the same wall-clock budget, for the same seeds.

Nine rows — the eight of the first run plus `geotokens_tuned`, the configuration this operator's own ablation selects
(one block, plain positional bands; #3491) — two seeds, 110 s of training per row and seed, and 128 scored cases per
family (72 train, 24 validation, 24 test, 8 extrapolation). Relative L2 on the held-out geometries, in physical units,
lower is better:

| family | `geotokens` (documented) | `geotokens_tuned` (ablation's choice) | best row |
|---|---|---|---|
| `wing` — potential flow past a Joukowski airfoil | 0.175 ± 0.011 — 2 / 9 | **0.138 ± 0.005 — 1 / 9** | itself, tuned |
| `slab` — conduction in a plate | 0.529 ± 0.032 — 4 / 9 | **0.479 ± 0.028 — 3 / 9** | EdgeConv 0.400 |
| `sources` — three line sources | **0.673 ± 0.015 — 6 / 9** | 0.900 ± 0.092 — 8 / 9 | EdgeConv 0.515 |

The full tables, the gates and the per-block probes are in [the study report](geotokens_results.md), regenerated from
the run's own JSON. On `wing` the documented row beats DeepONet (0.222), GeoTransolver (0.268), EdgeConv (0.272), FNO
(0.292), Transolver (0.303), GNO (0.318) and PointNet (0.328) — the graph family there is `edgeconv`, a k-NN graph
rebuilt every layer — and the tuned row beats the documented one by 21 %. On `slab` the lighter point and slice models
win and the two configurations land third and fourth; on `sources` the tuned row falls behind the documented one by a
third.

### The ablation's selection is not a universal default

The row the study was asked to add (#3491) is the two variations its own ablation had selected, combined. Measured on
all three families against the same eight rows, it is the best model in the study on `wing` (0.138, first of nine), a
place better than the documented row on `slab` (0.479 against 0.529), and clearly worse on `sources` (0.900 against
0.673, eighth of nine). At **0.086 M parameters against 0.462 M** it is a fifth of the size, and it answers faster on
both families where it wins (18 ms against 81 ms per query set on `wing`, 6.1 against 16.3 ms on `slab`).

So the honest conclusion is per family, not global: at this scale — 2-D closed forms, a coarse scaffold, a 128-token
latent — the cross-layer link and the condition-modulated encoding cost accuracy on the family whose field follows the
shape (`wing`), are a wash on the one whose field follows a wall (`slab`), and earn their place on the one whose field
is dominated by three logarithmic singularities (`sources`). The documented defaults are therefore **not** replaced:
`geotokens_tuned` is a row beside them, and which one to ship depends on whether the field follows the geometry or a
boundary condition. Choosing it per family, instead of documenting it as the default, is what the data supports.

### What it is good at, measured

**Answering where it was not trained.** The corpus train/test split moves whole geometries out but keeps the point
set; re-scoring the same cases on the family's analytic lattice changes *where* the field is asked for and *how many*
points there are. Every row is scored that way, and the geometry-token operator is the one that improves:

| family | held-out geometry, seen condition | held-out condition | same cases, new lattice | latent from the cloud, decoded on the lattice |
|---|---|---|---|---|
| `wing`, documented | 0.187 | 0.446 | 0.108 | 0.100 |
| `wing`, tuned | **0.133** | **0.266** | **0.077** | **0.064** |
| `slab`, documented | 0.497 | **0.590** | 0.525 | 0.485 |
| `slab`, tuned | **0.451** | 0.688 | **0.479** | **0.431** |
| `sources`, documented | **0.688** | **0.833** | **0.940** | **0.985** |
| `sources`, tuned | 0.808 | 0.899 | 1.206 | 1.186 |

The last column is the case the architecture exists for — one encoder pass over the case's own cloud, the field then
produced on a lattice of a different size and layout. On `wing` the tuned row's 0.064 is the best number in the whole
study, better than any row's score on the point set it trained on, and better than the documented row's 0.100. That is
what query independence buys, and the test suite asserts it exactly: permuting the query set permutes the output and
changes nothing else.

**Holding its own where the answer is smooth.** On `wing` the two configurations are first and second, and the gap
between them (0.138 against 0.175) is larger than the run to run spread measured below; the gap to third is larger
still.

**Extrapolating in the condition.** On `wing` the tuned row also halves the error under the operating condition that
was kept out of training (0.266 against 0.446), which is the column a surrogate is usually asked about.

### Where it loses, and why

`slab` and `sources` are dominated by fields with sharp local structure — a hot wall boundary layer, three point
sources with logarithmic singularities. Transolver's slice attention and EdgeConv's repeated k-NN graph place
capacity where the field varies; a coarse scaffold of the geometry plus a 128-token latent spends it evenly. The
architecture is built for a shape whose field follows the shape, and on these two families the field follows a
boundary condition instead.

The tuned configuration is the sharpest statement of that limit: stripping the depth and the condition-modulated
bands helps exactly where the field follows the shape (`wing`) and hurts where three singularities dominate the field
(`sources`, 0.900 against 0.673 — eighth of nine). A one-block model has no scale hierarchy to lose, and `sources` is
the family where the depth profile below says the hierarchy was already the thing doing the work.

Its training time says the same thing from another side: on `slab` the documented row spent 113 s of its 110 s budget
and the tuned one 104 s; on `sources` the tuned row stopped at 27 s against the documented row's 76 s. Under an equal
*budget* a row is not starved — when it stops early it is the trainer saying the validation loss stopped improving,
not the clock cutting it.

### The cross-layer link is supported on one family of three

Idea 3 — the decoder reads every block's latent, so depth supplies a scale hierarchy — is the part the paper calls
load-bearing. It is measurable: feed the decoder one block's tokens at a time and see whether the full model beats
every single one.

| decoder read | `wing` | `slab` | `sources` |
|---|---|---|---|
| block 1 only | 0.190 | 0.620 | 1.232 |
| block 2 only | 0.213 | **0.530** | 0.786 |
| block 3 only | 0.244 | 0.570 | **0.661** |
| block 4 only | 0.241 | 0.601 | 0.684 |
| all blocks | **0.187** | **0.497** | 0.688 |

On `wing` and `slab` the claim holds: the full model is better than any single block. On `sources` it does not — one
intermediate block alone (0.661) beats the full decoder (0.688) — and that is the same family where the tuned,
one-block configuration loses by a third. The two facts are one fact: `sources` is the family where depth is doing
work and the conditions are not, so removing either costs. Reading this as "the mechanism works" would be
over-reading two families out of three.

The tuned row has one block by construction, so its depth profile is its own score and is not reported as a column
here.

### The VeriPhysics verdict

All three families **fail** the accuracy gate at tolerance 0.05, in both configurations. Measured against the
library's best row as a control, so that the failure is read correctly:

| family | `geotokens` | `geotokens_tuned` | leaderboard winner | reading |
|---|---|---|---|---|
| `wing` | vx 0.389, vy 0.537, p 0.981 | vx 0.393, vy 0.328, p 0.946 | not measured — the winning row is the tuned one | the control is absent here, so no reading is offered |
| `slab` | 0.450 / 0.357 / 0.338 | **0.318 / 0.315 / 0.307** | EdgeConv 0.476 / 0.445 / 0.485, also failed | the budget, not the architecture |
| `sources` | **0.295 / 0.116 / 1.002** | 0.307 / 0.152 / 1.059 | EdgeConv 0.234 / 0.091 / 1.004, also failed | all three miss `heat_flux_y` identically |

On `slab` the prediction is also written into a structured bundle with the three Dirichlet walls the family imposes,
which lets two more gates be asked of the same weights — of both configurations:

| gate | `geotokens` | `geotokens_tuned` | tolerance | verdict |
|---|---|---|---|---|
| accuracy on the lattice | 0.453 | **0.114** | 0.05 | fail for both; the tuned row is four times closer |
| boundary: three Dirichlet walls | 0.657 | 0.616 | 0.05 | **fail for both** |
| residual: `d2T/dx2 + d2T/dy2`, normalised | 0.147 | 0.144 | 0.1 | **fail for both**, marginally |

The boundary gate is the honest one to dwell on. The walls are declared to the *gate*, not fed to the model — what
the gate asks is whether the field the model learned already respects them, and neither configuration does: a 0.66 and
a 0.62 relative error on the three Dirichlet sides. In a mesh-free operator every query is answered from its own
coordinate and the geometry, so nothing distinguishes a point on the wall from a point next to it; the wall is a fact
about the data, and at this budget the model does not absorb it. What the tuned row shows is that the wall error is
**not** a consequence of the depth or of the modulated encoding — removing both moves it by 6 %, in the right
direction and nowhere near enough. On a CFD surrogate that is the error that propagates into a lift or a heat flux,
which is why this is the gate to watch rather than the accuracy one.

### What the ablations say about this repository's own choices

On `wing`, against the documented configuration re-measured in the same back-to-back sequence (0.242):

| variant | Rel L2 | vs base | reading |
|---|---|---|---|
| `blocks-1+encoding-plain` | **0.142** | **−41 %** | the two choices the table selects, combined, are the best row of the sequence — and the comparison table above ranks that configuration first of nine |
| `blocks-1` | 0.164 | −32 % | one block beats four: at this budget the documented depth is over-capacity for a 2-D closed form |
| `encoding-plain` | 0.157 | −35 % | the modulated encoding costs accuracy here — the repository's own deviation from the paper is not paying for itself on this family |
| `not-shared` | 0.185 | −24 % | sharing encoder and decoder blocks looked worth keeping in the first run and does not repeat: the sign of this delta moved between runs, so nothing is claimed either way |
| `latent-32` | 0.200 | −18 % | a quarter of the latent matched the full one in the first run and beats the base here — the 128-token latent is not what the family is short of, and this delta is inside the drift below |
| `scaffold-random` | 0.225 | −7 % | the voxel cover is indistinguishable from a uniform draw at this scale, in either direction |

Two of these go against the repository's own design notes and are reported as measured rather than dropped: the voxel
scaffold's advantage does not show at these cloud sizes (a few thousand points, where a uniform draw rarely misses a
side), and the modulated positional encoding — added because the plain transformer bands were numerically constant on
a unit box — is beaten by the plain bands in the finished model. Both are kept because both are structurally
defensible and cheap, but neither is credited with an improvement the data does not show.

**Read the column, not the base.** Every variant beat the re-measured base in this sequence, including the two that
lost to it in the first run — a shift no variation explains. The base row runs first in the sequence, and under a
wall-clock budget a machine that is busy when the first row trains hands that row fewer epochs; that is the same
artefact [the protocol's own note on resolution](#one-runs-rank-is-not-a-standing) describes. The deltas that repeat
across the two runs are the ordering: `blocks-1` and `encoding-plain` ahead of the base, `scaffold-random` level with
it, and their combination ahead of both.

### One run's rank is not a standing

The protocol has been run three times. The documented row moved from 0.218 (2nd of 8) to 0.170 (1st of 8) to 0.175
(2nd of 9); `sources` from 0.910 to 0.673 and to 0.673 again; `slab` was 4th all three times, against a different
winner each time (Transolver 0.240, then EdgeConv 0.400 after Transolver's own run drifted to 0.715 with its spread
warning). Under a wall-clock budget the number of epochs a row completes depends on what else the machine is doing, so
differences below roughly 20 % between rows are not resolved here — which is why the tuned row's 21 % win on `wing`
and its 10 % win on `slab` are reported as the direction they point and not as a settled gap, and why its 34 % loss on
`sources` is the only one of the three large enough to call a loss on its own.

The ranks above are what this run measured; the reproducible part is the shape of the result — first or near it on
`wing` in both configurations, mid-pack on `slab`, behind the graph and slice models on `sources`, and better than
anything else off its training discretisation.

## What this does not do

* **It is not a port of SMART and its numbers are not comparable to the paper's.** Its benchmarks are
  three-dimensional, solver-generated and two orders of magnitude larger; these are two-dimensional closed forms that
  fit on a laptop. The comparison that matters here is against the library's own rows, on data whose truth is exact.
* **`geotokens_tuned` is a row, not the new default.** It wins on the family whose field follows the shape and loses
  on the one dominated by point singularities, so replacing the documented defaults with it would trade a measured
  win for a measured loss. Pick it by name where the field follows the geometry; the ablation that selected it is
  `benchmarks/geotokens_study.py --ablation-families wing`.
* **`sample_points` bounds how much of a large cloud a block sees.** For a 2.5 M-point car that is a real constraint
  the paper does not quantify; here the clouds are small enough that the bound never binds.
* **No fine-tuning from pretrained weights.** The operator trains from zero like the rest of the library; starting
  from a model of a related family is the recipe in `docs/guides/finetune_recipe.md` and has not been run for it.
