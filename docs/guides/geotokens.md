# The geometry-token operator: one latent per shape, read by queries that never meet

`pinneapple_neural.architectures.neural_operators.geotokens.GeometryTokenOperator` answers a field at any set of points,
from a raw point cloud, without a mesh, a neighbourhood graph or a fixed query set. It is registered as `geotokens`
and appears as a row of the field-surrogate benchmark (`pinneapple_arena.fieldbench.library`).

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

Eight rows, two seeds, 110 s of training per row and seed, and 128 scored cases per family (72 train, 24 validation,
24 test, 8 extrapolation). Relative L2 on the held-out geometries, in physical units, lower is better:

| family | geometry-token | best row | its rank |
|---|---|---|---|
| `wing` — potential flow past a Joukowski airfoil | **0.170 ± 0.006** | 0.170 (itself) | **1 / 8** |
| `slab` — conduction in a plate | 0.535 ± 0.026 | Transolver 0.240 | **4 / 8** |
| `sources` — three line sources | 0.673 ± 0.015 | EdgeConv 0.507 | **6 / 8** |

The full tables, the gates and the per-block probes are in [the study report](geotokens_results.md), regenerated from
the run's own JSON. On `wing` it beats DeepONet (0.173), Transolver (0.201), GeoTransolver (0.205), EdgeConv (0.221),
FNO (0.292), GNO (0.317) and PointNet (0.324) — the graph family there is `edgeconv`, a k-NN graph rebuilt every
layer. On `slab` and `sources` the lighter rows win and it does not.

### What it is good at, measured

**Answering where it was not trained.** The corpus train/test split moves whole geometries out but keeps the point
set; re-scoring the same cases on the family's analytic lattice changes *where* the field is asked for and *how many*
points there are. Every row is scored that way, and the geometry-token operator is the one that improves:

| family | held-out geometry | same cases, new lattice | latent from the cloud, decoded on the lattice |
|---|---|---|---|
| `wing` | 0.176 | 0.101 | **0.096** |
| `slab` | 0.509 | 0.413 | 0.439 |
| `sources` | 0.688 | 0.940 | 0.985 |

The last column is the case the architecture exists for — one encoder pass over the case's own cloud, the field then
produced on a lattice of a different size and layout. On `wing` it is the best number in the whole study, better than
any row's score on the point set it trained on. That is what query independence buys, and the test suite asserts it
exactly: permuting the query set permutes the output and changes nothing else.

**Holding its own where the answer is smooth.** On `wing` it is first, and the gap to second is smaller than the run
to run spread (below).

### Where it loses, and why

`slab` and `sources` are dominated by fields with sharp local structure — a hot wall boundary layer, three point
sources with logarithmic singularities. Transolver's slice attention and EdgeConv's repeated k-NN graph place
capacity where the field varies; a coarse scaffold of the geometry plus a 128-token latent spends it evenly. The
architecture is built for a shape whose field follows the shape, and on these two families the field follows a
boundary condition instead.

Its training time says the same thing from the other side: on `slab` it stopped at 67 s of its 110 s budget while
Transolver used 107 s and won. Under an equal *budget* the row is not starved; under an equal *cost* it is the more
expensive model and still loses.

### The cross-layer link is supported on one family of three

Idea 3 — the decoder reads every block's latent, so depth supplies a scale hierarchy — is the part the paper calls
load-bearing. It is measurable: feed the decoder one block's tokens at a time and see whether the full model beats
every single one.

| decoder read | `wing` | `slab` | `sources` |
|---|---|---|---|
| block 1 only | 0.181 | 0.815 | 1.232 |
| block 2 only | 0.207 | **0.447** | 0.786 |
| block 3 only | 0.229 | 0.522 | **0.661** |
| block 4 only | 0.232 | 0.586 | 0.684 |
| all blocks | **0.176** | 0.509 | 0.688 |

On `wing` the claim holds: the full model is better than any single block, and the early blocks carry more than the
late ones. On `slab` and `sources` it does not — one intermediate block alone matches or beats the full decoder. So
the honest statement is that the cross-layer link earns its place on the family whose field follows the shape and not
on the two where it follows a boundary condition, which is the same split as the ranking. Reading these as "the
mechanism works" would be over-reading two families out of three.

### The VeriPhysics verdict

All three families **fail** the accuracy gate at tolerance 0.05. Measured on the library's best row as a control, so
that the failure is read correctly:

| family | geometry-token | leaderboard winner | reading |
|---|---|---|---|
| `wing` | vx 0.385, vy 0.495, p 0.975 | not measured — the winning row is this one | the control is absent here, so no reading is offered |
| `slab` | 0.320 / 0.330 / 0.329 | Transolver 0.216 / 0.232 / 0.236, also failed | the budget, not the architecture |
| `sources` | 0.295 / 0.116 / 1.002 | EdgeConv 0.237 / 0.090 / 1.002, also failed | both miss `heat_flux_y` identically |

On `slab` the prediction is also written into a structured bundle with the three Dirichlet walls the family imposes,
which lets two more gates be asked of the same weights:

| gate | value | tolerance | verdict |
|---|---|---|---|
| accuracy on the lattice | 0.104 | 0.05 | fail |
| boundary: three Dirichlet walls | 0.635 | 0.05 | **fail** |
| residual: `d2T/dx2 + d2T/dy2`, normalised | 0.12 | 0.1 | **fail**, marginally |

The boundary gate is the honest one to dwell on. The walls are declared to the *gate*, not fed to the model — what
the gate asks is whether the field the model learned already respects them, and it does not: a 0.63 relative error on
the three Dirichlet sides. In a mesh-free operator every query is answered from its own coordinate and the geometry,
so nothing distinguishes a point on the wall from a point next to it; the wall is a fact about the data, and at this
budget the model does not absorb it. On a CFD surrogate that is the error that propagates into a lift or a heat flux,
which is why this is the gate to watch rather than the accuracy one — the accuracy gate fails for every row, the
walls fail for this design.

### What the ablations say about this repository's own choices

On `wing`, against the documented configuration (0.164 re-measured):

| variant | Rel L2 | vs base | reading |
|---|---|---|---|
| `blocks-1` | 0.136 | **−17 %** | one block beats four: the documented model is over-capacity for a 2-D closed form at this budget |
| `encoding-plain` | 0.134 | **−18 %** | the modulated encoding costs accuracy here — the repository's own deviation from the paper is not paying for itself on this family |
| `not-shared` | 0.170 | +4 % | sharing encoder and decoder blocks is worth keeping |
| `latent-32` | 0.179 | +9 % | the 128-token latent is not obviously too small |
| `scaffold-random` | 0.164 | +0.1 % | the voxel cover is indistinguishable from a uniform draw at this scale |

Two of these go against the repository's own design notes and are reported as measured rather than dropped: the voxel
scaffold's advantage does not show at these cloud sizes (a few thousand points, where a uniform draw rarely misses a
side), and the modulated positional encoding — added because the plain transformer bands were numerically constant on
a unit box — is beaten by the plain bands in the finished model. Both are kept because both are structurally
defensible and cheap, but neither is credited with an improvement the data does not show.

### One run's rank is not a standing

The same protocol was run twice in one session. `wing` moved from 0.218 (2nd) to 0.170 (1st) and `sources` from 0.910
to 0.673, while `slab` stayed 4th both times. Under a wall-clock budget the number of epochs a row completes depends
on what else the machine is doing, so differences below roughly 20 % between rows are not resolved here. The ranks
above are what this run measured; the reproducible part is the shape of the result — first or near it on `wing`,
mid-pack on `slab`, behind the graph and slice models on `sources`, and better than anything else off its training
discretisation.

## What this does not do

* **It is not a port of SMART and its numbers are not comparable to the paper's.** Its benchmarks are
  three-dimensional, solver-generated and two orders of magnitude larger; these are two-dimensional closed forms that
  fit on a laptop. The comparison that matters here is against the library's own rows, on data whose truth is exact.
* **`sample_points` bounds how much of a large cloud a block sees.** For a 2.5 M-point car that is a real constraint
  the paper does not quantify; here the clouds are small enough that the bound never binds.
* **No fine-tuning from pretrained weights.** The operator trains from zero like the rest of the library; starting
  from a model of a related family is the recipe in `docs/guides/finetune_recipe.md` and has not been run for it.
