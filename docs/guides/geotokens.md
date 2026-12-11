# The geometry-token operator: one latent per shape, read by queries that never meet

`pinneapple_neural.architectures.neural_operators.geotokens.GeometryTokenOperator` answers a field at any set of points,
from a raw point cloud, without a mesh, a neighbourhood graph or a fixed query set. It is registered as `geotokens`
and appears as a row of the field-surrogate benchmark (`pinneapple_arena.fieldbench.library`).

It is an independent implementation of the four ideas published for Luminary-SMART (Hagnberger & Niepert, *SMART:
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

<!-- RESULTS -->

## What this does not do

* **It is not a port of SMART and its numbers are not comparable to the paper's.** Its benchmarks are
  three-dimensional, solver-generated and two orders of magnitude larger; these are two-dimensional closed forms that
  fit on a laptop. The comparison that matters here is against the library's own rows, on data whose truth is exact.
* **`sample_points` bounds how much of a large cloud a block sees.** For a 2.5 M-point car that is a real constraint
  the paper does not quantify; here the clouds are small enough that the bound never binds.
* **No fine-tuning from pretrained weights.** The operator trains from zero like the rest of the library; starting
  from a model of a related family is the recipe in `docs/guides/finetune_recipe.md` and has not been run for it.
