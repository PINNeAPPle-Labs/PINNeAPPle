# Neural operators: what each one reads, and what it costs

The operators in `pinneapple_neural.architectures.neural_operators` all answer the same question — a field on a set
of points in, a field on those points out — and they differ in **what they are allowed to look at**. That is the
choice a study has to make before any training budget matters: a grid operator reads a grid, a point operator reads
each point on its own, and a geometry-aware operator reads the neighbourhood the mesh gives it. This page is the
contract of each family and the method behind it, with the entries that have measured numbers linked to the
benchmark that produced them.

| operator | reads | input | cost | source |
|---|---|---|---|---|
| `FourierNeuralOperator`, `FNO2d`, `FNO3d` | the grid, through the Fourier modes | `u` on a regular grid | `O(n log n)` per layer | Li et al., FNO, ICLR 2021, arXiv:2010.08895 |
| `Transolver`, `TransolverLite` | the point set, through learned slices | point features `(B, N, in_dim)` | `O(N·M + M²)`, `M` slices | Wu et al., Transolver, ICML 2024, arXiv:2402.02366 |
| `GeoTransolver` | the point set **and a ball around every point** | coordinates first, then features, optional mask and radius | `O(N·M + M²) + O(N·K·D)`, `K` neighbours | Transolver, with the geometry-aware slicing of GeoTransolver (#1501) |
| `DeepONet`, `MultiScaleDeepONet`, `GalerkinNeuralOperator` | a branch input and a trunk of coordinates | branch/trunk pair | linear in the branch | Lu et al., DeepONet, 2021, arXiv:1910.03193 |
| `UniversalUNO` | the grid at several resolutions | `u` on a grid | `O(n log n)` | Rahman et al., UNO, ICML 2022, arXiv:2202.01290 |

## GeoTransolver

`GeoTransolver` is the geometry-aware Transolver: the variant the GPU vendor names next to MeshGraphNet for crash and
transient structural dynamics, where the geometry *around* a node — a shell thickness, a corner, a contact patch — is
what decides how its field evolves. Transolver slices the attention with `M` learned physics tokens; GeoTransolver
adds a second, geometric reading of the same assignment and mixes the two.

```python
import torch
from pinneapple_neural.architectures.neural_operators import GeoTransolver, suggest_radius

pos = torch.rand(1, 2000, 3)                                   # a mesh, normalised
x = torch.cat([pos, torch.rand(1, 2000, 2)], dim=-1)           # coordinates first, then node features
op = GeoTransolver(in_dim=5, out_dim=3, dim=128, depth=4, radius=suggest_radius(pos), scales=(1.0, 2.0))
y = op(x).y                                                    # (1, 2000, 3)
op.last_diagnostics["scale_mix"]                               # the multi-scale mix that was used
```

### The input contract

| argument | what it is | what happens without it |
|---|---|---|
| `x` `(B, N, in_dim)` | the first `pos_dim` (default 3) channels are **coordinates** — the ball query runs on them; the rest are node features (thickness, a part one-hot, a design vector broadcast to every node) | with fewer than `pos_dim` channels nothing sensible can happen and the constructor refuses |
| `positions=` | the coordinates, when they are not the first channels | takes `x[..., :pos_dim]` |
| `radius=` | the ball radius, in the units of the coordinates: a number or a per-node `(B, N)` tensor | the constructor's `radius`, and if that is `None` the call raises rather than guessing |
| `mask` `(B, N)` | which nodes are real in a padded batch | a padded node would be a neighbour at the origin |
| `scales` | the multi-scale multipliers of the radius (two or three) | one scale |
| `part_ids` | accepted and recorded | the part has to arrive as one-hot feature channels; a learned slice may split on `part`, a ball may not |

Mesh **connectivity is not required**: the neighbourhood is a radius graph over the coordinates, which is why the same
weights answer on an unstructured mesh, on a point cloud and on a resampled surface. When the mesh is known, the
radius is its edge length and the ball is the element stencil; `suggest_radius` measures the mesh's own k-th nearest
neighbour distance, which is the honest starting point for the sweep.

### What is measured, and what it says

`python -m benchmarks.geo_transolver.run` trains `GeoTransolver`, `Transolver` and `MeshGraphNet` on one structural
dataset — notched cantilever coupons solved by the library's own linear-elastic FEM — at equal wall time and at equal
parameter count, plus an ablation of the geometry itself. The tables are in
[`benchmarks/geo_transolver/RESULTS.md`](../../benchmarks/geo_transolver/RESULTS.md); the protocol, the two
protocols' measured columns and the verdict — including the case where the geometry does not pay — are recorded
there with the numbers that produced them, and the run is reproducible with a seed and a budget of a few minutes on
a laptop CPU.

### The envelope of the claim

* This is a **reimplementation of a published architecture**, not a port and not a parity claim: no vendor file was
  read and no vendor weights are used, so the module can say "this behaves like the published architecture on our
  data, within these metrics" and cannot say "this matches the GPU vendor's implementation", which we cannot run.
* The geometry is **not free**. The ball query, the encoder and the membership path cost real time per step, and
  `op.last_diagnostics` reports them separately (`cost_ball_query_s`, `cost_geometry_encoder_s`,
  `cost_token_path_s`, `cost_membership_path_s`) so the price is visible instead of averaged into one number.
* It is **an option, not a recommendation**: it belongs on a problem where the local geometry decides the answer. On
  a field that is smooth over the whole shape a plain `Transolver` is the better buy, and the benchmark says so when
  that is what the data shows.
* Memory is bounded by the chunk size, not by the mesh: a mesh ten times larger makes the loop longer, not the
  tensors (`chunk_size=None` runs the dense form of the same code, and the test suite asserts the two agree).
