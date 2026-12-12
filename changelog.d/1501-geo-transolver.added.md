**GeoTransolver, the geometry-aware Transolver** (#1501, part of #1498): `pinneapple_neural.architectures
.neural_operators.geo_transolver` implements the Transolver slice attention a second way — the assignment is read
from a **ball query** over the mesh as well as from the learned physics tokens. `GeoTransolver` (registered as
`geo_transolver`, `geotransolver_native` and `geometry_aware_transolver`) takes the coordinates in its first
`pos_dim` channels plus any node features, an optional per-node `mask` and an optional radius; `ball_query`,
`suggest_radius` and `GeometricSliceAttention` are public beside it. The ball's radius and scale are *inputs*, the
ball is encoded by a cheap permutation-invariant geometry encoder (moments of the relative positions plus the mean
of a linear projection of the neighbours — not a GNN stack), and the geometric membership path is added to the
physics-token result through a learned per-channel gate.

Nothing materialises an `N x N` tensor: the query runs over node chunks and keeps at most `max_neighbours`, so a
mesh ten times larger makes the loop longer, not the tensors — measured in the tests, where a 9 000-node mesh
forwards under 200 MB while the dense form of the same code pays for its matrix. `chunk_size=None` runs the dense
form of exactly that code, and a test asserts the two agree. The distances are computed directly rather than with
`torch.cdist`, whose matrix form loses the digits that matter: a node's distance to itself came out around 1e-4,
which a small radius would read as "outside".

The multi-scale mix, the mean ball population and the **cost of each path separately** (geometry encoder,
physics-token path, membership path, and the query once per forward) are recorded in `GeoTransolver
.last_diagnostics`, so a run in which multi-scale collapsed to one radius can be seen for what it is.

The mask is exact: a padded row's assignment weights are zeroed, not only its logits — a row whose logits are all
masked softmaxes to a *uniform* assignment and would contribute `1/M` of itself to every token, which is why a
batch padded to a common length changed the answer for the points that were real (`PhysicsAttention` in
`transolver` has that behaviour; this module cannot). The arena gains the row `geo_transolver` in
`pinneapple_arena.fieldbench.models` (`GeometrySetAdapter`, radius `"auto"` = the mesh's own k-th neighbour
distance) and its card in `fieldbench.library`.
