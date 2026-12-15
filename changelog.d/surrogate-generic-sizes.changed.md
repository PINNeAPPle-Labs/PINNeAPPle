`pinneapple_neural.surrogate_interface.audit()` measures **47 of 107** registered architectures reachable, up from
36, with none lost.

The gap was never the six verbs — `build`, `train`, `predict`, `evaluate`, `save`, `load`, `export` already ran on
everything they could construct. It was that the generic build could not supply the constructor arguments most
families require: `horizon` and `seq_len` for the forecasting models, `state_dim`/`dim_q`/`obs_dim` for the latent
ODE family, `r` for the reduced-order models, `n_steps`/`grid` for the temporal operators, and `node_dim`/`pos_dim`
for the graph models. Those are all sizes the batch already has, so the synthetic batch now carries them — the
generic build forecasts one input window ahead, because a batch of one window is the only horizon it can exercise,
and a real case sets the number.

`node_dim`/`pos_dim` could not go in the shared graph batch: `physics_mgn` forwards `**kwargs` into `MeshGraphNet`,
which rejects them, so satisfying `gnn` broke `physics_mgn`. They live in `SIZES_BY_MODEL`, keyed by model, which is
the smallest thing that lets two families disagree about a name.

What is still unreachable is now a statement about the library rather than about the plumbing: 8 need an optional
package that is not installed (BLOCKED), 19 need an argument no generic build can invent — the Kalman and
ensemble-Kalman filters want a physical model and covariances, and a few want a backbone object — and the rest read a
batch convention the generic point/grid batch does not produce. `audit()['by_category']` names each one.
