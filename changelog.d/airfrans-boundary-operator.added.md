- `pinneapple_simulation.pipelines.airfrans_benchmark.BoundaryOperator`: the AirfRANS campaign's second architecture —
  the field assembled from the airfoil's own boundary by the Hess–Smith source/vortex kernel, re-derived in torch so the
  per-panel strengths are differentiable (a small transformer over the contour predicts them), added to the case's panel
  solution, with a point-wise viscous correction on top. `OperatorSpec` / `train_operator` / `predict_operator` fit it on
  whole cases and write the same four native prediction arrays the coordinate-network path writes. Wall nodes are queried
  from the fluid side of the sheet, where the induced velocity is single-valued.
