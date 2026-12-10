"""The Large Physics Model as a flow node: a design space in, the held-out error out (#1706).

The LPM was the one measured capability of the library a user could not open from the Studio and get the same numbers
from: ``examples/lpm_design_space`` runs in the repository, but ``pinneapple_flow/flows/examples/inventory.json``
carried it as ``not_convertible`` because no node wrapped batched design-space training, and ``pinneapple_neural.lpm``
itself said "no form-callable function: the functions take objects".

They do take objects -- a ``LargePhysicsModel`` and a list of ``Design`` -- but both are built from numbers a form can
hold: the number of designs, the points per design, the epochs and the batch. The node below builds the objects from
those and calls ``fit`` with ``batch_designs``, which is the option that makes a thousand designs trainable.

    node: lpm.design_space      "Large Physics Model over a design space"
    in:   none                 (the design space is the ellipse family, generated here)
    out:  model, metrics

What it reports is the number the example's committed ``experiment.json`` carries -- the held-out relative L2 on
designs the fit never saw -- plus the ensemble spread, so the node can be compared against the manifest instead of
being believed.
"""
from __future__ import annotations

import time

from ..registry import Param, Port, node

#: The values the committed manifest of ``examples/lpm_design_space`` carries, so the node can say whether it
#: reproduced them. A node that reports 6.72 % without saying it is the same 6.72 % is a number with no provenance.
EXAMPLE_HELD_OUT = 0.0672
EXAMPLE_TOLERANCE = 0.02


@node("lpm.design_space", "Large Physics Model over a design space", category="Learning",
      inputs=[],
      outputs=[Port("model", "model"), Port("metrics", "metrics")],
      params=[Param("train", "int", 120, help="designs to train on (the example uses 200)"),
              Param("held", "int", 20, help="designs held out of the fit and scored"),
              Param("points", "int", 48, help="surface points per design"),
              Param("epochs", "int", 60, help="a quick configuration finishes in seconds; 150 is the example's"),
              Param("batch", "int", 16, help="designs per backward"),
              Param("backbone", "enum", "attention", choices=["attention", "mlp"]),
              Param("seed", "int", 0)],
      calls="pinneapple_neural.lpm: ellipse_design_space + LargePhysicsModel + fit(batch_designs=...)")
def lpm_design_space(ctx, inputs, params):
    """Train one model on the ellipse design family and score it on designs it never saw.

    The design space is analytic -- potential flow past an ellipse, Milne-Thomson §9.61 -- so the held-out error is a
    measurement against an exact answer, not against another model. The function returns the relative L2 on the
    held-out designs and the ensemble spread; a spread far below the error would mean the ensemble is over-confident,
    which is worth seeing rather than hiding.
    """
    import numpy as np
    import torch

    from pinneapple_neural.lpm import LargePhysicsModel, ellipse_design_space, fit

    train_n, held_n = int(params["train"]), int(params["held"])
    points, epochs = int(params["points"]), int(params["epochs"])
    if train_n < 4 or held_n < 1:
        raise ValueError("the node needs at least 4 training designs and 1 held-out design")
    seed = int(params["seed"])
    torch.manual_seed(seed)

    ctx.log(f"generating {train_n} training and {held_n} held-out designs, {points} surface points each")
    train = ellipse_design_space(train_n, n_points=points, seed=seed)
    held = ellipse_design_space(held_n, n_points=points, seed=seed + 99_999)

    # the ellipse surface is 2-D and Cp is one field, which is what the example's model is built for
    model = LargePhysicsModel(dim=2, n_fields=1, radii=(0.15, 0.5, 1.5), width=96, n_heads=4,
                              backbone=str(params["backbone"]), attn_layers=2, attn_heads=4)
    ctx.decide("lpm.design_space", "Large Physics Model over the ellipse design family",
               f"{params['backbone']} backbone, {train_n} designs, batch {params['batch']}")

    every = max(1, epochs // 8)

    def progress(epoch, loss):
        ctx.check_stop()
        if epoch % every == 0:
            ctx.log(f"epoch {epoch}: training loss {loss:.4g}")

    started = time.perf_counter()
    fit(model, train, epochs=epochs, batch_designs=int(params["batch"]), seed=seed, on_epoch=progress)
    seconds = time.perf_counter() - started

    # the held-out error, over the exact Cp of every held-out design
    errors, spreads = [], []
    for design in held:
        out = model.predict(design)
        prediction = np.asarray(out["mean"], dtype=np.float64).reshape(-1)
        truth = np.asarray(design.target.detach().cpu(), dtype=np.float64).reshape(-1)
        errors.append(float(np.linalg.norm(prediction - truth) / np.linalg.norm(truth)))
        spreads.append(float(np.mean(np.asarray(out["std"], dtype=np.float64))))
    held_out = float(np.mean(errors))

    ctx.metric("held_out_rel_l2", held_out,
               "mean relative L2 of Cp over designs held out of the fit, against the exact potential-flow solution")
    ctx.metric("held_out_worst_rel_l2", float(np.max(errors)), "the worst of the held-out designs")
    ctx.metric("train_seconds", round(seconds, 2), "wall clock of fit() on this machine")
    ctx.metric("n_designs", train_n)
    if spreads:
        ctx.metric("ensemble_spread", float(np.mean(spreads)),
                   "mean spread between the ensemble heads: a spread far below the error means the ensemble is "
                   "over-confident")
    ctx.metric("example_manifest_held_out", EXAMPLE_HELD_OUT,
               "the number examples/lpm_design_space/experiment.json carries at 200 designs and 150 epochs")
    within = abs(held_out - EXAMPLE_HELD_OUT) <= EXAMPLE_TOLERANCE
    ctx.log(f"held-out relative L2 {held_out:.2%} against the manifest's {EXAMPLE_HELD_OUT:.2%}; "
            f"{'within' if within else 'outside'} the {EXAMPLE_TOLERANCE:.0%} tolerance of the example")
    ctx.view("design_space", {"kind": "ellipse", "train": train_n, "held": held_n, "points": points,
                              "a": [0.6, 1.4], "b": [0.6, 1.4]})
    return {"model": model, "metrics": {"held_out_rel_l2": held_out, "n_designs": train_n,
                                        "train_seconds": seconds}}
