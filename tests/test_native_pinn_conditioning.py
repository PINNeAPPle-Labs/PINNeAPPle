"""Physical interface/derivative preservation and opt-in public solve."""
from __future__ import annotations

import numpy as np
import pytest
import torch

import pinneapple as pp
from pinneapple_physics.pde_environment.builder import ProblemBuilder
from pinneapple_physics.pinn_conditioning import PhysicalModel, PhysicalScaling, PlateauPolicy
from pinneapple_physics.pinn_solver.compiler.compile import pointwise_residual


def problem():
    return (ProblemBuilder("physical_poisson").domain(x=(2., 4.)).fields("u")
            .pde("poisson").bc(field="u", value=300., on="x_boundary", name="walls").build())


class Closed(torch.nn.Module):
    def __init__(self, heat=False):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
        self.heat = heat

    def forward(self, z):
        x = z[:, :1]
        if self.heat:
            return (1-x*x)*(1-z[:, 1:2])/2 + self.dummy
        return 1-x*x + self.dummy


def test_physical_poisson_residual_and_boundary():
    spec = problem()
    scaling = PhysicalScaling({"u": (200., 400.)}, (200.,), {"walls": 100.})
    report, _, _ = scaling.resolve(spec)
    model = PhysicalModel(Closed(), report, spec.coords, spec.fields)
    x = torch.tensor([[2.], [2.5], [3.], [4.]], dtype=torch.float64)
    assert model(x).detach().flatten().tolist() == [300.,375.,400.,300.]
    r = pointwise_residual(spec, ctx={"source_fn": lambda X, _: -200*np.ones(len(X))})(model, x)
    assert r.abs().max().item() < 1e-12
    assert {"x_centre","x_scale","y_centre","y_scale"}.issubset(model.state_dict())


def test_physical_heat_residual_with_both_coordinate_scales():
    spec = (ProblemBuilder("physical_heat").domain(x=(2.,4.), t=(0.,2.)).fields("T")
            .pde("heat_equation", alpha=0.5)
            .bc(field="T", value=300., on="x_boundary", name="walls")
            .ic(field="T", fn=lambda X: 300+100*(1-(X[:, :1]-3)**2), name="initial").build())
    scaling = PhysicalScaling({"T": (200.,400.)}, (100.,), {"walls": 100., "initial": 100.})
    report, _, _ = scaling.resolve(spec)
    model = PhysicalModel(Closed(heat=True), report, spec.coords, spec.fields)
    x = torch.tensor([[2.4,.4],[3.,0.],[3.5,1.5]], dtype=torch.float64)
    # T_t = -50(1-(x-3)^2), alpha*T_xx=-50(2-t)
    source = lambda X, _: -50*(1-(X[:,0]-3)**2)+50*(2-X[:,1])
    assert pointwise_residual(spec, ctx={"source_fn": source})(model,x).abs().max().item() < 1e-12


@pytest.mark.parametrize("scale", [
    PhysicalScaling({"u": (1,1)}, (1,), {"walls":1}),
    PhysicalScaling({"bad": (0,1)}, (1,), {"walls":1}),
    PhysicalScaling({"u": (0,1)}, (0,), {"walls":1}),
    PhysicalScaling({"u": (0,1)}, (1,), {}),
    PhysicalScaling({"u": (0,1)}, (100,100), {"walls":1}),
])
def test_invalid_scales_refused(scale):
    with pytest.raises(ValueError):
        pp.solve(problem(), epochs=1, n_collocation=16, hidden_dim=8, n_layers=2, scaling=scale)


def test_public_solve_callback_plateau_and_units():
    scaling = PhysicalScaling({"u": (200.,400.)}, (200.,), {"walls":100.})
    events = []
    def callback(event):
        events.append(event["epoch"])
        event["physical_mse"].clear()  # cannot change retained metrics
    result = pp.solve(problem(), epochs=150, n_collocation=32,
                      hidden_dim=16, n_layers=2, lr=.005, seed=123,
                      ctx={"source_fn": lambda X, _: -200*np.ones(len(X))},
                      scaling=scaling, callback=callback,
                      plateau=PlateauPolicy(patience=2, threshold=.99, min_lr=.0005))
    history = result.history
    assert events == list(range(1,151))
    assert history["steps"][0]["physical_mse"]["bc_walls"] >= 0
    assert history["steps"][-1]["next_lr"] < .005
    assert history["validation_status"] == "not_evaluated"
    assert history["stop_reason"] == "epoch_budget"
    assert result.predict([[3.]]).shape == (1,1)
    assert result.predict([[3.]])[0,0] > 200
    assert "physical_scaling" in result.metadata()["info"]


def test_scaled_objective_uses_whole_equation_and_bc_residuals():
    from pinneapple_physics.pinn_solver.compiler.compile import compile_problem
    spec = problem()
    report, _, _ = PhysicalScaling({"u":(200.,400.)}, (100.,), {"walls":10.}).resolve(spec)
    model = PhysicalModel(Closed(), report, spec.coords, spec.fields)
    x = torch.tensor([[2.], [3.], [4.]],dtype=torch.float64)
    batch={"x_col": x, "x_bc": x[[0,2]], "y_bc":torch.full((2,1), 310.,dtype=x.dtype)}
    raw = compile_problem(spec)(model,None,batch)
    scaled = compile_problem(spec,residual_scales=(100.,), condition_scales={"walls":10.},
                             cache_derivatives=True)(model,None,batch)
    assert scaled["pde"].item() == raw["pde"].item() == 40000.
    assert scaled["bc_walls"].item() == raw["bc_walls"].item() == 100.
    assert scaled["total"].item() == pytest.approx(4 + (raw["total"].item()-40000.)/100)
    with pytest.raises(ValueError,match="requires sampled points"):
        compile_problem(spec,residual_scales=(100.,), condition_scales={"walls":10.})(model,None,{"x_col":x})
