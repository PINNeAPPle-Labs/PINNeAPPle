"""Named vector components and all N-D axes are required for reference data."""

import numpy as np
import pytest
import torch

import pinneapple as pp
from pinneapple_physics.pde_environment import PDETermSpec, ProblemSpec
from pinneapple_physics.physical_problem import PhysicalProblem
from pinneapple_physics.solving import _grid_solution
from pinneapple_simulation.numerical_solvers.base import SolverOutput
from pinneapple_simulation.numerical_solvers.burgers3d import Burgers3DSpectralSolver
from pinneapple_simulation.numerical_solvers.problem_runner import (
    _sample_reference,
    _solver_output_to_ref,
)


def _affine(points):
    x, y, z = points.T
    return np.column_stack([1 + 2*x + y - z, x - 3*y + 2*z, x+y+z, 7-x+z])


def _case():
    spec = pp.get_preset("channel_flow_3d")
    coords = {"z": np.linspace(0, 1, 3), "x": np.linspace(0, 2, 5), "y": np.linspace(0, 1, 4)}
    Z, X, Y = np.meshgrid(*coords.values(), indexing="ij")
    arr = _affine(np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])).reshape(3, 5, 4, 4)
    names = ("p", "u", "w", "v")
    arr = arr[..., [3, 0, 2, 1]]
    return spec, SolverOutput(torch.tensor(arr), {}, {"coords": coords, "reference_field_names": names,
                                                     "reference_field_axis": -1})


def test_vector_reference_and_sampling_with_reordered_axes_and_fields():
    spec, output = _case()
    ref = _solver_output_to_ref(output, spec)
    assert ref is not None
    X, Y = _sample_reference(ref, 60, spec.coords, spec.fields, np.random.default_rng(0))
    assert X.shape == (60, 3) and Y.shape == (60, 4)
    assert np.allclose(Y, _affine(X), atol=1e-6)
    sol = _grid_solution(PhysicalProblem.from_pde_spec(spec), ref, "manufactured", "reference", 0.0, {}, "classical")
    query = np.array([[.37, .28, .19], [1.43, .86, .74]])
    assert np.allclose(sol.predict(query), _affine(query), atol=1e-6)


@pytest.mark.parametrize("bad", ["missing_field", "wrong_shape", "partial_grid", "nan", "ambiguous_fields"])
def test_bad_vector_output_and_sampling_refused(bad):
    spec, out = _case()
    ref = _solver_output_to_ref(out, spec)
    assert ref is not None
    if bad == "missing_field":
        out.extras["reference_field_names"] = ("p", "u", "w")
        ref.pop("v")
    elif bad == "wrong_shape":
        out.result = out.result[:2]
        ref["v"] = ref["v"][:2]
    elif bad == "partial_grid":
        out.extras["coords"].pop("z")
        ref["coords"].pop("z")
    elif bad == "nan":
        out.result[0, 0, 0, 0] = float("nan")
        ref["u"][0, 0, 0] = float("nan")
    elif bad == "ambiguous_fields":
        out.extras.pop("reference_field_names")
        assert _solver_output_to_ref(out, spec) is None
        return
    assert _solver_output_to_ref(out, spec) is None
    with pytest.raises(ValueError):
        _sample_reference(ref, 8, spec.coords, spec.fields, np.random.default_rng(0))


def test_native_vector_burgers_output_converts_all_components():
    coords = ("x", "y", "z")
    fields = ("u_x", "u_y", "u_z")
    pde = PDETermSpec(kind="burgers", fields=fields, coords=coords, params={"nu": .1, "n": 8, "nt": 4})
    spec = ProblemSpec(name="burgers3d", dim=3, coords=coords, fields=fields, pde=pde,
                       domain_bounds={c: (0., 2*np.pi) for c in coords})
    out = Burgers3DSpectralSolver().solve_from_spec(spec)
    # The native solver returns its final vector field and retains trajectory
    # times as diagnostics. Explicitly select the corresponding spatial axes.
    output = SolverOutput(out.result, out.losses, {
        "coords": {c: out.extras["coords"][c] for c in coords},
        "reference_field_names": fields, "reference_field_axis": 0,
    })
    ref = _solver_output_to_ref(output, spec)
    assert ref is not None
    X, Y = _sample_reference(ref, 512, coords, fields, np.random.default_rng(1))
    assert (X.shape, Y.shape) == ((512, 3), (512, 3))
    indices = tuple(np.searchsorted(ref["coords"][c], X[:, i]) for i, c in enumerate(coords))
    assert np.allclose(Y, out.result.numpy()[:, indices[0], indices[1], indices[2]].T)


def test_legacy_fvm_trajectory_samples_named_time_axis():
    from pinneapple_simulation.numerical_solvers.fvm import FVMSolver

    coords = ("x", "y", "t")
    fields = ("u",)
    pde = PDETermSpec(kind="heat", coords=coords, fields=fields, params={"alpha": .1})
    spec = ProblemSpec(name="heat", dim=2, coords=coords, fields=fields, pde=pde,
                       domain_bounds={"x": (0., 1.), "y": (0., 2.), "t": (0., .02)})
    out = FVMSolver.from_problem_spec(spec, nx=8, ny=7, nt=3).solve_from_spec(spec)
    ref = _solver_output_to_ref(out, spec)
    assert ref is not None
    X, Y = _sample_reference(ref, 80, coords, fields, np.random.default_rng(1))
    i, j, k = (np.searchsorted(ref["coords"][c], X[:, n]) for n, c in enumerate(coords))
    assert np.allclose(Y[:, 0], out.result.numpy()[k, i, j])
    # Legacy steady-reference contract uses the final frame instead.
    steady = ProblemSpec(name="heat", dim=2, coords=("x", "y"), fields=fields,
                         pde=PDETermSpec(kind="heat", coords=("x", "y"), fields=fields),
                         domain_bounds={"x": (0., 1.), "y": (0., 2.)})
    steady_ref = _solver_output_to_ref(out, steady)
    assert steady_ref is not None and set(steady_ref["coords"]) == {"x", "y"}
    assert np.array_equal(steady_ref["u"], out.result.numpy()[-1])


def test_explicit_nonstandard_time_axis_is_not_discarded():
    spec = pp.get_preset("black_scholes_1d")
    axes = {"S": np.array([0., 100., 200.]), "tau": np.array([0., .5, 1.])}
    S, tau = np.meshgrid(*axes.values(), indexing="ij")
    expected = S + 2*tau
    ref = _solver_output_to_ref(SolverOutput(torch.tensor(expected), {}, {"coords": axes}), spec)
    assert ref is not None
    X, Y = _sample_reference(ref, 9, spec.coords, spec.fields, np.random.default_rng(0))
    assert np.allclose(Y[:, 0], X[:, 0] + 2*X[:, 1])


def test_invalid_solver_grid_does_not_retry_legacy_fallback(monkeypatch):
    import pinneapple_simulation.numerical_solvers.problem_runner as runner
    from pinneapple_simulation.numerical_solvers.fdm import FDMSolver

    spec = pp.get_preset("burgers_1d")
    bad = SolverOutput(torch.zeros((4, 4)), {}, {"coords": {"x": np.arange(4)}})
    monkeypatch.setattr(FDMSolver, "solve_from_spec", lambda *_args, **_kw: bad)

    def fail(*_args, **_kw):
        pytest.fail("legacy fallback must not be used to hide an invalid grid")

    monkeypatch.setattr(runner, "_solve_burgers_1d", fail)
    assert runner._run_reference_solver(spec, None, np.random.default_rng(0)) is None
