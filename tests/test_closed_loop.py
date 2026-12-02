"""The closed loop (#561): acquisition -> solver -> dataset -> refit, and what it buys.

Two things are asserted here and they are different in kind. The first is the loop's *contract* — it stops where it
says it stops, it records what it did, it drives a backend of the solver registry, and a run interrupted halfway
continues into the same run. The second is the claim that justifies the loop at all: on a cheap solver it reaches the
error a Latin hypercube of the same final size reaches while spending at most 60 % of the samples, on average over
five seeds — the sample efficiency the commercial design environments sell, measured rather than assumed.

The cheap solver is an analytic response (a boundary layer 5 % of the box wide, the case
:func:`~pinneapple_data.adaptive_sampling.benchmark_adaptive` is documented on) for the measurement, and
:class:`~pinneapple_simulation.numerical_solvers.stable_fluids.StableFluids2D` behind the solver registry for the
wiring, so the loop is shown to work with a plain function *and* with a solver it has never heard of.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_analysis.bayesopt import expected_improvement
from pinneapple_orchestration.closed_loop import (
    ACQUISITIONS,
    benchmark_loop,
    closed_loop,
    registry_solver,
)
from pinneapple_registry import DatasetStore

SPACE = [{"name": "x0", "low": 0.0, "high": 1.0}, {"name": "x1", "low": 0.0, "high": 1.0}]


def boundary_layer(X: np.ndarray) -> np.ndarray:
    """``exp(-x0/0.05) + 0.2 x1``: 95 % of the response's variation sits in 5 % of the box, which is what a fixed
    design undersamples and what a boundary layer, a shock attached to a face or a cooled edge look like."""
    X = np.atleast_2d(np.asarray(X, float))
    return np.exp(-X[:, 0] / 0.05) + 0.2 * X[:, 1]


def _test_set(seed: int, n: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """A held-out grid the loop is scored on. It is not the loop's to sample: in a study these are runs of their own."""
    from scipy.stats import qmc
    X = qmc.Sobol(d=2, scramble=True, seed=seed + 99).random(n)
    return X, boundary_layer(X)


# --------------------------------------------------------------------------- the loop's contract
def test_the_loop_stops_on_the_validation_error_and_records_every_iteration():
    X_test, y_test = _test_set(seed=0)
    # 1e-2 is this problem's floor for this surrogate, not a convenient number: the loop
    # was measured to plateau at 9.7e-3 and to spend its whole budget chasing anything
    # tighter, so a 5e-3 target here would test the Gaussian process's noise floor.
    run = closed_loop(SPACE, boundary_layer, validation=(X_test, y_test), val_error_tol=1e-2, n_initial=8, batch=4,
                      max_samples=48, seed=0)

    assert run.stop_reason == "validation"
    assert run.val_error is not None and run.val_error <= 1e-2
    assert run.n_samples == len(run.X) == len(run.y) == sum(len(it.points) for it in run.iterations)
    assert run.n_samples < run.max_samples, "it stopped on the error, not on the budget"

    opening, *rest = run.iterations
    assert opening.kind == "initial" and len(opening.points) == 8 and opening.val_error is not None
    assert rest, "nothing was acquired"
    for it in rest:
        assert it.kind == "acquisition"
        # the audit trail the issue asks for: which point, why, the solver's answer, and the error after the refit
        assert len(it.points) == len(it.values) == len(it.scores) == len(it.predicted) == len(it.spread)
        assert it.n_candidates > 0 and it.why and it.val_error is not None
        assert all(np.isfinite(it.scores)) and all(np.isfinite(it.values))
        # the acquisition's answer is the solver's answer for the same point, not a relabelled one
        assert it.points == [[float(v) for v in row] for row in run.X[it.n_samples - len(it.points):it.n_samples]]
        assert it.values == [float(v) for v in run.y[it.n_samples - len(it.points):it.n_samples]]

    # the error trend is monotone enough to be a trend: the last iteration is better than the opening design
    assert run.val_error < opening.val_error
    assert run.samples_to_reach(1e-2) == run.n_samples       # the target it actually met, at the batch it met it
    report = run.report()
    assert report["n_samples"] == run.n_samples and report["stop_reason"] == "validation"
    assert len(run.to_dict()["iteration_table"]) == len(run.iterations)


def test_a_budget_of_samples_ends_the_loop_when_no_tolerance_is_given():
    run = closed_loop(SPACE, boundary_layer, n_initial=6, batch=3, max_samples=15, seed=1)
    assert run.stop_reason == "budget"
    assert run.n_samples == 15
    assert run.val_error is None and run.samples_to_reach(1.0) is None
    assert [it.n_samples for it in run.iterations] == [6, 9, 12, 15]


def test_the_two_acquisitions_score_differently_and_ei_is_the_bayesopt_one():
    """``"ei"`` is :func:`~pinneapple_analysis.bayesopt.expected_improvement` itself, read at the picked points."""
    assert ACQUISITIONS == ("uncertainty", "ei")
    X_test, y_test = _test_set(seed=2)
    uncertainty = closed_loop(SPACE, boundary_layer, validation=(X_test, y_test), n_initial=8, batch=4,
                              max_samples=20, acquisition="uncertainty", seed=2)
    ei = closed_loop(SPACE, boundary_layer, validation=(X_test, y_test), n_initial=8, batch=4, max_samples=20,
                     acquisition="ei", seed=2)

    assert uncertainty.iterations[1].points != ei.iterations[1].points, "the acquisition changed nothing"
    for it in ei.iterations[1:]:
        best = float(np.min(ei.y[:it.n_samples - len(it.points)]))
        np.testing.assert_allclose(it.scores, expected_improvement(it.predicted, it.spread, best, 0.01), rtol=1e-6)
    for it in uncertainty.iterations[1:]:
        np.testing.assert_allclose(it.scores, it.spread, rtol=1e-12)


def test_a_validation_tolerance_without_a_validation_set_is_refused():
    with pytest.raises(ValueError, match="validation"):
        closed_loop(SPACE, boundary_layer, val_error_tol=1e-2, max_samples=16)
    with pytest.raises(ValueError, match="acquisition"):
        closed_loop(SPACE, boundary_layer, acquisition="thompson", max_samples=16)
    with pytest.raises(ValueError, match="n_initial"):
        closed_loop(SPACE, boundary_layer, n_initial=16, max_samples=16)
    with pytest.raises(ValueError, match=r"\(n,\)"):
        closed_loop(SPACE, lambda X: np.ones((len(X), 2)), max_samples=16)


# --------------------------------------------------------------------------- the dataset store, and resuming
def test_the_dataset_is_written_to_the_store_and_a_run_resumes_into_the_same_run(tmp_path):
    store = DatasetStore(str(tmp_path / "datasets"))
    straight = closed_loop(SPACE, boundary_layer, n_initial=6, batch=3, max_samples=18, seed=3,
                           store=store, problem_id="layer")
    assert store.list_scenarios("layer") == ["0000", "0001", "0002", "0003", "0004"]
    saved = store.load("layer", "0004")
    np.testing.assert_allclose(saved["coords"], straight.X)
    np.testing.assert_allclose(saved["fields"]["value"], straight.y)
    assert saved["metadata"]["iteration"]["index"] == 4

    other = DatasetStore(str(tmp_path / "other"))
    half = closed_loop(SPACE, boundary_layer, n_initial=6, batch=3, max_samples=12, seed=3,
                       store=other, problem_id="layer")
    resumed = closed_loop(SPACE, boundary_layer, n_initial=6, batch=3, max_samples=18, seed=3,
                          store=other, problem_id="layer", resume=True)

    assert resumed.n_samples == straight.n_samples == 18
    np.testing.assert_allclose(resumed.X, straight.X, atol=0.0)
    np.testing.assert_allclose(resumed.y, straight.y, rtol=1e-12)
    assert [it.points for it in resumed.iterations] == [it.points for it in straight.iterations]
    assert [it.index for it in resumed.iterations] == [it.index for it in straight.iterations]
    assert len(half.iterations) < len(straight.iterations)


# --------------------------------------------------------------------------- through the solver registry
def _vortex_energy(strength: float, viscosity: float, *, n: int = 32, t_end: float = 0.8) -> tuple[float, float]:
    """A 2-D periodic box, one Gaussian vortex of ``strength`` and core ``1/5`` of the box, decaying for ``t_end``:
    returns the kinetic energy left and the peak speed. Cheap (a few dozen spectral steps), deterministic, and a
    flow model rather than an analytic formula — the point is a solver behind the registry, not a parabola."""
    from pinneapple_simulation.numerical_solvers.stable_fluids import StableFluids2D

    box = StableFluids2D(n, n, length=(1.0, 1.0), viscosity=viscosity, scalar_dissipation=0.0)
    x = (np.arange(n) + 0.5) / n
    dx, dy = x[None, :] - 0.5, x[:, None] - 0.5
    core = np.exp(-(dx ** 2 + dy ** 2) / (2 * 0.16 ** 2))
    state = box.initial_state(np.stack([-strength * dy * core, strength * dx * core]))
    state = box.run(state, t_end, courant=0.4)
    return float(np.mean((state.velocity ** 2).sum(axis=0))), float(np.sqrt((state.velocity ** 2).sum(axis=0)).max())


@pytest.fixture
def stable_fluids_backend():
    """A registry backend over :class:`StableFluids2D`, the in-process shape the solver contract allows: nothing to
    install, nothing to launch, and the loop cannot tell it from OpenFOAM."""
    from pinneapple_simulation.external_solvers import get_solver, register_solver
    from pinneapple_simulation.external_solvers.contract import (
        MODULE,
        OPAQUE,
        EnvironmentReport,
        ExternalSolver,
        Requirement,
        RunHandle,
        SolverCase,
        SolverResults,
        SolverState,
        SolverStatus,
        classify_run,
    )

    class VortexCase(SolverCase):
        """The neutral case the study stages: two design parameters and the response the loop reads back."""

        @classmethod
        def vortex(cls, strength: float, viscosity: float) -> SolverCase:
            return cls(physics=OPAQUE, dimension=2, parameters={"strength": float(strength),
                                                                "viscosity": float(viscosity)})

    class StableFluidsBackend(ExternalSolver):
        name = "stable-fluids"
        kind = "stable-fluids"
        converged_markers = (r"^stable-fluids: solved$",)
        divergence_markers = (r"non-finite",)

        def _requirements(self):
            return (Requirement(MODULE, "numpy", True, np.__version__),)

        def prepare(self, case: SolverCase) -> str:
            self.case = case
            return str(self.workdir)

        def _start(self, timeout):
            p = self.case.parameters
            energy, peak = _vortex_energy(p["strength"], p["viscosity"])
            self._scalars = {"energy": energy, "peak_speed": peak}
            finite = bool(np.isfinite(energy))
            self.log_path.write_text("stable-fluids: solved\n" if finite else "non-finite energy\n")
            status = classify_run(backend=self.name, log=self.log_path.read_text(), returncode=0 if finite else 1,
                                  converged=self.converged_markers, divergence=self.divergence_markers,
                                  version=self._known_version())
            return RunHandle.new(self.name, self.workdir, log_path=self.log_path, status=status)

        def _classify(self, handle, returncode):
            return classify_run(backend=self.name, log=handle.read_log(), returncode=returncode,
                                converged=self.converged_markers, divergence=self.divergence_markers,
                                version=self._known_version())

        def _results(self):
            return SolverResults(backend=self.name, version=self.version(), scalars=dict(self._scalars),
                                 provenance={"physics_domain": "incompressible_flow", "status": "converged"})

    _ = (EnvironmentReport, SolverState, SolverStatus)      # imported for the contract's own names, not used here
    register_solver(StableFluidsBackend, replace=True)
    try:
        yield get_solver("stable-fluids")
    finally:
        from pinneapple_simulation.external_solvers.contract import SOLVERS
        SOLVERS.pop("stable-fluids", None)


def test_the_loop_drives_a_solver_it_has_never_heard_of(stable_fluids_backend, monkeypatch):
    """The same loop, with a registry backend as the expensive path: the response comes out of the solver, not the
    formula, and every point the acquisition picked carries the solver's own number."""
    from pinneapple_simulation.external_solvers.contract import SolverCase

    monkeypatch.chdir(pytest.importorskip("tempfile").mkdtemp())
    space = [{"name": "strength", "low": 0.6, "high": 1.4}, {"name": "viscosity", "low": 0.01, "high": 0.08}]
    solver = registry_solver("stable-fluids",
                             lambda p: SolverCase(physics="opaque", dimension=2, parameters=dict(p)),
                             "energy", names=("strength", "viscosity"), workers=2)

    run = closed_loop(space, solver, n_initial=4, batch=2, max_samples=8, seed=0, n_candidates=128)

    assert run.stop_reason == "budget" and run.n_samples == 8
    assert all(np.isfinite(run.y)) and np.all(run.y > 0.0)
    for it in run.iterations:
        for row, value in zip(it.points, it.values, strict=True):
            energy, _ = _vortex_energy(float(row[0]), float(row[1]))
            assert value == pytest.approx(energy, rel=1e-12)
    # the response is the decaying vortex the parameters ask for: more viscosity, less energy left
    assert run.y[np.argmax(run.X[:, 1])] < run.y[np.argmin(run.X[:, 1])]


# --------------------------------------------------------------------------- the measurement
def test_the_loop_reaches_the_latin_hypercube_error_with_at_most_sixty_percent_of_the_samples():
    """The acceptance of #561, measured: five seeds, the same surrogate and the same held-out grid on both arms.

    The claim is not "a better design at the same cost" but "the same answer for less", so the target is the RMSE a
    Latin hypercube of ``n_reference`` samples reaches, and what is counted is the samples the loop needed to get
    there. Averaged over the five seeds, that has to be at most 60 % of the hypercube's.
    """
    result = benchmark_loop(boundary_layer, SPACE, n_reference=64, repeats=5, n_test=1024, seed=0,
                            n_initial=8, batch=4, n_candidates=2048)

    assert [row["repeat"] for row in result["rows"]] == [0, 1, 2, 3, 4]
    for row in result["rows"]:
        assert row["ratio"] == row["n_active"] / row["n_reference"]
        assert row["n_active"] >= 8, "the opening design alone cannot be the answer"
    assert result["mean_ratio"] <= 0.60, result["rows"]
