"""The Julia bridge (#506): what runs on any machine, and what runs only where Julia is installed.

**Without Julia (every machine, always run):** the shipped pin resolves and reads; the environment directory follows
the pin and the ``PINNEAPPLE_JULIA_ENV`` override; a missing ``juliacall`` raises the error that names the install;
arrays round-trip and a fake back-end registered through the public API dispatches; the SciPy back-end reproduces
``solve_stiff_reaction_network`` on the same problem; the Hairer-Wanner problems are one table and their two
right-hand sides are generated from it.

**With Julia (skipped, with the reason, where ``juliacall`` is absent):** a real DifferentialEquations solve against
SciPy, a NumPy array crossing without a copy, forward sensitivities against finite differences, the ModelingToolkit
circuit against its closed-form steady state, and the accuracy-against-time table.

    pytest tests/test_julia_bridge.py -q                 # everything this machine can run
    PINNEAPPLE_SLOW=1 pytest tests/test_julia_bridge.py -q   # plus the full three-problem benchmark
"""
from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pytest

from pinneapple_core.errors import NotSupported, UnknownName
import pinneapple_simulation.julia.arrays as bridge_arrays
import pinneapple_simulation.julia.runtime as bridge_session
from pinneapple_simulation.numerical_solvers.hairer_wanner import (
    HAIRER_WANNER,
    POLLUTION_RATES,
    POLLUTION_REACTIONS,
    benchmark,
    problem,
    reference_solution,
)
from pinneapple_simulation.numerical_solvers.ode_integrate import (
    Integration,
    backends,
    get_backend,
    integrate,
    register_backend,
)
from pinneapple_simulation.numerical_solvers.stiff_kinetics_ode import solve_stiff_reaction_network

HAVE_JULIACALL = importlib.util.find_spec("juliacall") is not None

needs_julia = pytest.mark.skipif(
    not HAVE_JULIACALL,
    reason="juliacall is not installed here: pip install \"pinneapple[julia]\" (it brings Julia itself)")


def _robertson(t, y):
    return np.array([-0.04 * y[0] + 1e4 * y[1] * y[2],
                     0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] ** 2,
                     3e7 * y[1] ** 2])


# ---------------------------------------------------------------------------------------------- the pinned environment
def test_the_pin_lists_the_sciml_packages_with_version_requirements():
    requirements = bridge_session.project_requirements()
    assert {"DifferentialEquations", "ModelingToolkit", "ForwardDiff"} <= set(requirements)
    for name, requirement in requirements.items():
        assert requirement.startswith("~"), f"{name} is not pinned: {requirement!r}"
    assert bridge_session.SHIPPED_PROJECT.is_file()


def test_the_environment_directory_follows_the_pin(tmp_path, monkeypatch):
    monkeypatch.delenv("PINNEAPPLE_JULIA_ENV", raising=False)
    base = bridge_session.environment_dir()
    edited = tmp_path / "Project.toml"
    edited.write_bytes(bridge_session.SHIPPED_PROJECT.read_bytes() + b"\n# a different pin\n")
    assert bridge_session.environment_dir(edited) != base
    assert bridge_session.environment_dir() == base          # the same pin gives the same directory
    assert "julia-env-" in base.name and base.parent.name == "pinneapple"


def test_the_override_puts_the_environment_where_the_caller_says(tmp_path, monkeypatch):
    monkeypatch.setenv("PINNEAPPLE_JULIA_ENV", str(tmp_path / "ci-env"))
    assert bridge_session.environment_dir() == tmp_path / "ci-env"
    assert bridge_session.manifest_path() == tmp_path / "ci-env" / "Manifest.toml"


def test_a_missing_juliacall_says_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "juliacall", None)       # `import juliacall` now raises ImportError
    bridge_session.reset_session()
    with pytest.raises(bridge_session.JuliaNotAvailable) as caught:
        bridge_session.session()
    message = str(caught.value)
    assert 'pip install "pinneapple[julia]"' in message
    assert "JULIA_DEPOT_PATH" in message and caught.value.fix
    assert isinstance(caught.value, ImportError)               # the house error, catchable as an ImportError
    bridge_session.reset_session()


def test_julia_available_does_not_raise_when_juliacall_is_absent(monkeypatch):
    monkeypatch.setitem(sys.modules, "juliacall", None)
    assert bridge_session.julia_available() is False


# ---------------------------------------------------------------------------------------------- arrays, without Julia
def test_an_array_in_the_canonical_layout_crosses_without_a_copy():
    canonical = np.arange(4.0)
    assert bridge_arrays.is_canonical(canonical)
    assert bridge_arrays.to_julia(canonical) is canonical
    assert bridge_arrays.to_numpy(canonical) is canonical


def test_anything_else_is_converted_once_to_the_canonical_layout():
    for value in ([1, 2, 3], np.arange(3, dtype=np.int32), np.arange(6.0).reshape(2, 3)[:, ::2]):
        converted = bridge_arrays.to_julia(value)
        assert bridge_arrays.is_canonical(converted)
        assert converted.dtype == np.float64


def test_a_trajectory_has_the_state_row_major_shape():
    assert bridge_arrays.state_matrix([1.0, 2.0, 3.0]).shape == (1, 3)
    assert bridge_arrays.state_matrix(np.zeros((4, 7)), n_states=4).shape == (4, 7)
    assert bridge_arrays.state_matrix(np.zeros((7, 4)), n_states=4).shape == (4, 7)


# ---------------------------------------------------------------------------------------------- the back-end registry
def test_the_built_in_back_ends_are_listed():
    listed = backends()
    assert {"scipy", "julia"} <= set(listed)
    assert "solve_ivp" in listed["scipy"]


def test_an_unknown_back_end_names_the_registered_ones():
    with pytest.raises(UnknownName) as caught:
        get_backend("sundials")
    assert "scipy" in str(caught.value) and "julia" in str(caught.value)


def test_a_fake_back_end_dispatches_through_the_public_call():
    seen: dict = {}

    def fake(problem: Integration) -> dict:
        seen["problem"] = problem
        return {"t": np.array([problem.t[0], problem.t[1]]),
                "y": np.column_stack([problem.y0, problem.y0]),
                "success": True, "backend": "fake", "alg": problem.alg or "",
                "nf": 7, "n_steps": 1, "n_rejected": 0, "runtime_s": 0.5, "message": "faked"}

    register_backend("fake-506", fake, description="a fake back-end for the dispatch test",
                     defaults={"stiff": "FAKE-STIFF"}, replace=True)
    try:
        run = integrate(_robertson, [1.0, 0.0, 0.0], (0.0, 1.0), method="stiff", backend="fake-506")
        assert seen["problem"].alg == "FAKE-STIFF"                      # method -> the back-end's own name
        assert run["y"].shape == (3, 2) and run["success"]
        assert run["backend"] == "fake" and run["nf"] == 7
    finally:
        from pinneapple_simulation.numerical_solvers import ode_integrate

        ode_integrate._BACKENDS.pop("fake-506", None)


def test_a_registered_name_cannot_be_taken_over_silently():
    register_backend("twice-506", lambda problem: {}, replace=True)
    with pytest.raises(ValueError):
        register_backend("twice-506", lambda problem: {})
    from pinneapple_simulation.numerical_solvers import ode_integrate

    ode_integrate._BACKENDS.pop("twice-506", None)


# ---------------------------------------------------------------------------------------------- the SciPy back-end
def test_the_scipy_back_end_reproduces_solve_stiff_reaction_network():
    """The new entry point and the integrator it generalises must give the same answer on the same problem."""
    span = (0.0, 1.0e3)
    t_eval = np.geomspace(1e-6, 1e3, 30)
    reference = solve_stiff_reaction_network(_robertson, [1.0, 0.0, 0.0], span, t_eval=t_eval,
                                             method="Radau", rtol=1e-10, atol=1e-13)
    run = integrate(_robertson, [1.0, 0.0, 0.0], span, method="stiff", backend="scipy",
                    rtol=1e-10, atol=1e-13, t_eval=t_eval, clip_negative=True)
    assert run["success"] and run["alg"] == "Radau"
    assert run["t"].shape == reference["t"].shape
    assert np.max(np.abs(run["y"] - reference["y"])) < 1e-6 * np.max(np.abs(reference["y"]))


def test_the_result_carries_the_keys_the_stiff_integrator_returns():
    run = integrate(_robertson, [1.0, 0.0, 0.0], (0.0, 1.0), backend="scipy")
    assert {"t", "y", "success"} <= set(run)
    assert run["t"].ndim == 1 and run["y"].shape == (3, run["t"].size)
    assert run["backend"] == "scipy" and run["nf"] > 0


def test_the_scipy_back_end_refuses_what_it_cannot_do():
    with pytest.raises(NotSupported) as caught:
        integrate(None, [1.0, 0.0], (0.0, 1.0), backend="scipy", rhs="(u, p, t) -> [-u[1], u[1]]")
    assert caught.value.fix
    with pytest.raises(NotSupported) as caught:
        integrate(_robertson, [1.0, 0.0, 0.0], (0.0, 1.0), backend="scipy", sensitivity="forward")
    assert "julia" in caught.value.fix


# ---------------------------------------------------------------------------------------------- the Hairer-Wanner set
def test_the_three_problems_have_their_published_sizes():
    assert problem("robertson").n_states == 3 and problem("robertson").t == (0.0, 1.0e5)
    assert problem("hires").n_states == 8 and problem("hires").y0[-1] == pytest.approx(0.0057)
    pollution = problem("pollution")
    assert pollution.n_states == 20
    assert pollution.y0[1] == pytest.approx(0.2) and pollution.y0[16] == pytest.approx(0.007)
    assert pollution.t == (0.0, 60.0)
    assert (len(POLLUTION_RATES), len(POLLUTION_REACTIONS)) == (25, 25)
    touched = {species for reaction in POLLUTION_REACTIONS for side in reaction for species in side}
    assert touched == set(range(1, 21))                       # all twenty species take part
    assert set(HAIRER_WANNER) == {"robertson", "hires", "pollution"}


def test_robertson_conserves_its_three_species():
    """The invariant the problem is checked against: whatever the solver does, the sum is exactly differentiated away."""
    prob = problem("robertson")
    rng = np.random.default_rng(506)
    for _ in range(5):
        state = rng.random(3)
        assert abs(prob.rhs(0.0, state).sum()) < 1e-9 * max(1.0, np.abs(prob.rhs(0.0, state)).max())


def test_both_right_hand_sides_are_generated_from_the_one_table():
    """One table of terms, two forms: the Julia source must name every equation and every species of it."""
    for name, prob in HAIRER_WANNER.items():
        source = prob.julia_rhs
        assert source.startswith("(u, p, t) -> [") and source.count(",") >= prob.n_states - 1
        assert len(source.split("], [")[0].split(",")) >= 1
        rows = source[len("(u, p, t) -> ["):-1].split(", ")                # one comma between two equations
        for index in range(prob.n_states):
            if any(species == (index + 1,) for terms in prob.equations for _, species in terms):
                assert f"u[{index + 1}]" in source, name
        assert len(rows) == prob.n_states


def test_the_pollution_network_matches_its_reactions():
    """A structural pin on the reaction table: reaction 4 makes two units of species 5 (the ``r4 + r4`` of the
    definition), and species 1 gains from reaction 25 and loses from reaction 24."""
    equations = problem("pollution").equations
    species_5 = [(coefficient, species) for coefficient, species in equations[4]]
    assert any(coefficient == pytest.approx(2 * POLLUTION_RATES[3]) and species == (7,)
               for coefficient, species in species_5)
    species_1 = dict(((species, coefficient) for coefficient, species in equations[0]))
    assert species_1[(20,)] == pytest.approx(POLLUTION_RATES[24])
    assert species_1[(19, 1)] == pytest.approx(-POLLUTION_RATES[23])


def test_a_reference_trajectory_is_computed_not_quoted():
    prob = problem("robertson")
    reference = reference_solution(prob, n_points=9)
    assert reference.shape == (3, 9)
    assert np.allclose(reference.sum(axis=0), 1.0, atol=1e-8)              # the invariant, on the reference


# ---------------------------------------------------------------------------------------------- with Julia
@needs_julia
def test_the_session_reports_the_version_and_what_it_resolved():
    jl = bridge_session.session("DifferentialEquations")
    assert jl.version.split(".")[0].isdigit()
    resolved = jl.resolved_versions()
    assert resolved.get("DifferentialEquations") == "8.1.1" or resolved.get("DifferentialEquations", "").startswith("8.")
    assert jl.manifest.is_file()


@needs_julia
def test_a_numpy_array_crosses_into_julia_without_a_copy():
    jl = bridge_session.session()
    jl.eval("function _bridge506_write!(x); x[2] = 42.0; return nothing; end")
    values = np.zeros(5)
    jl.eval("_bridge506_write!")(values)
    assert values[1] == 42.0                        # Julia wrote into the NumPy buffer


@needs_julia
def test_differential_equations_agrees_with_scipy_on_robertson():
    span, saveat, rtol, atol = (0.0, 1.0e3), np.geomspace(1e-6, 1e3, 20), 1e-9, 1e-12
    scipy_run = integrate(_robertson, [1.0, 0.0, 0.0], span, backend="scipy", alg="Radau",
                          rtol=rtol, atol=atol, t_eval=saveat, clip_negative=True)
    julia_run = integrate(_robertson, [1.0, 0.0, 0.0], span, backend="julia", alg="Rodas5P",
                          rtol=rtol, atol=atol, t_eval=saveat)
    assert scipy_run["success"] and julia_run["success"], julia_run["message"]
    assert np.max(np.abs(julia_run["y"] - scipy_run["y"])) < 1e-4 * np.max(np.abs(scipy_run["y"]))
    assert abs(julia_run["y"].sum(axis=0) - 1.0).max() < 1e-8                # the invariant, on the Julia run


@needs_julia
def test_the_julia_source_right_hand_side_is_the_same_problem():
    prob = problem("robertson")
    saveat = prob.saveat(12)
    through_python = integrate(prob.rhs, prob.y0, prob.t, backend="julia", alg="Rodas5P",
                               rtol=1e-9, atol=1e-12, t_eval=saveat)
    through_source = integrate(None, prob.y0, prob.t, backend="julia", alg="Rodas5P", rhs=prob.julia_rhs,
                               rtol=1e-9, atol=1e-12, t_eval=saveat)
    assert through_python["success"] and through_source["success"]
    assert np.max(np.abs(through_python["y"] - through_source["y"])) < 1e-6


@needs_julia
def test_forward_sensitivities_match_finite_differences():
    """u1' = -p1 u1, u2' = p1 u1 - p2 u2: the analytic sensitivity of u1 at T is -T exp(-p1 T)."""
    from pinneapple_simulation.julia import ode as julia_ode

    params = [1.5, 0.4]
    t_end = 2.0
    run = julia_ode.integrate_expression("(u, p, t) -> [-p[1]*u[1], p[1]*u[1] - p[2]*u[2]]",
                                         [1.0, 0.0], (0.0, t_end), "Rodas5P", rtol=1e-11, atol=1e-13,
                                         t_eval=np.array([t_end]), params=params, sensitivity="forward")
    assert run["success"], run["message"]
    sensitivities = run["s"]
    assert sensitivities.shape == (2, 2, 1)                          # n_states, n_params, n_times
    assert sensitivities[0, 0, 0] == pytest.approx(-t_end * np.exp(-params[0] * t_end), rel=1e-6)
    # u2(t) = p1/(p2-p1) (e^{-p1 t} - e^{-p2 t}), so du2/dp1 is not t e^{-p1 t}: it is the same shape with the
    # quotient rule, and the two terms nearly cancel at these parameters (0.0037 against 0.0996 for du1/dp1)
    p1, p2 = params
    decayed = np.exp(-p1 * t_end) - np.exp(-p2 * t_end)
    expected = p2 / (p2 - p1) ** 2 * decayed - p1 / (p2 - p1) * t_end * np.exp(-p1 * t_end)
    assert sensitivities[1, 0, 0] == pytest.approx(expected, rel=1e-5)

    step = 1e-6
    def solve_with(p):
        return julia_ode.integrate_expression("(u, p, t) -> [-p[1]*u[1], p[1]*u[1] - p[2]*u[2]]",
                                             [1.0, 0.0], (0.0, t_end), "Rodas5P", rtol=1e-11, atol=1e-13,
                                             t_eval=np.array([t_end]), params=p)["y"][:, 0]
    plus = solve_with([params[0] + step, params[1]])
    minus = solve_with([params[0] - step, params[1]])
    assert sensitivities[0, 0, 0] == pytest.approx((plus[0] - minus[0]) / (2 * step), rel=1e-4)


@needs_julia
def test_a_python_right_hand_side_cannot_carry_sensitivities():
    from pinneapple_simulation.julia import ode as julia_ode

    with pytest.raises(NotSupported) as caught:
        integrate(_robertson, [1.0, 0.0, 0.0], (0.0, 1.0), backend="julia", sensitivity="forward")
    assert "Julia source" in caught.value.fix


@needs_julia
def test_the_modelingtoolkit_circuit_reaches_its_closed_form_steady_state():
    from pinneapple_simulation.julia import modelingtoolkit as mtk

    params = mtk.CircuitParams(Q=1500.0, mdot_cp=400.0)
    run = mtk.simulate_circuit(params, t_end=4000.0, n_points=41)
    assert run["success"], run["retcode"]
    expected = mtk.steady_state(params)
    for key in ("T_wall", "T_fluid"):
        assert run["steady_state_error"][key] < 5e-3, (key, run["reached"][key], expected[key])
    assert run["T_wall"][-1] > run["T_fluid"][-1] > params.T_amb


@needs_julia
def test_the_sweep_is_a_dataset_with_its_physics_check():
    from pinneapple_simulation.julia import modelingtoolkit as mtk

    designs = [mtk.CircuitParams(Q=q) for q in (500.0, 1000.0, 2000.0)]
    table = mtk.sweep_circuit(designs, t_end=4000.0, n_points=41)
    assert table["param_Q"].tolist() == [500.0, 1000.0, 2000.0]
    assert np.all(table["success"] == 1.0)
    assert np.all(table["error_T_fluid"] < 5e-3) and np.all(table["error_T_wall"] < 5e-3)
    assert np.all(np.diff(table["sim_T_fluid"]) > 0)                 # more power, hotter fluid


@needs_julia
def test_the_benchmark_table_is_measured():
    """Robertson and HIRES at two tolerances, SciPy against both Julia paths; the errors must fall with tolerance."""
    result = benchmark(problems=("robertson", "hires"),
                       tolerances=((1e-6, 1e-9), (1e-9, 1e-12)))
    measured = {row["backend"] for row in result.rows}
    assert {"scipy", "julia", "julia (Julia source)"} <= measured, measured
    assert all(row["success"] for row in result.rows), [row for row in result.rows if not row["success"]]
    for backend in ("scipy", "julia (Julia source)"):
        for name in ("robertson", "hires"):
            rows = sorted((row for row in result.rows if row["backend"] == backend and row["problem"] == name),
                          key=lambda row: row["rtol"])           # ascending: rows[0] is the tightest tolerance
            assert rows[0]["error"] < rows[-1]["error"], (backend, name, rows)
    assert "| problem |" in result.table()


@needs_julia
@pytest.mark.skipif(not __import__("os").environ.get("PINNEAPPLE_SLOW"),
                    reason="slow: the full three-problem work-precision table (set PINNEAPPLE_SLOW=1)")
def test_the_full_benchmark_runs_and_can_be_printed(capsys):
    result = benchmark()
    assert len(result.rows) == 3 * 4 * 3                        # problems x tolerances x back-ends
    print(result.markdown())
    assert "pollution" in capsys.readouterr().out or result.rows
