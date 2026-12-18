"""The JAX-Fluids bridge: the exact Riemann solution it is judged against, the case it writes, the frame it reads
back, and the gradient it differentiates (#479).

Two halves, on purpose. The **exact solution** and the **case writer's dictionaries** are checked without the
optional package: the reference the Sod measurement is judged against must be right even on a machine that has never
installed the backend, and the writer is a function of the numbers. Everything that needs ``jaxfluids`` -- the
``InputManager`` accepting the dictionaries, a real run's HDF5 read back, the neutral schema and the gradient against
a finite difference -- calls :func:`pytest.importorskip`, so the default interpreter skips instead of failing, the
same way ``fenicsx`` and ``mbdyn`` are handled.

The tolerances below are the measured agreement, not slack: each one says in its comment what the benchmark measured
and why the bound is where it is.
"""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_physics.pde_environment.presets.astrophysics import sod_exact_solution
from pinneapple_simulation.external_solvers import jaxfluids

# =========================================================================== the reference, without the backend
# The classic Sod data: (density, velocity, pressure) on each side of x = 0.5, gamma = 1.4.
LEFT = (1.0, 0.0, 1.0)
RIGHT = (0.125, 0.0, 0.1)
GAMMA = 1.4
TIME = 0.2


def _probe(speed: float, *, time: float = TIME, interface: float = 0.5) -> dict[str, np.ndarray]:
    """The exact solution at the point of similarity ``speed = (x - x0) / t``."""
    return sod_exact_solution(np.array([interface + speed * time]), time, gamma=GAMMA)


def test_the_far_states_are_the_two_states_the_problem_starts_from():
    """At t = 0.2 the undisturbed left and right are still exactly what was put there -- the ends of the fan."""
    solution = sod_exact_solution(np.array([0.01, 0.99]), TIME, gamma=GAMMA)
    assert solution["rho"][0] == pytest.approx(LEFT[0], rel=1e-15)
    assert solution["u"][0] == pytest.approx(LEFT[1], abs=1e-15)
    assert solution["p"][0] == pytest.approx(LEFT[2], rel=1e-15)
    assert solution["rho"][1] == pytest.approx(RIGHT[0], rel=1e-15)
    assert solution["u"][1] == pytest.approx(RIGHT[1], abs=1e-15)
    assert solution["p"][1] == pytest.approx(RIGHT[2], rel=1e-15)


def test_the_star_pressure_is_the_published_one_for_the_classic_sod_data():
    """``p* = 0.30313`` and ``u* = 0.92745`` for Sod's data, from Toro (2009) Table 4.1.

    The values are also *derived* here rather than only compared: the pressure function of a shock on the right and a
    rarefaction on the left must vanish at ``p*`` with the two states' mass fluxes matched, and the residual is
    asserted separately below.
    """
    solution = sod_exact_solution(np.array([0.5]), TIME, gamma=GAMMA)
    assert solution["p_star"] == pytest.approx(0.30313, abs=1e-5)
    assert solution["u_star"] == pytest.approx(0.92745, abs=1e-5)


def test_the_star_pressure_is_a_root_of_the_pressure_function():
    """The returned ``p*`` solves Riemann's pressure equation -- checked against an independent bisection.

    The bisection is written here, not called from the module: a root found by the solver's own Newton iteration and
    then "confirmed" by the same iteration would be a number agreeing with itself.
    """
    solution = sod_exact_solution(np.array([0.5]), TIME, gamma=GAMMA)
    p_star = float(solution["p_star"])
    c_l = np.sqrt(GAMMA * LEFT[2] / LEFT[0])
    c_r = np.sqrt(GAMMA * RIGHT[2] / RIGHT[0])

    def f_k(p: float, state: tuple[float, float, float], c: float) -> float:
        rho, _, pressure = state
        if p > pressure:                                   # shock: Toro (2009) eq. 4.6
            a = 2.0 / ((GAMMA + 1) * rho)
            b = (GAMMA - 1) / (GAMMA + 1) * pressure
            return (p - pressure) * np.sqrt(a / (p + b))
        return 2 * c / (GAMMA - 1) * ((p / pressure) ** ((GAMMA - 1) / (2 * GAMMA)) - 1)   # rarefaction, eq. 4.7

    def pressure_function(p: float) -> float:
        return f_k(p, LEFT, c_l) + f_k(p, RIGHT, c_r) + (RIGHT[1] - LEFT[1])

    assert pressure_function(p_star) == pytest.approx(0.0, abs=1e-12)
    low, high = 1e-6, 10.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if pressure_function(low) * pressure_function(middle) <= 0.0:
            high = middle
        else:
            low = middle
    assert p_star == pytest.approx(0.5 * (low + high), rel=1e-12)


def test_the_contact_separates_two_densities_at_one_pressure_and_one_velocity():
    """Across the contact the density jumps and pressure and velocity do not -- it is a material interface."""
    solution = sod_exact_solution(np.array([0.5]), TIME, gamma=GAMMA)
    u_star = float(solution["u_star"])
    left = _probe(u_star - 1e-6)
    right = _probe(u_star + 1e-6)
    assert left["rho"][0] == pytest.approx(0.42632, abs=1e-4)
    assert right["rho"][0] == pytest.approx(0.26557, abs=1e-4)
    assert left["rho"][0] > right["rho"][0]
    assert left["p"][0] == pytest.approx(right["p"][0], rel=1e-12)
    assert left["u"][0] == pytest.approx(right["u"][0], rel=1e-12)


def test_the_right_wave_is_a_shock_and_the_rankine_hugoniot_conditions_hold_across_it():
    """The jump conditions across the right shock, with the shock speed bracketed from the profile itself.

    ``mass: [rho (u - S)] = 0`` and ``momentum: [rho u (u - S) + p] = 0``. The speed is located by bisection on the
    profile (star region on one side, undisturbed right on the other), so the residuals can only be as small as the
    bracket -- which is what the tolerance is set from.
    """
    solution = sod_exact_solution(np.array([0.5]), TIME, gamma=GAMMA)
    low, high = float(solution["u_star"]), 5.0          # the shock is supersonic and ahead of the contact
    for _ in range(200):
        middle = 0.5 * (low + high)
        if float(_probe(middle)["rho"][0]) > 0.2:       # still the star region (rho*_R = 0.2656)
            low = middle
        else:
            high = middle
    speed = 0.5 * (low + high)
    behind = _probe(low - 1e-9)
    ahead = _probe(high + 1e-9)

    def rho_u_p(frame: dict[str, np.ndarray]) -> tuple[float, float, float]:
        return float(frame["rho"][0]), float(frame["u"][0]), float(frame["p"][0])

    (rho_b, u_b, p_b) = rho_u_p(behind)
    (rho_a, u_a, p_a) = rho_u_p(ahead)
    assert rho_b > rho_a and p_b > p_a and speed > u_a
    assert rho_b * (u_b - speed) == pytest.approx(rho_a * (u_a - speed), abs=1e-9)
    assert (rho_b * u_b * (u_b - speed) + p_b) == pytest.approx(rho_a * u_a * (u_a - speed) + p_a, abs=1e-9)


def test_the_profile_is_the_initial_step_at_time_zero_and_ordered_afterwards():
    """``t -> 0`` collapses the solution onto the two states, and at ``t > 0`` the waves stand in order."""
    x = np.linspace(0.002, 0.998, 9)
    initial = sod_exact_solution(x, 1e-12, gamma=GAMMA)
    assert np.all(initial["rho"][x < 0.5] == pytest.approx(LEFT[0]))
    assert np.all(initial["rho"][x > 0.5] == pytest.approx(RIGHT[0]))

    # left to right at t = 0.2: the rarefaction falls, the star region is flat, the contact drops, the shock jumps
    speeds = np.linspace(-2.0, 2.0, 200001)
    solution = sod_exact_solution(0.5 + speeds * TIME, TIME, gamma=GAMMA)
    assert np.all(np.diff(solution["p"]) <= 1e-12)       # pressure never rises across the problem
    assert solution["rho"][0] == pytest.approx(LEFT[0]) and solution["rho"][-1] == pytest.approx(RIGHT[0])
    assert np.all(solution["rho"][speeds < -1.3] == pytest.approx(LEFT[0]))   # ahead of the rarefaction head
    assert solution["rho"].min() == pytest.approx(RIGHT[0])


# =========================================================================== the case writer, without the backend
def test_the_case_writer_puts_the_two_states_in_the_expression_the_solver_evaluates():
    """The initial condition is a string; evaluating it is what JAX-Fluids does, so it is evaluated here."""
    case = jaxfluids.case_setup(cells=6, x_range=(0.0, 1.0))
    grid = np.array([0.1, 0.4, 0.5, 0.6, 0.9])
    density = eval(case["initial_condition"]["rho"])(grid)                        # noqa: S307 - our own string
    pressure = eval(case["initial_condition"]["p"])(grid)                         # noqa: S307
    assert np.all(density[grid <= 0.5] == LEFT[0]) and np.all(density[grid > 0.5] == RIGHT[0])
    assert np.all(pressure[grid <= 0.5] == LEFT[2]) and np.all(pressure[grid > 0.5] == RIGHT[2])
    assert case["domain"]["x"]["cells"] == 6 and case["domain"]["x"]["range"] == [0.0, 1.0]
    assert case["material_properties"]["equation_of_state"]["specific_heat_ratio"] == GAMMA
    assert case["boundary_conditions"]["north"]["type"] == "INACTIVE"


def test_the_case_writer_refuses_numbers_that_are_not_a_problem():
    with pytest.raises(ValueError, match="at least two cells"):
        jaxfluids.case_setup(cells=1)
    with pytest.raises(ValueError, match="outside the domain"):
        jaxfluids.case_setup(cells=10, x_range=(0.6, 1.0))
    with pytest.raises(ValueError, match="must increase"):
        jaxfluids.case_setup(cells=10, x_range=(1.0, 0.0))
    with pytest.raises(ValueError, match="density must be positive"):
        jaxfluids.RiemannProblem(left=(0.0, 0.0, 1.0))
    with pytest.raises(ValueError, match="gamma"):
        jaxfluids.RiemannProblem(gamma=1.0)
    with pytest.raises(ValueError, match="CFL"):
        jaxfluids.numerical_setup(cfl=0.0)


def test_the_numerical_setup_is_the_scheme_the_measurement_reports():
    numerical = jaxfluids.numerical_setup(cfl=0.4)
    godunov = numerical["conservatives"]["convective_fluxes"]["godunov"]
    assert godunov["reconstruction_stencil"] == "WENO5-Z" and godunov["riemann_solver"] == "HLLC"
    assert numerical["conservatives"]["time_integration"] == {"integrator": "RK3", "CFL": 0.4}
    assert numerical["precision"]["is_double_precision_compute"] is True


def test_the_parameter_vector_is_the_two_states_in_the_documented_order():
    problem = jaxfluids.RiemannProblem(left=(2.0, 0.5, 3.0), right=(0.25, -0.5, 0.3))
    assert problem.parameters == (2.0, 0.25, 0.5, -0.5, 3.0, 0.3)
    assert jaxfluids.Sod.parameters == (1.0, 0.125, 0.0, 0.0, 1.0, 0.1)
    back = problem.with_parameters(problem.parameters)
    assert back == problem


def test_the_initial_condition_vector_is_the_stair_the_case_file_describes():
    """The traced vector and the string the solver evaluates have to agree, or the two paths solve two problems."""
    x = np.array([0.1, 0.4, 0.6, 0.9])
    state = np.asarray(jaxfluids.initial_condition(np.array(jaxfluids.Sod.parameters), x))
    assert state.shape == (5, x.size)
    assert np.all(state[0][x <= 0.5] == LEFT[0]) and np.all(state[0][x > 0.5] == RIGHT[0])
    assert np.all(state[4][x <= 0.5] == LEFT[2]) and np.all(state[4][x > 0.5] == RIGHT[2])
    assert np.all(state[2] == 0.0) and np.all(state[3] == 0.0)      # no transverse velocity in a 1-D case
    with pytest.raises(ValueError, match="expected 6 parameters"):
        jaxfluids.initial_condition(np.zeros(3), x)


def test_availability_answers_instead_of_raising():
    """Both questions are asked on every machine, including the ones without the package -- neither may raise."""
    assert isinstance(jaxfluids.available(), bool)
    found = jaxfluids.version()
    assert found is None or isinstance(found, str)
    if jaxfluids.available():
        assert found is not None and len(found) > 0


def test_the_install_hint_names_the_git_url_because_there_is_no_wheel():
    """``jaxfluids`` is not on PyPI, so an install hint that says ``pip install jaxfluids`` sends a user nowhere."""
    assert jaxfluids.GIT_URL == "git+https://github.com/tumaer/JAXFLUIDS.git"
    assert f"{jaxfluids.GIT_URL}@{jaxfluids.PINNED_COMMIT}" in jaxfluids.INSTALL_HINT
    assert "pip install jaxfluids" not in jaxfluids.INSTALL_HINT
    assert jaxfluids.LICENCE == "GPL-3.0"


def test_the_l1_error_of_a_field_against_itself_is_zero_and_against_a_constant_is_the_area():
    """The norm the Sod measurement reports, on a case whose answer is known without a solver."""
    x = (np.arange(400) + 0.5) / 400                          # cell centres of the unit interval
    values = np.full_like(x, 3.0)
    assert jaxfluids.l1_error(values, values, x) == pytest.approx(0.0)
    assert jaxfluids.l1_error(values, np.zeros_like(x), x) == pytest.approx(3.0, rel=1e-12)
    with pytest.raises(ValueError, match="points"):
        jaxfluids.l1_error(values, np.zeros(3), x)


# =========================================================================== everything that needs the backend
def _tiny_run(directory, *, cells: int = 24, end_time: float = 0.02):
    problem = jaxfluids.RiemannProblem(end_time=end_time)
    return jaxfluids.run_case(directory, problem=problem, cells=cells,
                              case=jaxfluids.case_setup(problem, cells=cells, save_dt=end_time / 2))


def test_the_version_the_bridge_was_measured_against_is_the_one_installed():
    """A pin, not a formality: the reader reads one HDF5 layout and ``_feed_forward`` is one private signature.

    When this fails the answer is to re-measure -- the case schema, the file layout and the trajectory the
    differentiable path relies on are all read off the installed version -- and then to move the pin, never to
    loosen this assertion.
    """
    pytest.importorskip("jaxfluids")
    assert jaxfluids.version() == jaxfluids.PINNED_VERSION, (
        f"the bridge was measured against jaxfluids {jaxfluids.PINNED_VERSION} ({jaxfluids.PINNED_COMMIT}); "
        f"{jaxfluids.version()} is installed, so the reader, the case schema and the feed-forward signature "
        f"have to be re-checked before the pin moves")


def test_the_written_dictionaries_are_a_case_the_input_manager_accepts(tmp_path):
    """The round trip the issue asks for: our two dictionaries in, a ``SimulationManager`` out, no file edited."""
    pytest.importorskip("jaxfluids")
    from jaxfluids import InputManager

    case = jaxfluids.case_setup(cells=32, x_range=(0.0, 2.0))
    written = jaxfluids.write_case(tmp_path, case=case)
    assert written["case"].is_file() and written["numerical"].is_file()

    manager = InputManager(case, jaxfluids.numerical_setup())
    assert manager.domain_information.device_number_of_cells[0] == 32
    assert manager.case_setup.general_setup.end_time == pytest.approx(0.2)
    assert manager.case_setup.general_setup.case_name == "sod"
    assert manager.numerical_setup.conservatives.time_integration.CFL == pytest.approx(0.5)
    # the same dictionaries read back from the files it wrote must build the same case
    from_file = InputManager(str(written["case"]), str(written["numerical"]))
    assert from_file.domain_information.device_number_of_cells[0] == 32
    assert from_file.case_setup.general_setup.end_time == pytest.approx(0.2)


def test_a_real_run_writes_frames_and_the_reader_returns_them(tmp_path):
    """The reader on an HDF5 a real run produced -- not on a file this test built."""
    pytest.importorskip("jaxfluids")
    run = _tiny_run(tmp_path)

    assert len(run.solutions) >= 2 and run.newest.is_file()
    assert run.frame_times == sorted(run.frame_times)
    # the time in the file name is rounded to ten decimals by the writer, so it is the dataset that is exact
    assert run.frame_times[-1] == pytest.approx(jaxfluids.read_solution(run.newest)["time"], abs=1e-10)
    assert jaxfluids.latest_solution(tmp_path) == run.newest

    frame = jaxfluids.read_solution(run.newest)
    cells = frame["x"].size
    assert frame["density"].shape == (cells,) and frame["pressure"].shape == (cells,)
    assert frame["velocity"].shape == (cells, 1) and frame["velocity_x"].shape == (cells,)
    assert frame["x_faces"].size == cells + 1                 # the face grid is one longer than the centres
    assert frame["x"][0] > frame["x_faces"][0] and frame["x"][-1] < frame["x_faces"][-1]
    assert np.all(np.isfinite(frame["density"])) and np.all(frame["density"] > 0.0)
    assert frame["density"].min() <= 0.2 < frame["density"].max()      # the initial step is still in there

    with pytest.raises(FileNotFoundError, match="no data_"):
        jaxfluids.latest_solution(tmp_path / "empty")


def test_the_frame_becomes_the_neutral_schema_and_the_upd(tmp_path):
    """``SolverResults`` and ``to_upd()``: the shape every external solver in the library answers in."""
    pytest.importorskip("jaxfluids")
    pytest.importorskip("xarray")                             # what PhysicalSample reads fields with
    run = _tiny_run(tmp_path)
    results = run.results()

    assert results.backend == "jaxfluids" and results.version == jaxfluids.version()
    assert set(results.fields) == {"density", "pressure", "velocity"}
    assert results.scalars["cells"] == results.fields["density"].size
    assert results.scalars["time"] == pytest.approx(jaxfluids.read_solution(run.newest)["time"], abs=1e-12)
    assert results.coords["x"].shape == results.fields["density"].shape
    assert results.provenance["licence"] == "GPL-3.0" and results.units == {}

    sample = results.to_upd()
    assert set(sample.state) == {"density", "pressure", "velocity"}
    assert tuple(sample.state["density"].shape) == (results.scalars["cells"],)


def test_a_frame_is_judged_against_the_exact_solution_at_its_own_time(tmp_path):
    """A short run of the Sod case, its error finite and small -- the measurement's machinery end to end."""
    pytest.importorskip("jaxfluids")
    run = _tiny_run(tmp_path, cells=40, end_time=0.02)
    frame = jaxfluids.read_solution(run.newest)
    error = jaxfluids.compare_to_exact(frame)

    assert error["time"] == pytest.approx(frame["time"], abs=1e-12)
    assert 0.0 < error["l1_density"] < 0.05           # 40 cells, a tenth of the way into the problem
    # the same frame judged at the wrong instant must be worse: this is why the time comes from the frame
    later = jaxfluids.compare_to_exact(frame, time=frame["time"] + 0.02)
    assert later["l1_density"] > error["l1_density"]


def test_the_private_feed_forward_behaves_the_way_the_wrapper_relies_on():
    """``_feed_forward`` is private; this pins what the differentiable path assumes about it.

    The first frame must be the initial condition the caller handed in (``x = 0.5`` is a face of a 24-cell domain,
    so twelve cells stand at each state), the trajectory must have one frame more than there are steps, and the times
    must be the fixed-step times -- not the CFL-adapted ones the conventional run uses.
    """
    pytest.importorskip("jaxfluids")
    result = jaxfluids.feed_forward(cells=24, outer_steps=5, dt=1e-3)

    trajectory, times = result.as_arrays()
    assert trajectory.shape[0] == 6 and times.shape == (6,)
    assert times[0] == pytest.approx(0.0) and times[1] == pytest.approx(1e-3, rel=1e-12)
    assert np.allclose(np.diff(times), 1e-3, rtol=1e-12)

    first = result.frame(0)
    assert first.shape == (5, 24)
    assert np.all(first[0][:12] == LEFT[0]) and np.all(first[0][12:] == RIGHT[0])
    assert np.all(first[1] == 0.0) and np.all(first[4][:12] == LEFT[2]) and np.all(first[4][12:] == RIGHT[2])
    # and the step really moved something: the rarefaction has started by the last frame
    assert result.frame(-1)[0].min() < LEFT[0]


def test_the_gradient_agrees_with_a_finite_difference_on_a_short_horizon():
    """20 steps, 50 cells: the reverse pass and a central difference agree to 1.7e-7 (the benchmark's row).

    The tolerance is 1e-5, two orders above the measured agreement, because the finite difference's own step moves it
    by that much between runs of the two.
    """
    pytest.importorskip("jaxfluids")
    from benchmarks.jaxfluids.gradient_check import BASE, quadratic

    params = np.asarray(BASE)
    gradient = jaxfluids.forward_and_grad(quadratic, params=params, cells=50, outer_steps=20, dt=1e-3,
                                          keep_trajectory=False)
    difference = jaxfluids.finite_difference(quadratic, params, step=1e-6, cells=50, outer_steps=20, dt=1e-3)

    assert gradient.gradient.shape == (6,)
    assert np.all(np.isfinite(gradient.gradient)) and gradient.trajectory is None
    assert np.max(np.abs(gradient.gradient - difference)) < 1e-5
    assert float(gradient.value) == pytest.approx(float(quadratic(*jaxfluids.feed_forward(
        params, cells=50, outer_steps=20, dt=1e-3).as_arrays())), rel=1e-12)
    assert gradient.times[-1] == pytest.approx(0.02, rel=1e-12)


def test_the_tangent_is_the_derivative_the_reverse_pass_drifts_away_from():
    """100 steps: ``jax.jvp`` stays at 1e-9 of the finite difference while ``jax.grad`` is 5.7e-4 off.

    Both numbers are the benchmark's, and both bounds are pins: the forward pass is asserted tight, the reverse pass
    is asserted only to stay inside 2e-3 so a regression that makes it worse is caught without the test pretending
    the drift is not there.
    """
    pytest.importorskip("jaxfluids")
    from benchmarks.jaxfluids.gradient_check import BASE, quadratic

    params = np.asarray(BASE)
    difference = jaxfluids.finite_difference(quadratic, params, step=1e-6, cells=50, outer_steps=100, dt=1e-3)
    tangent = jaxfluids.forward_and_tangent(quadratic, params=params, cells=50, outer_steps=100, dt=1e-3)
    gradient = jaxfluids.forward_and_grad(quadratic, params=params, cells=50, outer_steps=100, dt=1e-3,
                                          keep_trajectory=False)

    assert abs(tangent - float(np.sum(difference))) < 1e-6
    assert np.max(np.abs(gradient.gradient - difference)) < 2e-3
