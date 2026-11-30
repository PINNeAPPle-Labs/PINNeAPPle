"""The explicit crash solver against the physics it has to reproduce, not against itself."""
import numpy as np
import pytest

from pinneapple_simulation.numerical_solvers.crash_cases import (
    DESIGN_BOUNDS,
    END_TIME_MAX,
    END_TIME_VERIFIED,
    bumper_beam_assembly,
    pole_impact,
)
from pinneapple_simulation.numerical_solvers.crash_fem import (
    CrashSolver,
    Material,
    RigidPole,
    RigidWall,
    qoi_from_history,
)
from pinneapple_simulation.numerical_solvers.solid_fem import box_mesh

STEEL = Material(rho=7.8e3, E=2.1e11, nu=0.3, yield_stress=6e8, hardening=4e8)
ELASTIC = Material(rho=7.8e3, E=2.1e11, nu=0.3, yield_stress=1e12)          # never reaches the yield surface
BAR = box_mesh(0.10, 0.02, 0.02, 10, 2, 2)                                  # 10 mm cells, 5 x 2 x 2 mm cross-section


def test_rigid_rotation_carries_no_strain():
    """A body turned by any angle is stress free: the corotational measure has to give exactly zero strain."""
    ang = np.radians(40.0)
    R = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
    solver = CrashSolver(BAR, material=ELASTIC, end_time=1e-6, frames=2)
    u = BAR.nodes @ R.T - BAR.nodes
    solver.u = u
    eps, _ = solver._strain_at_gauss_points()
    assert np.abs(eps).max() < 1e-12
    assert solver.energies()["elastic"] < 1e-9


def test_uniaxial_elastic_strain_matches_hooke():
    """``sigma_xx = D_11 eps_xx`` on a uniform strain state — the strain measure and D agree on units and on shear."""
    solver = CrashSolver(BAR, material=ELASTIC, end_time=1e-6, frames=2)
    eps_xx = 1e-3
    solver.u = np.c_[eps_xx * BAR.nodes[:, 0], np.zeros(len(BAR.nodes)), np.zeros(len(BAR.nodes))]
    solver.step()
    assert solver.sig[..., 0].mean() == pytest.approx(solver.D_e[0, 0, 0] * eps_xx, rel=1e-6)


def test_return_map_lands_on_the_hardening_surface():
    """After yielding, the von Mises stress equals ``yield + hardening * eps_p`` at every integration point."""
    solver = CrashSolver(BAR, material=STEEL, end_time=1e-6, frames=2)
    solver.u = np.c_[0.01 * BAR.nodes[:, 0], np.zeros(len(BAR.nodes)), np.zeros(len(BAR.nodes))]     # 1 % axial
    solver.step()
    dev = solver.sig[0, :, :3] - solver.sig[0, :, :3].mean(-1, keepdims=True)
    q = np.sqrt(1.5 * (dev ** 2).sum(-1) + 3.0 * (solver.sig[0, :, 3:] ** 2).sum(-1))
    surface = STEEL.yield_stress + STEEL.hardening * solver.eps_p[0]
    assert np.allclose(q, surface, rtol=1e-6)


def test_central_difference_conserves_energy_without_contact():
    """KE + internal energy stays put over a long elastic oscillation (the scheme is a leapfrog)."""
    solver = CrashSolver(BAR, material=ELASTIC, end_time=2e-4, frames=41)
    solver.u = 1e-7 * np.random.default_rng(0).normal(size=solver.u.shape)
    res = solver.run()
    total = res.energy_balance()
    assert abs(total[-1] / total[1] - 1.0) < 0.01


def test_free_flight_velocity_is_exactly_constant():
    solver = CrashSolver(BAR, material=ELASTIC, initial_velocity=(20.0, 0.0, 0.0), end_time=1e-4, frames=5)
    res = solver.run()
    assert np.abs(res.velocity[-1] - res.velocity[0]).max() < 1e-8
    assert np.abs(res.displacement[-1]).max() == pytest.approx(20.0 * res.times[-1], rel=1e-6)


def test_contact_starts_when_the_gap_closes():
    """A gap of 1 mm at 30 m/s is reached at 33.3 us; the penalty contact must fire at that time, not earlier."""
    gap, speed = 1e-3, 30.0
    mesh = box_mesh(0.10, 0.04, 0.04, 10, 4, 4)
    solver = CrashSolver(mesh, material=ELASTIC, contact=RigidWall(x0=0.100 + gap), initial_velocity=(speed, 0, 0),
                         end_time=200e-6, frames=3)
    solver.run()
    f = np.asarray(solver._force_hist)
    hit = np.nonzero(np.abs(f[:, 0]) > 0)[0]
    assert hit.size > 0
    t_hit = solver._time_hist[hit[0]]
    assert t_hit == pytest.approx(gap / speed, abs=2 * solver.dt)


def test_stable_step_is_below_the_exact_critical_step():
    solver = CrashSolver(BAR, material=STEEL, cfl=0.9, end_time=1e-6, frames=2)
    omega = solver._max_eigenfrequency()
    assert omega > 0
    assert solver.dt <= 2.0 / omega
    assert solver.dt_estimate > solver.dt                    # the h/c estimate is not conservative here


def test_erosion_removes_the_elements_that_reach_their_strain():
    soft = Material(rho=7.8e3, E=2.1e11, nu=0.3, yield_stress=2e8, hardening=1e8, erosion_strain=0.05)
    solver = CrashSolver(BAR, material=soft, end_time=1e-6, frames=2)
    solver.u = np.c_[0.2 * BAR.nodes[:, 0], np.zeros(len(BAR.nodes)), np.zeros(len(BAR.nodes))]
    solver.step()
    assert solver.eroded.all()
    assert solver.sig[0].max() == 0.0


def test_pole_and_wall_push_the_body_back():
    """The contact normal points away from the obstacle, so the reaction decelerates the body."""
    for obstacle in (RigidWall(x0=0.1005), RigidPole(radius=0.05, x0=0.15)):
        solver = CrashSolver(box_mesh(0.10, 0.04, 0.04, 10, 4, 4), material=ELASTIC, contact=obstacle,
                             initial_velocity=(30.0, 0.0, 0.0), end_time=300e-6, frames=3)
        res = solver.run()
        assert res.force_history.min() < 0.0                 # the obstacle pushes in -x
        assert res.velocity[-1, :, 0].mean() < 30.0


def test_qoi_from_history_reads_a_synthetic_pulse():
    t = np.linspace(0, 2e-3, 2001)
    pulse = np.where((t > 5e-4) & (t < 1.5e-3), 1e6 * np.sin(np.pi * (t - 5e-4) / 1e-3), 0.0)
    energies = {"kinetic": np.interp(t, [0, 2e-3], [1000.0, 100.0]),
                "internal": np.interp(t, [0, 2e-3], [0.0, 900.0]),
                "plastic": np.interp(t, [0, 2e-3], [0.0, 900.0]), "contact": np.zeros_like(t)}
    q = qoi_from_history(t, pulse, energies)
    assert q["peak_wall_force"] == pytest.approx(1e6, rel=1e-3)
    assert q["ke_absorption"] == pytest.approx(0.9, rel=1e-3)
    # the 3 % threshold trims the sine at both ends: 1 - 2 asin(0.03) / pi of its half-period
    expected = 1e-3 * (1 - 2 * np.arcsin(0.03) / np.pi)
    assert q["impact_duration"] == pytest.approx(expected, rel=1e-3)


def test_coupon_assembly_has_a_fixed_mesh_and_a_part_hierarchy():
    first = bumper_beam_assembly(n_parts=3)
    second = bumper_beam_assembly(pole_radius=0.085, pole_offset=0.02)
    assert first.mesh.nodes.shape == second.mesh.nodes.shape
    assert np.allclose(first.mesh.nodes, second.mesh.nodes)           # the mesh does not move with the design
    assert np.allclose(first.mesh.elements, second.mesh.elements)
    assert len(np.unique(first.parts)) == 3
    assert len(np.unique(bumper_beam_assembly(n_parts=6).parts)) >= 6
    assert second.pole_radius == 0.085 and second.pole_offset == 0.02


def test_design_outside_the_box_is_refused():
    with pytest.raises(ValueError):
        pole_impact({"velocity": 25.0}, end_time=1e-4)


@pytest.mark.parametrize("key", list(DESIGN_BOUNDS))
def test_design_bounds_are_ordered(key):
    lo, hi = DESIGN_BOUNDS[key]
    assert lo < hi


# --------------------------------------------------------------------------------------------- frames and the gate
def test_the_run_emits_exactly_the_frames_that_were_asked_for():
    """The frame count is a property of the dataset, not of the run: every design of a campaign has its own ``dt``,
    so a count derived from ``n_steps`` gives each geometry a different number of frames and no batch can be formed
    (the campaign that found this lost the frame axis and read three components as three frames)."""
    for frames in (2, 5, 11):
        solver = CrashSolver(BAR, material=ELASTIC, end_time=4e-5, frames=frames)
        res = solver.run()
        assert res.n_frames == frames
        assert res.displacement.shape == (frames, len(BAR.nodes), 3)
        assert (np.diff(res.times) > 0).all()
        assert abs(res.times[-1] - 4e-5) <= res.dt            # the last frame is the last step, inside one dt


def test_an_end_time_that_cannot_hold_the_frames_is_refused():
    with pytest.raises(ValueError, match="frames"):
        CrashSolver(BAR, material=ELASTIC, end_time=1e-8, frames=50).run()


def test_the_energy_gate_keeps_a_conserving_run_and_flags_an_imbalanced_one():
    """The scheme conserves kinetic + internal + contact against the external work (0.8-1.6 % over the 200-design
    campaign), so an imbalance beyond the tolerance is what a run that left the verified range looks like — the
    element stretches alone do not catch it, because erosion removes exactly the elements that would trip them."""
    solver = CrashSolver(BAR, material=ELASTIC, end_time=4e-5, frames=2)
    solver._check_energy_balance({"kinetic": 10.0, "internal": 90.0, "contact": 0.5, "external": 100.0})
    assert solver.out_of_envelope is False and solver.envelope_reason is None
    solver._check_energy_balance({"kinetic": 10.0, "internal": 140.0, "contact": 0.5, "external": 100.0})
    assert solver.out_of_envelope is True and solver.envelope_reason == "energy_balance"


def test_the_energy_gate_ignores_the_frames_before_the_obstacle_has_done_its_work():
    """Before 5 % of the run's work is in, both sides of the balance are near zero and their ratio is noise."""
    solver = CrashSolver(BAR, material=ELASTIC, end_time=4e-5, frames=2)
    solver._check_energy_balance({"kinetic": 100.0, "internal": 900.0, "contact": 0.0, "external": 1000.0})
    assert solver._ext_max == 1000.0 and solver.out_of_envelope is False
    # 1 J of work against a 1000 J scale is under the 5 % gate: the ratio of two near-zero numbers is not checked
    solver._check_energy_balance({"kinetic": 0.0, "internal": 5.0, "contact": 0.0, "external": 1.0})
    assert solver.out_of_envelope is False


def test_a_non_finite_state_trips_the_gate():
    solver = CrashSolver(BAR, material=ELASTIC, end_time=4e-5, frames=2)
    solver._check_energy_balance({"kinetic": np.nan, "internal": 0.0, "contact": 0.0, "external": 1.0})
    assert solver.out_of_envelope is True and solver.envelope_reason == "energy_balance"


def test_the_pole_impact_coupon_reports_no_imbalance_inside_its_verified_window():
    """The reference design, stopped before erosion starts, conserves energy — the run the campaign is run at."""
    res = pole_impact(end_time=8e-4, frames=6)
    assert res.out_of_envelope is False, res.envelope_reason
    e = {k: float(v[-1]) for k, v in res.energies.items()}
    assert e["external"] > 0
    assert abs(e["kinetic"] + e["internal"] + e["contact"] - e["external"]) < 0.05 * e["external"]


def test_the_coupon_default_is_the_verified_window():
    """The default used to be 1,5 ms, past the window: the default call returned QoI from a blown-up run.

    Measured with the reference design (2026-12-01): 0,6 ms gives 7,87e5 N of peak force and 99 % of the kinetic
    energy absorbed; 1,0 ms gives 1,05e6 N; 1,5 ms gives 1,64e7 N, 1e19 m/s² and 1e35 J, with the solver flagging
    ``out_of_envelope``. A default that lands there hands a designer numbers that look like crashworthiness.
    """
    import inspect

    from pinneapple_simulation.numerical_solvers import crash_cases as cc

    assert inspect.signature(cc.pole_impact).parameters["end_time"].default == END_TIME_VERIFIED
    assert END_TIME_VERIFIED <= END_TIME_MAX


def test_an_end_time_past_the_verified_window_is_refused():
    """Out there the penalty contact feeds energy in: the case refuses instead of reporting the spring's artefacts."""
    with pytest.raises(ValueError, match="verified window"):
        pole_impact({}, end_time=1.5e-3)
    # e o pedido explícito continua possível para quem está justamente medindo o limite
    assert "allow_outside_window" in pole_impact.__code__.co_varnames


def test_the_default_run_gives_crashworthiness_numbers_and_not_the_spring():
    """The gate flags the blow-up, but only a physical band catches it on the way out: those three checks."""
    res = pole_impact({}, frames=6)
    q = res.qoi()
    assert res.out_of_envelope is False, res.envelope_reason
    assert 0.0 < q["peak_wall_force"] < 5e6, q
    assert 0.0 < q["peak_deceleration"] < 5e5, q
    assert 0.0 <= q["ke_absorption"] <= 1.0, q


def test_the_energy_gate_wants_two_frames_before_it_accuses_a_run():
    """Where the pulse begins, one frame can lag by a step's work: 11 % of the run's work in a single frame is the
    onset, not a divergence (the 8e-4 s campaign window drifts 0.02 % -> 1.0 %, and the eroding design jumps to 25 %
    and then 367 %). The tolerance has to hold twice in a row; a gross imbalance still trips on the first frame."""
    solver = CrashSolver(BAR, material=ELASTIC, end_time=4e-5, frames=2)
    solver._check_energy_balance({"kinetic": 100.0, "internal": 900.0, "contact": 0.0, "external": 1000.0})
    onset = {"kinetic": 100.0, "internal": 1010.0, "contact": 0.0, "external": 1000.0}      # 11 % of the work
    solver._check_energy_balance(dict(onset))
    assert solver.out_of_envelope is False
    solver._check_energy_balance(dict(onset))
    assert solver.out_of_envelope is True and solver.envelope_reason == "energy_balance"


def test_a_conserving_frame_clears_the_count():
    solver = CrashSolver(BAR, material=ELASTIC, end_time=4e-5, frames=2)
    onset = {"kinetic": 100.0, "internal": 1010.0, "contact": 0.0, "external": 1000.0}
    solver._check_energy_balance(dict(onset))
    solver._check_energy_balance({"kinetic": 100.0, "internal": 900.0, "contact": 0.0, "external": 1000.0})
    solver._check_energy_balance(dict(onset))
    assert solver.out_of_envelope is False


def test_an_eroded_element_builds_no_stress_strain_or_work_again():
    """Its nodes keep moving and crush it further; it must stay gone in the energies and the stored fields too."""
    soft = Material(rho=7.8e3, E=2.1e11, nu=0.3, yield_stress=2e8, hardening=1e8, erosion_strain=0.05)
    solver = CrashSolver(BAR, material=soft, end_time=1e-6, frames=2)
    solver.u = np.c_[0.2 * BAR.nodes[:, 0], np.zeros(len(BAR.nodes)), np.zeros(len(BAR.nodes))]
    solver.step()
    assert solver.eroded.all()
    eps_p, work = solver.eps_p.copy(), solver._plastic_work
    solver.u = np.c_[-0.3 * BAR.nodes[:, 0], 0.1 * BAR.nodes[:, 1], np.zeros(len(BAR.nodes))]   # crush it hard
    solver.step()
    assert np.abs(solver.sig).max() == 0.0
    assert np.array_equal(solver.eps_p, eps_p)
    assert solver._plastic_work == work
    assert solver.energies()["elastic"] == 0.0


def test_a_still_obstacle_does_no_work_and_a_moving_body_keeps_its_energy_budget():
    """An elastic bar bouncing off a still wall: the wall's work is zero and K + I + C stays at the initial kinetic
    energy, so the energy gate must not flag it (it compared against the work alone and flagged every such run)."""
    bar = box_mesh(0.20, 0.02, 0.02, 20, 2, 2)
    mat = Material(rho=7.8e3, E=2.1e11, nu=0.0, yield_stress=1e12)
    res = CrashSolver(bar, material=mat, contact=RigidWall(x0=0.20), initial_velocity=(5.0, 0, 0),
                      end_time=1.2e-4, frames=7).run()
    e = res.energies
    assert np.all(e["external"] == 0.0)
    e0 = e["kinetic"][0]
    assert np.abs(res.energy_balance() / e0 - 1).max() < 0.05      # 2.8 % mid-contact: half-step staggering
    assert res.out_of_envelope is False, res.envelope_reason


def test_a_moving_pole_and_a_moving_body_are_the_same_impact():
    """Galilean invariance with the pole off the centre line, where the lateral contact normal matters: the normal
    has to come from the pole's current centre, not its initial one."""
    mesh = box_mesh(0.05, 0.03, 0.006, 10, 6, 1)
    mat = Material(rho=7.8e3, E=2.1e11, nu=0.3, yield_stress=3.9e8, hardening=4.0e8)
    kw = dict(radius=0.0125, x0=0.0505 + 0.0125, y0=0.006)
    a = CrashSolver(mesh, material=mat, contact=RigidPole(**kw), initial_velocity=(12.0, 0, 0),
                    end_time=3e-4, frames=4).run()
    b = CrashSolver(mesh, material=mat, contact=RigidPole(**kw, vx=-12.0), end_time=3e-4, frames=4).run()
    assert np.abs(a.contact_force[:, 1]).max() > 0                    # the offset pole does push sideways
    np.testing.assert_allclose(b.contact_force, a.contact_force, rtol=1e-8, atol=1e-6)
    ua = a.displacement[-1] - np.array([12.0 * a.times[-1], 0, 0])
    np.testing.assert_allclose(b.displacement[-1], ua, atol=1e-10)


def test_the_design_sample_is_a_latin_hypercube_not_a_diagonal():
    """Every variable fills each of its n strata once, and the variables are not tied to one another (the sampler
    used stratum s for every variable of design s: a pairwise correlation of exactly 1 across all seven)."""
    from pinneapple_simulation.numerical_solvers.crash_cases import sample_design
    n = 60
    X = np.array([[d[k] for k in DESIGN_BOUNDS] for d in sample_design(np.random.default_rng(0), n)])
    for j, (lo, hi) in enumerate(DESIGN_BOUNDS.values()):
        strata = np.floor((X[:, j] - lo) / (hi - lo) * n).astype(int)
        assert sorted(strata.tolist()) == list(range(n))
    corr = np.corrcoef(X.T)[~np.eye(len(DESIGN_BOUNDS), dtype=bool)]
    assert np.abs(corr).max() < 0.5


def test_erosion_resizes_the_contact_penalty_to_the_mass_left():
    soft = Material(rho=7.8e3, E=2.1e11, nu=0.3, yield_stress=2e8, hardening=1e8, erosion_strain=0.05)
    solver = CrashSolver(BAR, material=soft, contact=RigidWall(x0=1.0), end_time=1e-6, frames=2)
    solver.u = np.c_[0.2 * BAR.nodes[:, 0], np.zeros(len(BAR.nodes)), np.zeros(len(BAR.nodes))]
    solver.step()
    np.testing.assert_allclose(solver.penalty_k, solver.penalty_scale * solver.node_mass / solver.dt ** 2)
