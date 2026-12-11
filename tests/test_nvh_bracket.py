"""The bracket family of #1504: the conforming ribbed mesh, the three FRF numbers, and the sweep behind the surrogate.

Every number here is held to an independent one: the analytic single-degree-of-freedom peak of the metric, the
Euler-Bernoulli cantilever of Blevins for the plain-plate member of the family, the rigid-body energy that a correct
stiffness must not carry, the mass of the plate plus the rib, and the direct complex solve that never forms the modes.
"""
import numpy as np
import pytest

from pinneapple_simulation.numerical_solvers.modal_fem import (
    cantilever_frequencies,
    direct_harmonic,
    harmonic_response,
    rigid_body_residual,
    total_mass,
)
from pinneapple_simulation.numerical_solvers.nvh_bracket import (
    BAND_HZ,
    DAMPING_ZETA,
    FIELD,
    N_FREQUENCY,
    OUTPUTS,
    VARIABLES,
    BracketDesign,
    bracket_case,
    frequency_points,
    frf_metrics,
    physics_checks,
    plate_with_rib_mesh,
    simulator,
    space,
)

STEEL = dict(E=210e9, nu=0.3, rho=7850.0)


def _grid(n=N_FREQUENCY):
    return np.linspace(*BAND_HZ, int(n))


# ------------------------------------------------------------------ the three numbers, against a single degree of freedom
def test_the_metrics_recover_the_peak_of_a_single_degree_of_freedom_curve():
    """``|H| = 1 / ((wn^2 - w^2) + 2 i zeta wn w)`` peaks at ``wn sqrt(1 - 2 zeta^2)`` with ``1 / (2 zeta wn^2 sqrt(1 -
    zeta^2))``; the metric must find that, not the nearest sample."""
    zeta, f_n = 0.02, 250.0
    wn = 2.0 * np.pi * f_n
    f = _grid()
    w = 2.0 * np.pi * f
    m = frf_metrics(f, np.abs(1.0 / ((wn ** 2 - w ** 2) + 2j * zeta * wn * w)))
    exact_f = f_n * np.sqrt(1.0 - 2.0 * zeta ** 2)
    exact_a = 1.0 / (2.0 * zeta * wn ** 2 * np.sqrt(1.0 - zeta ** 2))
    assert m["peak_freq_hz"] == pytest.approx(exact_f, rel=1e-3)
    assert m["peak_amp_m_per_N"] == pytest.approx(exact_a, rel=1e-3)
    # the refinement is what buys that: the largest sample alone is 0.5 % and 0.4 % off, on a 1.8 Hz grid against a
    # 10 Hz half-power bandwidth
    assert abs(m["peak_sample_hz"] - exact_f) / exact_f > 1e-3
    assert abs(m["peak_sample_m_per_N"] - exact_a) / exact_a > 1e-3
    assert not m["peak_at_edge"]


def test_the_band_integral_is_the_area_under_the_curve():
    f = np.linspace(*BAND_HZ, 101)
    flat = frf_metrics(f, np.full_like(f, 2.5))
    assert flat["band_integral_m_per_N_hz"] == pytest.approx(2.5 * (BAND_HZ[1] - BAND_HZ[0]), rel=1e-12)
    ramp = frf_metrics(f, f - BAND_HZ[0])                       # a straight line from 0 at the low edge
    width = BAND_HZ[1] - BAND_HZ[0]
    assert ramp["band_integral_m_per_N_hz"] == pytest.approx(width ** 2 / 2.0, rel=1e-12)


def test_a_peak_on_the_edge_of_the_band_is_reported_as_such():
    f = _grid(51)
    m = frf_metrics(f, np.exp(-((f - BAND_HZ[1]) ** 2)))
    assert m["peak_at_edge"] and m["peak_freq_hz"] == pytest.approx(BAND_HZ[1])
    assert frf_metrics(f, np.ones_like(f), band=(f[0], f[10]))["peak_at_edge"]


# ------------------------------------------------------------------ the mesh
@pytest.mark.parametrize("thickness,width,rib", [(0.002, 0.020, 0.0005), (0.003, 0.030, 0.003),
                                                 (0.005, 0.040, 0.006)])
def test_the_mesh_has_the_mass_of_the_plate_plus_the_rib(thickness, width, rib):
    d = BracketDesign(thickness, width, rib)
    mesh = d.mesh()
    assert total_mass(mesh, STEEL["rho"]) == pytest.approx(STEEL["rho"] * d.volume, rel=1e-12)
    assert d.volume == pytest.approx(d.length * d.width * thickness + d.rib_length * d.rib_width * rib, rel=1e-15)


def test_the_plain_plate_member_is_the_plate_alone():
    from pinneapple_simulation.numerical_solvers.modal_fem import box_mesh

    d = BracketDesign(0.003, 0.030, 0.0)
    mesh = d.mesh()
    assert len(mesh.elements) == 16 * 4 * 2                     # the plate block only, no rib
    assert d.volume == pytest.approx(d.length * d.width * d.thickness, rel=1e-15)
    assert total_mass(mesh, STEEL["rho"]) == pytest.approx(STEEL["rho"] * d.volume, rel=1e-12)
    # the same geometry as the library's own box: nodes identical, in whatever order each builder numbers them
    plate = plate_with_rib_mesh(0.10, 0.030, 0.003, 0.0, 16, 4, 2, 2)
    box = box_mesh(0.10, 0.030, 0.003, 16, 4, 2, origin=(0.0, 0.0, 0.0015))
    assert np.allclose(np.unique(plate.nodes.round(12), axis=0), np.unique(box.nodes.round(12), axis=0))


def test_no_element_of_the_ribbed_mesh_is_inverted():
    """Positive Jacobian at every Gauss point: the two blocks meet on shared nodes, so this is what catches a rib
    block numbered the other way round."""
    from pinneapple_simulation.numerical_solvers.modal_fem import _GPS
    from pinneapple_simulation.numerical_solvers.solid_fem import _dN

    mesh = BracketDesign(0.002, 0.040, 0.006).mesh()             # the tallest rib on the thinnest, widest plate
    X = mesh.nodes[mesh.elements]
    det = np.array([[float(np.linalg.det(np.einsum("ak,mai->mki", _dN(xi), X[e][None])[0])) for xi in _GPS]
                    for e in range(len(X))])
    assert det.min() > 0.0
    # the Jacobian the mass matrix integrates is the volume, which is the plate plus the rib
    assert det.sum() == pytest.approx(total_mass(mesh, 1.0), rel=1e-12)


def test_a_rigid_field_costs_no_elastic_energy_on_the_ribbed_mesh():
    mesh = BracketDesign(0.003, 0.030, 0.003).mesh()
    residual = rigid_body_residual(mesh, STEEL["E"], STEEL["nu"])
    assert max(residual.values()) < 1e-12


# ------------------------------------------------------------------ the family, against the closed forms
def test_the_plain_plate_member_reproduces_the_cantilever_closed_form():
    """Blevins table 8-1 on the member with no rib. A narrow section is a beam and lands on the closed form; the wide
    strips of the family sit above it, because a 30 mm wide, 3 mm thick strip is a plate and not a beam."""
    narrow = bracket_case({}, design=BracketDesign(0.003, 0.003, 0.0, nx=20, ny=4, nz=2))
    beam = cantilever_frequencies(STEEL["E"], STEEL["rho"], 0.10, 0.003, 0.003, 1)[0]
    assert narrow.first_mode_hz == pytest.approx(beam, rel=0.01)
    wide = bracket_case({}, design=BracketDesign(0.003, 0.030, 0.0, nx=20, ny=4, nz=2))
    assert wide.first_mode_hz / beam == pytest.approx(1.023, abs=0.01)


def test_the_rib_raises_the_first_mode_of_the_bracket():
    low = bracket_case({}, design=BracketDesign(0.002, 0.020, 0.0005, nx=12))
    high = bracket_case({}, design=BracketDesign(0.002, 0.020, 0.006, nx=12))
    assert high.first_mode_hz > 1.5 * low.first_mode_hz
    assert high.outputs["peak_amp_m_per_N"] < low.outputs["peak_amp_m_per_N"]


@pytest.mark.parametrize("thickness,width,rib", [(0.002, 0.020, 0.0005), (0.003, 0.030, 0.003),
                                                 (0.005, 0.040, 0.006)])
def test_the_response_peaks_at_the_first_mode_and_inside_the_band(thickness, width, rib):
    case = bracket_case({}, design=BracketDesign(thickness, width, rib, nx=12))
    o = case.outputs
    assert BAND_HZ[0] < o["peak_freq_hz"] < BAND_HZ[1]
    assert not case.metrics["peak_at_edge"]
    # the largest amplification on the band is the first bending mode, within the frequency resolution of the peak
    assert o["peak_freq_hz"] == pytest.approx(case.first_mode_hz, rel=0.02)
    assert all(np.isfinite(v) and v > 0 for v in o.values())


def test_the_modal_sum_agrees_with_the_direct_complex_solve():
    """``harmonic_response`` truncates to eight modes; ``direct_harmonic`` solves the full system at every frequency.
    Agreement over the band is the check on the truncation, not on the eigenproblem. It is worst where the response is
    smallest -- 2.1 % at 1150 Hz, 145 times below the peak -- and 3e-6 at the peak itself."""
    d = BracketDesign(0.003, 0.030, 0.003, nx=12)
    mesh = d.mesh()
    case = bracket_case({}, design=d)
    freqs = np.array([120.0, 300.0, 500.0, case.first_mode_hz, 700.0, 900.0, 1150.0])
    direct = direct_harmonic(mesh, E=STEEL["E"], nu=STEEL["nu"], rho=STEEL["rho"], fixed=mesh.face_nodes("x-"),
                             driven=[(case.driven[0], 2, 1.0)], freqs_hz=freqs,
                             damping=(DAMPING_ZETA, 650.0, DAMPING_ZETA, 650.0))
    modal = harmonic_response(case.modes, [(case.driven[0], 2, 1.0)], freqs,
                              damping=(DAMPING_ZETA, 650.0, DAMPING_ZETA, 650.0))
    a, b = np.abs(modal["displacement"][:, 0]), np.abs(direct["displacement"][:, 0])
    rel = np.abs(a - b) / b
    assert np.max(rel) < 3e-2
    assert rel[3] < 1e-4                                        # at the first mode
    assert np.all(rel[:3] < 5e-3)                               # below it


# ------------------------------------------------------------------ the sweep, the dataset and the surrogates
def test_a_design_outside_the_bounds_is_refused_by_the_simulator():
    sim = simulator(nx=8)
    assert sim.check({"thickness": 0.003, "width": 0.030, "rib_height": 0.003}) == []
    issues = sim.check({"thickness": 0.010, "width": 0.030, "rib_height": 0.003})
    assert issues and "thickness" in issues[0]
    assert space().names == list(VARIABLES)
    assert frequency_points(_grid(11)).shape == (11, 3)


def test_the_simulator_returns_the_three_outputs_and_the_curve():
    sim = simulator(nx=8, n_frequency=51)
    outcome = sim.run({"thickness": 0.003, "width": 0.030, "rib_height": 0.003}, "")
    assert outcome.ok and set(outcome.outputs) == set(OUTPUTS)
    curve = outcome.fields[FIELD]
    assert curve.shape == (51,)
    assert np.all(curve < 0.0)                                  # |H| < 1 m/N everywhere: 20 log10 of a small number
    assert sim.field_points({}).shape == (51, 3)


def test_the_sweep_becomes_a_dataset_the_surrogates_are_scored_on(tmp_path):
    """Sixteen designs on a coarse mesh end to end, with the held-out error of the curve surrogate measured rather
    than asserted. The threshold is the value this repository measures, not a target."""
    from pinneapple_autolab.study import benchmark as B
    from pinneapple_autolab.study import dataset as D
    from pinneapple_autolab.study.campaign import plan_doe, run_campaign

    n, n_frequency = 16, 41
    plan = plan_doe(space(), n, "maximin", seed=0)
    recs = run_campaign(simulator(nx=8, n_frequency=n_frequency), plan["cases"], str(tmp_path), purpose="nvh",
                        log=lambda s: None)
    assert sum(r.ok for r in recs) == n
    ok = [r for r in recs if r.ok]
    freqs = np.linspace(*BAND_HZ, n_frequency)
    peak = np.array([r.outputs["peak_freq_hz"] for r in ok])
    regions = {"resonance": np.abs(freqs - np.median(peak)) <= 0.15 * np.median(peak)}
    regions["off_peak"] = ~regions["resonance"]
    ds = D.build_dataset(ok, list(VARIABLES), list(OUTPUTS), field_names=(FIELD,),
                         points=frequency_points(freqs), regions=regions,
                         bounds={k: (lo, hi) for k, (lo, hi, *_) in VARIABLES.items()})
    j = list(VARIABLES).index("thickness")
    ds = ds.with_split(D.region_split(ds, holdout=lambda X: X[:, j] > 0.0042, val=0.15, test=0.15, seed=0))
    assert len(ds) == n and len(ds.idx("extrapolation")) >= 3 and len(ds.idx("test")) >= 2
    assert ds.fields[FIELD].shape == (n, n_frequency)
    # every design of the family puts its peak inside the band -- the reason the band is what it is
    assert np.all((peak > BAND_HZ[0]) & (peak < BAND_HZ[1]))

    measured = {t: (float(ds.y(t).min()), float(ds.y(t).max())) for t in OUTPUTS}
    measured[FIELD] = (float(ds.fields[FIELD].min()), float(ds.fields[FIELD].max()))
    board = B.benchmark(ds, ("peak_freq_hz",), FIELD, scalar_families=("quadratic",), field_families=("pod_gp",),
                        physics=physics_checks(measured, n=32), k=3, seed=0, log=lambda s: None)
    row = board.rows[f"{FIELD}/pod_gp"]
    assert row["cv_rel_l2"] < 0.25                               # the value this repository measures is 0.03-0.10
    mu, hw = board.predictor(FIELD)(ds.unit_x()[ds.idx("test")])
    assert mu.shape == (len(ds.idx("test")), n_frequency) and np.all(hw >= 0)
    assert set(row["test"]["regions"]) == {"resonance", "off_peak"}
    chosen = board.select()["choice"]
    assert chosen["peak_freq_hz"] is not None                 # the band and monotonicity checks are satisfiable


def test_the_physics_checks_contradict_a_surrogate_that_leaves_the_band():
    """A predictor whose peak frequency is outside the excitation band, or which falls as the plate thickens, is not
    eligible -- the two checks that catch the two ways of being wrong."""
    checks = physics_checks(n=32)

    def predicts(value):
        def f(U):
            return np.full(len(U), float(value)), np.ones(len(U))
        return f

    def falling(U):
        return 900.0 - 400.0 * U[:, 0], np.ones(len(U))       # peak frequency falls as the plate thickens

    band_check = next(c for c in checks["peak_freq_hz"] if c.name.endswith("inside_band"))
    thick_check = next(c for c in checks["peak_freq_hz"] if "rises_with_thickness" in c.name)
    assert band_check(predicts(400.0)).status == "supports"
    assert band_check(predicts(5000.0)).status == "contradicts"
    assert thick_check(predicts(400.0)).status == "contradicts"    # ignores the thickness, so it cannot rise
    assert thick_check(falling).status == "contradicts"
