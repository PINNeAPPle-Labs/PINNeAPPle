"""NVH on the library's own meshes: mass, modes and the frequency response, each against its closed form (#1504).

Every number below is compared with an independent value: the analytic cantilever (Blevins), the simply supported
plate (Leissa), the six rigid modes of a free-free body, the single-DOF amplification ``1/(2 zeta)``, and the direct
complex solve that never forms the modes. A tolerance is stated next to the number it holds.
"""
import numpy as np
import pytest

from pinneapple_simulation.numerical_solvers.modal_fem import (
    ModalResult,
    assemble_mass,
    assemble_mass_plane,
    box_mesh,
    box_tri_mesh,
    cantilever_frequencies,
    direct_harmonic,
    harmonic_response,
    plane_stress_rigid_body_residual,
    plate_frequencies,
    rayleigh_coefficients,
    rigid_body_residual,
    solve_modes,
    solve_modes_plane,
    total_mass,
    tri_mass,
)

STEEL = dict(E=210e9, nu=0.3, rho=7850.0)


def _tip(mesh):
    return int(np.argmax(mesh.nodes[:, 0]))


def _bending_family(modes, direction=1, n=3):
    """The frequencies of the ``n`` modes whose tip displacement is mostly along ``direction``.

    A strip bends in two families (across its thickness and across its width) that interleave in the spectrum; the
    closed form describes the one across the thickness.
    """
    tip = _tip(modes.mesh)
    order = [i for i in range(modes.n_modes)
             if np.argmax(np.abs(modes.mode_at(tip)[i])) == direction]
    return modes.frequencies_hz[order[:n]]


# ------------------------------------------------------------------ mass
def test_the_lumped_mass_adds_up_to_the_mass_of_the_mesh():
    mesh = box_mesh(1.0, 0.05, 0.01, 12, 2, 4)
    m = total_mass(mesh, 7850.0)
    lumped = assemble_mass(mesh, 7850.0, lumped=True)
    # three translational DOFs per node: the diagonal of one direction is the mass
    assert lumped.diagonal().sum() / 3.0 == pytest.approx(m, rel=1e-12)
    assert m == pytest.approx(7850.0 * 1.0 * 0.05 * 0.01, rel=1e-12)
    # the consistent matrix conserves the same total mass (its row sums are the lumped masses)
    consistent = assemble_mass(mesh, 7850.0)
    assert consistent.sum() / 3.0 == pytest.approx(m, rel=1e-12)


def test_a_rigid_field_costs_no_elastic_energy():
    """Translation and rotation of the whole body: |K r| / |K| / |r| has to vanish to machine precision."""
    mesh = box_mesh(0.4, 0.03, 0.01, 8, 2, 2)
    res = rigid_body_residual(mesh, **{k: STEEL[k] for k in ("E", "nu")})
    assert res["translation_x"] < 1e-12
    assert res["rotation_z"] < 1e-12


def test_a_free_free_body_has_exactly_six_rigid_modes():
    """The test that catches a wrong mass matrix: six zeros, then the first elastic mode far above them.

    "Zero" is measured against the first elastic mode (a rigid mode is a numerical zero, so it is stated relative to
    the spectrum: below 1e-3 of the first elastic frequency), and the smallest eigenvalue is checked against the
    largest one for the same reason.
    """
    mesh = box_mesh(1.0, 0.01, 0.05, 16, 2, 1)
    modes = solve_modes(mesh, **STEEL, n_modes=8)
    first_elastic = modes.frequencies_hz[6]
    assert first_elastic > 10.0                              # tens of Hz for this strip
    assert np.all(modes.frequencies_hz[:6] < 1e-3 * first_elastic)
    assert modes.info["lambda_min"] > -1e-6 * (modes.omega[6] ** 2)   # numerically zero, not a negative root
    # a translation carries the whole mass: the participation of the six rigid modes is 1 in every direction
    for d in "xyz":
        assert modes.participation[d][5] == pytest.approx(1.0, abs=1e-9)


# ------------------------------------------------------------------ modes against closed forms
def test_cantilever_bending_frequencies_match_blevins():
    mesh = box_mesh(1.0, 0.010, 0.050, 40, 2, 4)              # L=1 m, thickness 10 mm, width 50 mm
    modes = solve_modes(mesh, **STEEL, fixed=mesh.face_nodes("x-"), n_modes=6)
    analytic = cantilever_frequencies(210e9, 7850.0, 1.0, 0.050, 0.010, 3)
    got = _bending_family(modes, direction=1)
    assert len(got) == 3
    # a 40-element C3D8I strip is within 1 % of Euler-Bernoulli on the first three modes
    assert np.all(np.abs(got - analytic) / analytic < 0.01), (got, analytic)


def test_the_cantilever_converges_under_mesh_refinement():
    """The error of the first frequency has to fall as the mesh is refined, not wander: 1.2 % -> 0.5 % here."""
    analytic = cantilever_frequencies(210e9, 7850.0, 1.0, 0.050, 0.010, 1)[0]
    err = []
    for nx in (10, 20, 40):
        mesh = box_mesh(1.0, 0.010, 0.050, nx, 2, 4)
        modes = solve_modes(mesh, **STEEL, fixed=mesh.face_nodes("x-"), n_modes=2, checks=False)
        err.append(abs(_bending_family(modes, direction=1, n=1)[0] - analytic) / analytic)
    assert err[0] > err[1] > err[2]
    assert err[2] < 0.01


def test_a_simply_supported_plate_matches_leissa():
    """Only w is held on the four edges, so the in-plane rigid modes stay free and come out at zero first."""
    a = b = 1.0
    h = 0.01
    mesh = box_mesh(a, b, h, 20, 20, 2)
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    edge = np.isclose(x, 0) | np.isclose(x, a) | np.isclose(y, -b / 2) | np.isclose(y, b / 2)
    w = 3 * np.nonzero(edge)[0] + 2
    modes = solve_modes(mesh, **STEEL, fixed_dofs=w, n_modes=6, dense_max=40000, checks=False)
    f11 = plate_frequencies(210e9, 0.3, 7850.0, a, b, h, modes=((1, 1),))[0][1]
    elastic = modes.frequencies_hz[modes.frequencies_hz > 1.0]
    assert elastic[0] == pytest.approx(f11, rel=0.01)


# ------------------------------------------------------------------ harmonic response
def test_the_modes_are_normalised_by_mass():
    mesh = box_mesh(0.5, 0.01, 0.05, 12, 2, 3)
    modes = solve_modes(mesh, **STEEL, fixed=mesh.face_nodes("x-"), n_modes=4, checks=False)
    M = assemble_mass(mesh, 7850.0)
    gram = modes.modes.T @ (M @ modes.modes)
    assert np.allclose(gram, np.eye(modes.n_modes), atol=1e-10)


def test_modal_superposition_agrees_with_the_direct_complex_solve():
    """The two paths share no code after the matrices: agreement is evidence for both."""
    mesh = box_mesh(0.5, 0.01, 0.05, 20, 2, 3)
    fixed = mesh.face_nodes("x-")
    modes = solve_modes(mesh, **STEEL, fixed=fixed, n_modes=10, checks=False)
    f1 = modes.frequencies_hz[0]
    driven = [(_tip(mesh), 1, 1.0)]
    freqs = np.linspace(0.2 * f1, 2.5 * f1, 25)
    damping = (0.02, f1, 0.02, 5 * f1)
    modal = harmonic_response(modes, driven, freqs, damping=damping)
    direct = direct_harmonic(mesh, **STEEL, fixed=fixed, driven=driven, freqs_hz=freqs, damping=damping)
    scale = direct["magnitude"].max()
    assert np.abs(modal["magnitude"] - direct["magnitude"]).max() / scale < 1e-3
    # the phase agrees too, where the response is not negligible
    big = direct["magnitude"][:, 0] > 0.01 * scale
    assert np.abs(np.angle(modal["displacement"][big, 0]) - np.angle(direct["displacement"][big, 0])).max() < 1e-2


def test_a_single_mode_amplifies_by_half_over_zeta():
    """The one-DOF limit: the peak of the FRF over its static value is exactly ``1 / (2 zeta)``."""
    mesh = box_mesh(0.5, 0.01, 0.05, 20, 2, 3)
    modes = solve_modes(mesh, **STEEL, fixed=mesh.face_nodes("x-"), n_modes=1, checks=False)
    one = ModalResult(mesh, modes.frequencies_hz, modes.modes, modes.effective_mass, modes.participation,
                      modes.info)
    f1 = one.frequencies_hz[0]
    zeta = 0.02
    response = harmonic_response(one, [(_tip(mesh), 1, 1.0)], np.array([f1 / 100, f1]),
                                 damping=(zeta, f1, zeta, f1))
    mag = response["magnitude"][:, 0]
    assert mag[1] / mag[0] == pytest.approx(1.0 / (2.0 * zeta), rel=1e-4)


def test_the_half_power_bandwidth_of_the_frf_recovers_the_damping_ratio():
    """Damping wired the right way round: the -3 dB width of the first peak is ``2 zeta f_1``.

    The sweep has to straddle the whole bandwidth (4 % around ``f_1`` for ``zeta = 2 %``); a window narrower than
    that reports a bandwidth smaller than the real one, which is a property of the window, not of the model.
    """
    mesh = box_mesh(0.5, 0.01, 0.05, 20, 2, 3)
    modes = solve_modes(mesh, **STEEL, fixed=mesh.face_nodes("x-"), n_modes=6, checks=False)
    f1 = modes.frequencies_hz[0]
    zeta = 0.02
    freqs = np.linspace(0.94 * f1, 1.06 * f1, 6001)
    response = harmonic_response(modes, [(_tip(mesh), 1, 1.0)], freqs, damping=(zeta, f1, zeta, f1))
    mag = response["magnitude"][:, 0]
    above = np.nonzero(mag >= mag.max() / np.sqrt(2))[0]
    bandwidth = freqs[above[-1]] - freqs[above[0]]
    assert bandwidth == pytest.approx(2.0 * zeta * f1, rel=0.01)
    # and the peak sits on the natural frequency
    assert freqs[np.argmax(mag)] == pytest.approx(f1, rel=1e-3)


def test_rayleigh_coefficients_reproduce_the_stated_damping_ratios():
    alpha, beta = rayleigh_coefficients(0.01, 10.0, 0.05, 200.0)
    for zeta, f in ((0.01, 10.0), (0.05, 200.0)):
        w = 2 * np.pi * f
        assert alpha / (2 * w) + beta * w / 2 == pytest.approx(zeta, rel=1e-12)
    # one ratio at one frequency is the standard constant-damping case
    a2, b2 = rayleigh_coefficients(0.02, 30.0, 0.02, 30.0)
    w = 2 * np.pi * 30.0
    assert a2 / (2 * w) + b2 * w / 2 == pytest.approx(0.02, rel=1e-12)
    with pytest.raises(ValueError):
        rayleigh_coefficients(0.02, 30.0, 0.05, 30.0)         # one frequency, two ratios: no line


# ------------------------------------------------------------------ plane stress (triangle) mass
def test_the_plane_stress_mass_adds_up_to_the_mass_of_the_strip():
    V, F = box_tri_mesh(1.0, 0.1, 20, 4)
    mass = 7850.0 * 0.01 * 1.0 * 0.1
    lumped = assemble_mass_plane(V, F, 0.01, 7850.0, lumped=True)
    consistent = assemble_mass_plane(V, F, 0.01, 7850.0)
    assert lumped.diagonal().sum() / 2.0 == pytest.approx(mass, rel=1e-12)
    assert consistent.sum() / 2.0 == pytest.approx(mass, rel=1e-12)
    # the consistent triangle mass is the classic rho t A / 12 pattern
    elem = tri_mass(V[F[0]], 0.01, 7850.0)
    u, v = V[F[0]][1] - V[F[0]][0], V[F[0]][2] - V[F[0]][0]
    area = 0.5 * abs(u[0] * v[1] - u[1] * v[0])
    assert elem[0, 0] == pytest.approx(7850.0 * 0.01 * area * 2 / 12, rel=1e-12)


def test_the_plane_stress_stiffness_costs_no_energy_under_rigid_motion():
    V, F = box_tri_mesh(0.5, 0.08, 8, 3)
    res = plane_stress_rigid_body_residual(V, F, E=210e9, nu=0.3, thickness=0.01)
    assert res["translation_x"] < 1e-12
    assert res["rotation_z"] < 1e-12


def test_a_free_free_plane_strip_has_three_rigid_modes_and_the_axial_one_at_its_closed_form():
    """A free-free bar's axial mode is ``f = (1 / 2L) sqrt(E / rho)``: 2586 Hz for 1 m of steel."""
    V, F = box_tri_mesh(1.0, 0.1, 40, 4)
    modes = solve_modes_plane(V, F, E=210e9, nu=0.3, rho=7850.0, thickness=0.01, n_modes=6)
    first_elastic = modes.frequencies_hz[3]
    assert np.all(modes.frequencies_hz[:3] < 1e-3 * first_elastic)      # two translations and a rotation
    ux = (modes.modes[0::2] ** 2).sum(axis=0)                            # which mode moves lengthwise
    uy = (modes.modes[1::2] ** 2).sum(axis=0)
    axial = int(np.argmax(ux / (ux + uy)))
    assert modes.frequencies_hz[axial] == pytest.approx(0.5 * np.sqrt(210e9 / 7850.0) / 1.0, rel=0.01)
