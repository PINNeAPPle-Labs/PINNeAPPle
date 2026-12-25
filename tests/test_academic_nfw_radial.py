"""Independent conservative mathematical NFW reference checks."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad

from examples.industrial_lpm.academic_nfw_radial import (
    audit_native,
    predicted_ledger,
    run_convergence,
    simulate_native,
)
from pinneapple_physics.pde_environment.presets.astrophysics import nfw_potential_exact
from pinneapple_simulation.numerical_solvers.academic_nfw_radial import (
    NFWConfig,
    audit,
    gradient_exact,
    mass_exact,
    mass_integrand,
    potential_exact,
    solve,
)


def test_analytic_legacy_positive_radius_and_center():
    c = NFWConfig(rs=1.2, rho_s=0.8, G=1.1)
    x = np.linspace(0.001, c.radius, 101)
    assert np.allclose(
        potential_exact(c, x), nfw_potential_exact(x, c.G, c.rho_s, c.rs), rtol=1e-14
    )
    assert potential_exact(c, 0) == pytest.approx(-4 * np.pi * c.G * c.rho_s * c.rs**2)
    assert gradient_exact(c, 0) == pytest.approx(2 * np.pi * c.G * c.rho_s * c.rs)
    assert mass_exact(c, 0) == 0
    for r in (0.000001, 0.002, 1.0, 5.0):
        assert mass_exact(c, r) == pytest.approx(
            quad(lambda a: float(mass_integrand(c, a)), 0, r, epsabs=1e-20)[0], rel=1e-11
        )
    assert np.allclose(
        gradient_exact(c, x[1:-1]),
        (potential_exact(c, x[1:-1] + 1e-5) - potential_exact(c, x[1:-1] - 1e-5)) / 2e-5,
        rtol=1e-8,
    )


def test_native_flux_energy_and_domain():
    c = NFWConfig()
    r = solve(c)
    d = audit(c, r)
    assert (
        max(
            d[k]
            for k in (
                "local_flux_relative",
                "potential_flux_relative",
                "energy_identity_relative",
                "independent_total_mass_relative",
            )
        )
        < 1e-10
    )
    assert d["potential_exact_relative_l2"] < 1e-3
    assert d["central_potential_relative"] < 1e-3
    assert r["flux"][0] == 0 and r["shell_mass"][0] > 0
    assert r["radial_gradient"][0] > 0
    b = solve(replace(c, radius=10))
    assert b["enclosed_face"][-1] > r["enclosed_face"][-1]
    assert b["outer_potential"] > r["outer_potential"]


def test_convergence(tmp_path):
    d = run_convergence(tmp_path / "study")
    r = d["resolutions"]
    for k in ("uniform", "graded"):
        assert (
            r[f"{k}_256"]["potential_exact_relative_l2"]
            < r[f"{k}_16"]["potential_exact_relative_l2"]
        )
        assert 1.7 < d["observed_potential_orders"][k][-1] < 2.3
    assert r["graded_128"]["native_screen"] == "PASS"


def test_archive_and_learned(tmp_path):
    c = NFWConfig()
    folder = tmp_path / "native"
    _, _, q, y = simulate_native({}, {}, folder, config=c)
    assert (
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)[
            "energy_identity_relative"
        ]
        < 1e-10
    )
    d = predicted_ledger(c, q, y)
    assert d["gradient_mass_identity_relative"] < 1e-10
    assert d["gradient_potential_relative"] < 0.01
    bad = y.copy()
    bad[:, 1] *= -1
    assert predicted_ledger(c, q, bad)["mass_nonnegative_violation"] > 1
    with np.load(folder / "native_fields.npz", allow_pickle=False) as a:
        r = {k: a[k] for k in a.files}
    r["flux"][4] += 1
    np.savez_compressed(folder / "native_fields.npz", **r)
    with pytest.raises(ValueError, match="Native radial NFW"):
        audit_native(folder / "native_fields.npz", {}, {}, q, y, config=c)
