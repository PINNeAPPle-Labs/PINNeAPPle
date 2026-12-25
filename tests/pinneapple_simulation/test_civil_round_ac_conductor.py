from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_round_ac_conductor import (
    audit_native,
    predicted_ledger,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_round_ac_conductor import (
    ConductorConfig,
    audit,
    mesh,
    solve,
)


def test_complex_power_and_current():
    c = ConductorConfig()
    d = audit(c, solve(c))
    assert (
        max(
            d[k]
            for k in (
                "total_current_relative",
                "local_maxwell_relative",
                "ampere_surface_relative",
                "complex_power_relative",
                "constitutive_relative",
            )
        )
        < 1e-8
    )
    assert d["joule_w_per_m"] > 0
    assert d["reactive_var_per_m"] > 0
    assert d["ac_dc_ratio"] > 1
    assert d["analytic_current_relative_l2"] < 1e-3


def test_independent_bessel_refinement():
    error = []
    for n in (16, 32, 64, 128):
        c = ConductorConfig(n=n)
        d = audit(c, solve(c))
        error.append(d["analytic_current_relative_l2"])
        assert d["analytic_impedance_relative"] < 0.01
    assert np.all(np.array(error[1:]) < 0.4 * np.array(error[:-1]))


def test_ordinary_low_frequency_limit():
    c = ConductorConfig(frequency_hz=0.1)
    d = audit(c, solve(c))
    assert d["ac_dc_ratio"] == pytest.approx(1.0, rel=1e-6)
    assert d["resistance_ohm_per_m"] == pytest.approx(
        1 / (np.pi * c.radius_m**2 * c.sigma_s_m), rel=1e-6
    )
    assert d["joule_w_per_m"] == pytest.approx(
        c.current_rms_a**2 / (np.pi * c.radius_m**2 * c.sigma_s_m), rel=1e-6
    )


@pytest.mark.parametrize(
    "param,val",
    [
        ("frequency_hz", 1000.0),
        ("current_rms_a", 200.0),
        ("sigma_s_m", 0.0),
        ("radius_m", 0.1),
        ("relative_mu", 3.0),
        ("n", 4),
    ],
)
def test_scope_bounds(param, val):
    with pytest.raises(ValueError):
        mesh(replace(ConductorConfig(), **{param: val}))


def test_archive_and_learned_current(tmp_path):
    _, _, q, y = simulate_native({}, {}, tmp_path / "case")
    f = tmp_path / "case" / "native_fields.npz"
    assert audit_native(f, {}, {}, q, y)["joule_archive_relative"] == 0.0
    d = predicted_ledger(ConductorConfig(), y)
    assert d["current_relative"] < 1e-10
    assert d["joule_constitutive_relative"] < 1e-10
    wrong = y.copy()
    wrong[:, 0] *= 2
    assert predicted_ledger(ConductorConfig(), wrong)["current_relative"] > 0.9
    with np.load(f) as a:
        r = {k: a[k] for k in a.files}
    r["magnetic_a_m"][1] += 0.02
    np.savez_compressed(f, **r)
    assert audit_native(f, {}, {}, q, y)["magnetic_archive_relative"] > 0.0
    r["ring_area_m2"][0] *= 2
    np.savez_compressed(f, **r)
    with pytest.raises(ValueError, match="mismatch"):
        audit_native(f, {}, {}, q, y)


def test_existing_scalar_slab_api():
    from pinneapple_physics.pde_environment.presets.electromagnetics import em_skin_effect

    p = em_skin_effect()
    assert p.fields == ("Ar", "Ai")
    assert p.pde.kind == "eddy_current_az"
