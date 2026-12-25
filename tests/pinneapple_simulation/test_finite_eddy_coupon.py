"""Actual civil coupon native reference and analytic limiting checks."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.finite_eddy_coupon import (
    audit_native,
    predicted_ledger,
    simulate_native,
    targets,
)
from pinneapple_simulation.numerical_solvers.finite_eddy_coupon import (
    EddyCouponConfig,
    audit,
    mesh,
    skin_depth_reference,
    solve,
)


@pytest.fixture(scope="module")
def ref():
    c = EddyCouponConfig()
    return c, solve(c)


def test_native_energy_and_passivity(ref):
    c, r = ref
    d = audit(c, r)
    assert d["metal_cells"] > 50
    assert d["delta_resistance_ohm"] > 0 and d["delta_reactance_ohm"] < 0
    assert d["recess_contrast_abs_ohm"] > 0
    assert (
        max(
            d[k]
            for k in (
                "local_operator_relative",
                "air_local_operator_relative",
                "intact_operator_relative",
                "real_power_relative",
                "reactive_power_relative",
                "intact_real_power_relative",
                "divergence_relative",
                "amp_turn_relative",
            )
        )
        < 1e-8
    )
    assert d["joule_power_w"] == pytest.approx(
        0.5 * c.current_peak_a**2 * d["delta_resistance_ohm"]
    )


def test_exact_coupon_and_coil_geometry():
    c = EddyCouponConfig()
    re, ze, m, coil, sigma, J, vol = mesh(c)
    expected = (
        np.pi * c.coupon_radius_m**2 * c.thickness_m
        - np.pi * c.recess_radius_m**2 * c.thickness_m * c.recess_depth_fraction
    )
    assert np.sum(vol[m]) == pytest.approx(expected, rel=1e-11)
    assert np.sum(J * np.diff(re)[:, None] * np.diff(ze)[None, :]) == pytest.approx(
        c.turns * c.current_peak_a
    )
    assert not np.any(m & coil)
    assert np.all(sigma[~m] == 0)


def test_analytic_skin_depth_refinement():
    c = EddyCouponConfig()
    coarse = skin_depth_reference(c, 8)
    fine = skin_depth_reference(c, 32)
    assert fine["complex_l2"] < coarse["complex_l2"]
    assert fine["complex_l2"] < 1e-3
    assert fine["skin_depth_amplitude_relative"] < 1e-3


def test_frequency_depth():
    c = EddyCouponConfig()
    a = skin_depth_reference(c)["skin_depth_m"]
    b = skin_depth_reference(replace(c, frequency_hz=c.frequency_hz * 4))["skin_depth_m"]
    assert b == pytest.approx(a / 2)


def test_intact_limit():
    c = replace(EddyCouponConfig(), recess_depth_fraction=0.0)
    d = audit(c, solve(c))
    assert d["recess_contrast_abs_ohm"] < 1e-12


def test_peak_current_scaling(ref):
    c, r = ref
    a = audit(c, r)
    b = replace(c, current_peak_a=c.current_peak_a * 2)
    d = audit(b, solve(b))
    assert d["delta_impedance_abs_ohm"] == pytest.approx(a["delta_impedance_abs_ohm"])
    assert d["joule_power_w"] == pytest.approx(4 * a["joule_power_w"])


@pytest.mark.parametrize(
    "key",
    [
        "potential_wb_m",
        "eddy_current_a_m2",
        "joule_density_w_m3",
        "intact_potential_wb_m",
        "radial_flux_wb",
    ],
)
def test_tampering_detected(ref, key):
    c, r = ref
    bad = {k: v.copy() for k, v in r.items()}
    bad[key].flat[0] += 1.0
    with pytest.raises(ValueError):
        audit(c, bad)


def test_constitutive_replay(ref):
    c, r = ref
    q, y = targets(r)
    d = predicted_ledger(c, q, y)
    assert d["current_constitutive_relative"] < 1e-12
    assert d["joule_constitutive_relative"] < 1e-12
    assert d["joule_nonnegative_violation"] == 0


def test_real_native_archive(tmp_path):
    c = EddyCouponConfig()
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    p = tmp_path / "case" / "native_fields.npz"
    assert audit_native(p, {}, {}, q, y, config=c)["real_power_relative"] < 1e-8
    y[0, 0] += 1
    with pytest.raises(ValueError, match="label/query"):
        audit_native(p, {}, {}, q, y, config=c)
