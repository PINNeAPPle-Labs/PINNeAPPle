import numpy as np
import pytest

from examples.industrial_lpm.civil_profiled_lining_thermal import (
    LIMITS,
    audit_native,
    independent_steady,
    native,
    predicted_ledger,
)

G = dict(
    hearth_radius_m=3.0, height_m=16.0, lining_thickness_m=0.45, belly_ratio=1.25, throat_ratio=0.73
)
OPERATING = dict(
    conductivity_hot_w_m_k=2.0,
    conductivity_back_w_m_k=0.5,
    capacity_hot_j_m3_k=2e6,
    capacity_back_j_m3_k=0.8e6,
    hot_bulk_k=850.0,
    cold_bulk_k=305.0,
    hot_film_w_m2_k=45.0,
    cold_film_w_m2_k=14.0,
    report_time_s=4800.0,
    ramp_fraction=0.175,
    azimuthal_contrast=0.15,
)
COARSE = dict(sectors=8, radial=8, axial=2, steps=40)


def test_actual_profiled_conservation_and_tamper(tmp_path):
    _, q, v, d = native(G, OPERATING, tmp_path / "r", COARSE)
    assert all(d[k] <= limit for k, limit in LIMITS.items())
    assert d["stored_heat_j"] > 0 and d["hot_heat_j"] > d["cold_heat_j"]
    path = tmp_path / "r" / "native_fields.npz"
    assert audit_native(path, G, OPERATING, q, v, COARSE) == d
    assert predicted_ledger(G, OPERATING, v, COARSE)["energy_relative"] < 1e-8
    with pytest.raises(ValueError):
        audit_native(path, G, OPERATING, q, v + 1, COARSE)


def test_independent_annular_and_planar_controls():
    straight = G | dict(belly_ratio=1.0, throat_ratio=1.0)
    a = independent_steady(straight, OPERATING, COARSE)
    b = independent_steady(straight, OPERATING, COARSE | dict(sectors=16, radial=12))
    assert b["relative_heat_error"] < a["relative_heat_error"] and b["relative_heat_error"] < 0.02
    p = independent_steady(
        dict(thickness_m=0.25, width_m=0.5, height_m=0.7),
        OPERATING,
        dict(sectors=3, radial=12, axial=3, steps=40),
        True,
    )
    assert p["relative_heat_error"] < 1e-10 and p["relative_temperature_l2"] < 1e-10


def test_constant_isothermal_limit(tmp_path):
    _, _, v, d = native(
        G, OPERATING | dict(hot_bulk_k=OPERATING["cold_bulk_k"]), tmp_path / "zero", COARSE
    )
    np.testing.assert_array_equal(v, 0.0)
    assert d["stored_heat_j"] == 0 and d["hot_heat_j"] == 0
