"""Actual heterogeneous 2D Biot, analytical Terzaghi, and tamper replay."""

from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.biot2d import archive_native, audit_config
from pinneapple_simulation.oilfield.biot2d import Biot2DConfig, solve_biot2d, terzaghi_reference


def test_actual_two_dimensional_heterogeneous_biot(tmp_path):
    c = replace(Biot2DConfig(), nx=16, nz=8, steps_per_stage=24)
    r, sys = solve_biot2d(c)
    d = r.diagnostics(c, sys)
    assert d["max_abs_horizontal_darcy_m_s"] > 0 and d["peak_abs_horizontal_displacement_m"] > 0
    assert d["peak_settlement_m"] > 0 and d["net_boundary_outflow_m3"] > 0
    assert (
        max(
            d[k]
            for k in ("fluid_balance_relative", "force_balance_relative", "moment_balance_relative")
        )
        < 1e-8
    )
    assert (
        np.max(abs(r.displacement_m[:, sys.displacement_fixed // 2, sys.displacement_fixed % 2]))
        < 1e-12
    )
    _, q, y = archive_native(c, r, sys, tmp_path)
    assert (
        max(
            audit_config(
                tmp_path / "native_fields.npz", c, q.astype(np.float32), y.astype(np.float32)
            )
        )
        < 1e-8
    )
    wrong = y.copy()
    wrong[-1, 1] += 1e-3
    with pytest.raises(ValueError, match="target reconstruction"):
        audit_config(tmp_path / "native_fields.npz", c, q, wrong)
    with np.load(tmp_path / "native_fields.npz", allow_pickle=False) as a:
        data = {k: a[k].copy() for k in a.files}
    data["mechanical_reaction_n"][-1, 0] += 1e6
    np.savez_compressed(tmp_path / "tamper.npz", **data)
    with pytest.raises(ValueError, match="force or fluid recurrence"):
        audit_config(tmp_path / "tamper.npz", c, q, y)


def test_homogeneous_terzaghi_independent_limit():
    evidence, r, sys = terzaghi_reference(Biot2DConfig())
    assert evidence["pressure_error"] < 0.02
    assert evidence["settlement_error"] < 0.02
    assert np.max(abs(r.displacement_m[:, :, 0])) < 1e-9
    assert np.max(abs(r.darcy_flux_m_s[:, :, 0])) < 1e-9


def test_reject_unsupported_incompressible_limit():
    with pytest.raises(ValueError):
        replace(Biot2DConfig(), storage_pa_inv=0.0)
