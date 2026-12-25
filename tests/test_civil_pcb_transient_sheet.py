from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_pcb_transient_sheet import (
    audit_native,
    native_check,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_pcb_transient_sheet import (
    BoardConfig,
    audit,
    solve,
)


def test_uniform_and_insulated():
    c = BoardConfig(mode="uniform", steps=240)
    d = audit(c, solve(c))
    native_check(d)
    assert d["analytic_relative_l2"] < 0.01
    c = replace(c, htop=0, hbottom=0)
    d = audit(c, solve(c))
    native_check(d)
    assert d["analytic_relative_l2"] < 1e-10


def test_convergence(tmp_path):
    d = run_convergence(tmp_path / "study")
    assert d["space_order"][-1] > 1.9
    assert d["time_order"][-1] > 0.95
    assert all(v["passed"] for v in d["sensitivity"].values())


def test_tamper(tmp_path):
    c = BoardConfig()
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    f = tmp_path / "case" / "native_fields.npz"
    audit_native(f, {}, {}, q, y, config=c)
    with np.load(f) as a:
        d = {k: a[k] for k in a.files}
    d["input_w"][2, 2, 2] += 0.5
    np.savez_compressed(f, **d)
    with pytest.raises(ValueError, match="source"):
        audit_native(f, {}, {}, q, y, config=c)


def test_legacy():
    from pinneapple_physics.pde_environment.presets import get_preset

    s = get_preset("pcb_thermal")
    assert s.fields == ("T",)
    assert s.pde.kind == "heat_equation_steady_anisotropic"
    assert "k_z" in s.pde.params
