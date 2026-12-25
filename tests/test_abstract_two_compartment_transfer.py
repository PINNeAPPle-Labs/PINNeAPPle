from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.abstract_two_compartment_transfer import (
    audit_native,
    native_check,
    run_convergence,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.abstract_two_compartment_transfer import (
    TransferConfig,
    audit,
    solve,
)


def test_limits():
    c = TransferConfig(k_sink=0)
    d = audit(c, solve(c))
    native_check(d)
    assert d["zero_sink_abs_error"] == 0
    c = replace(c, k_ab=0, k_ba=0, k_sink=0.5)
    d = audit(c, solve(c))
    native_check(d)
    assert d["one_state_exact_max_abs_error"] < 1e-8
    c = replace(c, k_sink=0)
    assert np.all(solve(c)["states"] == solve(c)["states"][0])


def test_convergence_and_sensitivity(tmp_path):
    d = run_convergence(tmp_path / "study")
    assert d["resolutions"]["steps_4"]["native_screen"] == "REJECT"
    assert d["resolutions"]["steps_128"]["native_screen"] == "PASS"
    assert d["time_order"][-1] > 3.9
    assert (
        d["resolutions"]["higher_sink"]["final_sink"] > d["resolutions"]["lower_sink"]["final_sink"]
    )


def test_tampering(tmp_path):
    c = TransferConfig()
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    f = tmp_path / "case" / "native_fields.npz"
    audit_native(f, {}, {}, q, y, config=c)
    with np.load(f) as a:
        d = {k: a[k] for k in a.files}
    d["states"][30, 0] += 0.02
    d["states"][30, 1] -= 0.02
    d["target"] = d["states"]
    np.savez_compressed(f, **d)
    with pytest.raises(ValueError):
        audit_native(f, {}, {}, q, d["target"], config=c)


def test_invalid():
    with pytest.raises(ValueError):
        TransferConfig(k_ab=-1)
    with pytest.raises(ValueError):
        TransferConfig(duration=6, k_ab=2, k_ba=2, k_sink=2, steps=4)
