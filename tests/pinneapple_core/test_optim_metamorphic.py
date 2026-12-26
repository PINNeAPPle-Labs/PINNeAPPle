"""Continuous metamorphic smoke for the existing NumPy/SLSQP fixture.

Each case keeps its strict JSON reproduction record in pytest's tmp_path and
prints it with ``pytest -s``. This does not exercise the proposed sparse LP/MILP API.
"""

import json
import platform

import numpy as np
import pytest
import scipy

from pinneapple_core.optim import PhysicsOptimizer, ineq

# Same two-variable bounded quadratic and vector constraints as test_optim.py.
_NAMES = ("x", "y")
_BOUNDS = {"x": (0, 4, 3.0), "y": (0, 4)}
_OBJECTIVE_TOL = 1e-6
_FEASIBILITY_TOL = 1e-6
_ANALYTICAL_MINIMUM = 0.25


def _objective(point):
    return (point["x"] - 1) ** 2 + (point["y"] - 3) ** 2


def _rows(point):
    return np.array([point["x"] - 2, point["y"] - 2.5])


def _measure(point):
    """Re-evaluate in original variables, not the transformed solver's units."""
    assert all(np.isfinite(point[name]) for name in _NAMES)
    violation = max(
        0.0,
        *_rows(point),
        *(max(_BOUNDS[name][0] - point[name], point[name] - _BOUNDS[name][1]) for name in _NAMES),
    )
    return {"objective": float(_objective(point)), "violation": float(violation)}


def _assert_equivalent(measured, reference):
    # Do not require identical coordinates: equivalent formulations may have tied optima.
    assert measured["violation"] <= _FEASIBILITY_TOL
    assert abs(measured["objective"] - reference) <= _OBJECTIVE_TOL


@pytest.mark.parametrize("seed", (0, 1, 2, 3))
def test_seeded_continuous_formulation_inverse_mapping(seed, tmp_path):
    original = PhysicsOptimizer(
        _BOUNDS, _objective, [ineq(_rows)], backend="numpy", argument="dict", tol=_FEASIBILITY_TOL
    ).minimize("slsqp")
    baseline = _measure(original.params)
    assert original.success
    _assert_equivalent(baseline, _ANALYTICAL_MINIMUM)

    rng = np.random.default_rng(seed)
    variable_order = rng.permutation(len(_NAMES)).tolist()
    row_order = rng.permutation(2).tolist()
    row_scales = rng.uniform(0.5, 3.0, size=2)
    inverse_names = {"u": "x", "v": "y"}
    forward_names = {original_name: new_name for new_name, original_name in inverse_names.items()}

    def inverse(point):
        return {original_name: point[new_name] for new_name, original_name in inverse_names.items()}

    transformed_bounds = {
        forward_names[_NAMES[index]]: _BOUNDS[_NAMES[index]] for index in variable_order
    }

    def transformed_rows(point):
        return row_scales * _rows(inverse(point))[row_order]

    transformed = PhysicsOptimizer(
        transformed_bounds,
        lambda point: _objective(inverse(point)),
        [ineq(transformed_rows)],
        backend="numpy",
        argument="dict",
        tol=_FEASIBILITY_TOL,
    ).minimize("slsqp", seed=seed)
    mapped = inverse(transformed.params)
    measured = _measure(mapped)

    # Deliberate inverse-name corruption; the same original-unit oracle must reject it.
    wrong_inverse = {"u": "y", "v": "x"}
    mismapped = {name: transformed.params[new_name] for new_name, name in wrong_inverse.items()}
    counterexample = _measure(mismapped)
    record = {
        "seed": seed,
        "solver": {
            "method": "slsqp",
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "tolerances": {"objective": _OBJECTIVE_TOL, "original_feasibility": _FEASIBILITY_TOL},
        "transform": {
            "variables": list(transformed_bounds),
            "variable_order": variable_order,
            "row_order": row_order,
            "positive_row_scales": row_scales.tolist(),
            "inverse_names": inverse_names,
        },
        "original": {"point": original.params, **baseline, "success": original.success},
        "transformed": {
            "point": transformed.params,
            "mapped_point": mapped,
            **measured,
            "success": transformed.success,
        },
        "counterexample": {
            "wrong_inverse_names": wrong_inverse,
            "mapped_point": mismapped,
            **counterexample,
        },
    }
    serialized = json.dumps(record, allow_nan=False, indent=2, sort_keys=True)
    report = tmp_path / f"metamorphic_seed_{seed}.json"
    report.write_text(serialized + "\n", encoding="utf-8")
    assert json.loads(report.read_text(encoding="utf-8")) == record
    print(serialized)

    assert transformed.success, serialized
    _assert_equivalent(measured, baseline["objective"])
    _assert_equivalent(measured, _ANALYTICAL_MINIMUM)
    assert counterexample["violation"] > _FEASIBILITY_TOL
    assert abs(counterexample["objective"] - _ANALYTICAL_MINIMUM) > _OBJECTIVE_TOL
    with pytest.raises(AssertionError):
        _assert_equivalent(counterexample, _ANALYTICAL_MINIMUM)
