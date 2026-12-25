"""Independent spectral moment and original ID/OOD protocol controls."""

import numpy as np
from pinneapple_analysis.benchmark.builtin import inverse_heat_impl as legacy

from benchmarks.industrial.inverse_heat_spectral.run import (
    LX,
    LY,
    posterior,
    sensor_table,
    spectral_setup,
)


def test_exact_source_and_protocol():
    q, _ = spectral_setup(32)
    assert abs(q[0, 0] * LX * LY - 1) < 1e-14
    assert legacy.CASES == {
        "id": [(10.0, 25.0), (5.0, 60.0), (15.0, 10.0)],
        "ood": [(10.0, 150.0), (10.0, 200.0)],
    }


def test_spectral_refinement_and_inverse():
    ref = sensor_table([25], 192)
    assert np.linalg.norm(sensor_table([25], 96) - ref) < np.linalg.norm(
        sensor_table([25], 24) - ref
    )
    grid = np.geomspace(1, 300, 801)
    table = sensor_table(grid, 96)
    med, lo, hi, mass = posterior(grid, table, 10, 25 + 10 * sensor_table([25], 192)[0])
    assert abs(mass.sum() - 1) < 1e-12
    assert lo < 25 < hi
    assert abs(med - 25) < 2
