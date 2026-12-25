import shutil
from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_enclosure_exchange import (
    audit_native,
    predicted_ledger,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_enclosure_exchange import (
    EnclosureConfig,
    blockmesh,
    ledger,
    load_native,
    run_case,
)

requires_foam = pytest.mark.skipif(
    not all(shutil.which(x) for x in ("blockMesh", "checkMesh", "buoyantBoussinesqSimpleFoam")),
    reason="Requires actual OpenFOAM runtime",
)


def test_stationary_geometry_scope():
    s = blockmesh(EnclosureConfig(n=1))
    assert s.count("hex (") == 27
    assert all(x in s for x in ("heated", "inlet", "outlet", "walls"))
    with pytest.raises(ValueError):
        blockmesh(EnclosureConfig(viscosity_m2_s=1e-5))


@requires_foam
def test_actual_native_heat_flux_and_archive(tmp_path):
    c = EnclosureConfig(n=1, iterations=600)
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    f = tmp_path / "case" / "native_fields.npz"
    d = audit_native(f, {}, {}, q, y, config=c)
    assert (
        max(
            d[k]
            for k in (
                "local_mass_relative",
                "global_mass_relative",
                "inlet_flow_relative",
                "blocked_wall_flux_relative",
                "local_energy_relative",
                "global_energy_relative",
                "volume_relative",
                "prescribed_heat_relative",
            )
        )
        < 1e-6
    )
    assert d["panel_heat_w"] == pytest.approx(9.6, rel=1e-12)
    assert d["panel_heat_w"] == pytest.approx(d["supply_heat_w"] + d["return_heat_w"], rel=1e-6)
    assert predicted_ledger(c, y)["temperature_below_supply_k"] == 0.0
    with np.load(f) as a:
        r = {k: a[k] for k in a.files}
    r["phi_m3_s"][0] += 0.01
    assert ledger(c, r)["local_mass_relative"] > 0.01
    np.savez_compressed(f, **r)
    with pytest.raises(ValueError, match="replay mismatch"):
        audit_native(f, {}, {}, q, y, config=c)


@requires_foam
def test_independent_linear_heat_and_uniform_limit(tmp_path):
    c = EnclosureConfig(n=1, iterations=600)
    values = []
    for i, q in enumerate((0.0, 25.0, 50.0)):
        conf = replace(c, heat_flux_w_m2=q)
        folder = tmp_path / f"case{i}"
        run_case(conf, folder)
        r = load_native(conf, folder)
        assert ledger(conf, r)["global_energy_relative"] < 1e-6
        values.append(r)
    z, h, f = values
    assert np.max(abs(z["temperature_k"] - c.supply_temperature_k)) < 1e-8
    np.testing.assert_allclose(
        f["temperature_k"] - c.supply_temperature_k,
        2 * (h["temperature_k"] - c.supply_temperature_k),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(f["velocity_m_s"], h["velocity_m_s"], rtol=1e-7, atol=1e-8)
