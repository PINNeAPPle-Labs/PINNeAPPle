import shutil
from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_rack_room_openfoam import (
    audit_native,
    predicted_ledger,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_rack_room_openfoam import (
    RackRoomConfig,
    blockmesh,
    ledger,
    load_native,
    run_case,
)


def test_geometry_and_scope():
    s = blockmesh(RackRoomConfig(n=1))
    assert s.count("hex (") == 28
    assert all(x in s for x in ("racks", "inlet", "outlet", "walls"))
    with pytest.raises(ValueError):
        blockmesh(RackRoomConfig(viscosity_m2_s=1e-5))


requires_foam = pytest.mark.skipif(
    not all(shutil.which(x) for x in ("blockMesh", "checkMesh", "buoyantBoussinesqSimpleFoam")),
    reason="Requires real OpenFOAM runtime",
)


@requires_foam
def test_actual_native_and_archive(tmp_path):
    c = RackRoomConfig(n=1, iterations=300)
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    path = tmp_path / "case" / "native_fields.npz"
    d = audit_native(path, {}, {}, q, y, config=c)
    assert d["rack_heat_w"] > 0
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
            )
        )
        < 1e-6
    )
    assert d["temperature_excess_k"] == 0
    assert d["rack_heat_w"] == pytest.approx(d["supply_heat_w"] + d["return_heat_w"], rel=1e-6)
    assert predicted_ledger(c, y)["temperature_range_excess_scaled"] == 0.0
    with np.load(path) as a:
        r = {k: a[k] for k in a.files}
    r["phi_m3_s"][0] += 0.01
    assert ledger(c, r)["local_mass_relative"] > 0.001
    np.savez_compressed(path, **r)
    with pytest.raises(ValueError, match="replay mismatch"):
        audit_native(path, {}, {}, q, y, config=c)


@requires_foam
def test_independent_uniform_temperature_limit(tmp_path):
    c = RackRoomConfig(n=1, iterations=300)
    c = replace(c, rack_temperature_k=c.supply_temperature_k)
    run_case(c, tmp_path / "case")
    r = load_native(c, tmp_path / "case")
    d = ledger(c, r)
    assert np.max(abs(r["temperature_k"] - c.supply_temperature_k)) < 1e-8
    assert abs(d["rack_heat_w"]) < 1e-6
    assert d["local_mass_relative"] < 1e-6


def test_legacy_contract_untouched():
    from pinneapple_physics.pde_environment.presets.engineering import datacenter_cfd_3d

    p = datacenter_cfd_3d()
    assert p.fields == ("u", "v", "w", "p", "T")
    assert p.solver_spec["solver"] == "buoyantSimpleFoam"
