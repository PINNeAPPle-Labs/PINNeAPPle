"""Run the existing PINNeAPPle concentric CHT candidate through native CHT.

The candidate geometry/thermo generator and postprocessor remain in
pinneapple_systems.process_components; this module connects the two to the
strict regional native field and patch extraction.
"""
from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .multi_region import (
    MultiRegionCHTConfig,
    MultiRegionCHTResult,
    RegionRequest,
    ScalarPatchRequest,
    run_native_cht,
)
from .native_case import NativeField

_T = (0, 0, 0, 1, 0, 0, 0)
_U = (0, 1, -1, 0, 0, 0, 0)
_P = (1, -1, -2, 0, 0, 0, 0)  # actual thermodynamic pressure Pa
_PHI = (1, 0, -1, 0, 0, 0, 0)  # integrated mass flux kg/s per face


@dataclass
class ConcentricCHTResult:
    native: MultiRegionCHTResult
    diagnostics: dict


def _stream_request(name):
    return RegionRequest(
        name, "fluid", (NativeField("T", 1, _T), NativeField("U", 3, _U), NativeField("p", 1, _P)),
        tuple(ScalarPatchRequest(f, name + end, kind, dims)
              for end in ("Inlet", "Outlet")
              for f, kind, dims in (("phi", "surfaceScalarField", _PHI),
                                    ("T", "volScalarField", _T), ("p", "volScalarField", _P))),
    )


def _diagnostics(out, plan, solid_density, solid_cp):
    from pinneapple_systems.process_components.cht_postprocess import exchanger_indicators

    properties = {r["name"]: r["properties"] for r in plan["regions"] if r["kind"] == "fluid"}

    def indicators(i):
        patches = {}
        for r in ("hot", "cold"):
            series = out.patches[r]
            for name in (r + "Inlet", r + "Outlet"):
                patches[name] = dict(mass_flux=series["phi", name].values[i],
                                     temperature=series["T", name].values[i],
                                     pressure=series["p", name].values[i],
                                     area=series["phi", name].area)
        # Never assert steady for a completed transient run.
        return exchanger_indicators(patches, properties["hot"]["cp"], properties["cold"]["cp"])

    result = indicators(-1)
    result["actual_final_time_s"] = float(out.times[-1])
    result["interfaces"] = list(out.interfaces)
    if len(out.times) < 2:
        return result
    previous = indicators(-2)
    dt = float(out.times[-1] - out.times[-2])
    storage = {}
    for name, region in out.regions.items():
        rho, cp = ((solid_density, solid_cp) if name == "wall"
                   else (properties[name]["density"], properties[name]["cp"]))
        delta = region.fields["T"][-1, :, 0] - region.fields["T"][-2, :, 0]
        storage[name] = float(rho * cp * np.dot(region.cell_volumes, delta) / dt)
    # Trapezoid-averaged inlet/outlet sensible advective rate over the
    # latest saved interval. Not full native energy-equation closure:
    # excludes axial conductive boundary fluxes, pressure/kinetic work.
    advective = (previous["hot_heat_loss_w"] - previous["cold_heat_gain_w"] +
                 result["hot_heat_loss_w"] - result["cold_heat_gain_w"]) / 2
    result["limitations"][-1] = ("Approximate transient sensible storage budget reported separately; "
                                 "interface heat flux and full energy closure not evaluated")
    result["transient_sensible_budget"] = {
        "window_s": (float(out.times[-2]), float(out.times[-1])),
        "storage_rate_by_region_w": storage,
        "storage_rate_w": sum(storage.values()),
        "net_advective_heat_in_w_trapezoid": advective,
        "net_advective_minus_storage_w": advective - sum(storage.values()),
        "scope": "constant-property sensible heat estimate; excludes conductive end flux, pressure/kinetic terms",
        "scientifically_validated": False,
    }
    return result


def run_concentric_cht(
    plan: dict, *, end_time: float = 60, delta_t: float = .2, solid_density: float = 8000,
    solid_cp: float = 500, pressure_pa: float = 101325, quadrant_cells: int = 4,
    radial_cells: tuple[int, int, int] = (4, 2, 4), timeout_s: float = 180,
    max_cells: int = 250_000,
) -> ConcentricCHTResult:
    """Execute the existing laminar constant-property countercurrent HX plan.

    This generated, coupled engineering demonstration is not a qualified
    industrial exchanger. It applies the candidate's explicit geometry and
    materials, checks all meshes/interfaces, runs native fluid-solid-fluid CHT,
    and extracts mass flows, temperature/pressure and sensible heat diagnostics.
    """
    from pinneapple_systems.process_components.cht_case import assemble_case

    candidate = assemble_case(plan, solid_density=solid_density, solid_cp=solid_cp,
                              pressure_pa=pressure_pa, end_time=end_time, delta_t=delta_t,
                              quadrant_cells=quadrant_cells, radial_cells=radial_cells)
    if candidate["cell_count"] > max_cells:
        raise ValueError("generated region cell count exceeds configured maximum")
    cfg = MultiRegionCHTConfig((_stream_request("hot"), _stream_request("cold"),
                                RegionRequest("wall", "solid", (NativeField("T", 1, _T),))),
                               end_time, sample_times="all", timeout_s=timeout_s, max_cells=max_cells)
    with tempfile.TemporaryDirectory(prefix="pinneapple-concentric-cht-") as temp:
        root = Path(temp)
        for name, content in candidate["files"].items():
            if name == "system/controlDict":
                # Preserve every scheduled snapshot and avoid rounding
                # flow/temperature evidence to six significant digits.
                content = content.replace("purgeWrite 2;", "purgeWrite 0;")
                content = content.replace("writeFormat ascii;", "writeFormat ascii;\nwritePrecision 15;")
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        out = run_native_cht(root, cfg, trusted_case=True)
    return ConcentricCHTResult(out, _diagnostics(out, plan, solid_density, solid_cp))
