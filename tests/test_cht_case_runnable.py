"""The candidate case has to run with the command list it ships.

A case that only looks complete is worse than none: the manifest lists blockMesh, splitMeshRegions,
checkMesh and chtMultiRegionFoam, so the files those commands read have to exist and agree. Both
failures these tests pin down stopped a real run:

* splitMeshRegions reads fvSchemes and fvSolution at the case level before splitting, not only in
  system/<region>/, and exited with "cannot find file system/fvSchemes";
* the solid region is thermodynamically compressible (rhoConst), so the solver reads p and p_rgh
  there as well, and stopped at "cannot find file 0/wall/p";
* the interface patches are named by splitMeshRegions (<region>_to_<region>), while the fields are
  written before the split: names chosen by the caller made 0/hot/T reference a patch the mesh did
  not have.
"""
import pytest

from pinneapple_systems.process_components.cht_case import SPLIT_INTERFACES, assemble_case
from pinneapple_systems.process_components.cht_case_spec import plan_concentric_cht


def plan():
    hot = dict(mass_flow=.03, density=998, viscosity=.001, cp=4180, thermal_k=.6, temperature_k=353.15)
    cold = dict(mass_flow=.06, density=998, viscosity=.001, cp=4180, thermal_k=.6, temperature_k=293.15)
    return plan_concentric_cht((.01, .012, .025), .25, hot, cold, 16., 20, 8)


def case(**kwargs):
    return assemble_case(plan(), solid_density=8000, solid_cp=500, quadrant_cells=4,
                         radial_cells=(4, 2, 4), **kwargs)


def test_case_level_dicts_exist():
    files = case()["files"]
    assert "system/fvSchemes" in files and "system/fvSolution" in files
    # splitMeshRegions reads them before it splits, so they cannot live only inside the regions
    assert files["system/fvSchemes"] == files["system/hot/fvSchemes"]


def test_solid_region_has_pressure_fields():
    files = case()["files"]
    for name in ("p", "p_rgh"):
        assert f"0/wall/{name}" in files, f"the solver reads 0/wall/{name} and stops without it"
        assert "type calculated;" in files[f"0/wall/{name}"]


def test_default_interface_names_are_the_split_names():
    files = case()["files"]
    for region in ("hot", "cold"):
        other = "wall"
        patch = f"{region}_to_{other}"
        assert patch in files[f"0/{region}/T"], f"{patch} is what splitMeshRegions creates"
    assert "wall_to_hot" in files["0/wall/T"] and "wall_to_cold" in files["0/wall/T"]


def test_caller_may_still_rename_interfaces():
    named = {key: value.upper() for key, value in SPLIT_INTERFACES.items()}
    files = case(interfaces=named)["files"]
    assert "HOT_TO_WALL" in files["0/hot/T"]


def test_manifest_commands_match_the_mesh_it_generates():
    result = case()
    assert result["commands"][0] == ["blockMesh"]
    assert result["commands"][1] == ["splitMeshRegions", "-cellZones", "-overwrite"]
    assert ["chtMultiRegionFoam"] == result["commands"][-1]
    assert result["cell_count"] > 0
    assert "hot" in result["files"]["system/blockMeshDict"]


def test_rejects_impossible_time_budget():
    with pytest.raises(ValueError):
        assemble_case(plan(), end_time=10., delta_t=1e6)
