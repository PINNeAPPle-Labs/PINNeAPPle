import numpy as np
import pytest
from pinneapple_hub.zoo.civil_industrial_geometry import info,load_case,case_report,step_path,SECTORS

def test_geometry_catalog_reads_actual_cases_and_cad():
    meta=info();total=0
    for sector in SECTORS:
        assert meta["sectors"][sector]["industrial_veriphysics"]["decisao"]=="REVIEW"
        split=meta["sectors"][sector]["geometry_split"]
        keys=[k for x in split.values() for k in x]
        assert sorted(keys)==list(range(6)) and len(set(keys))==6
        for i in keys:
            data=load_case(sector,i);m=case_report(sector,i);p=step_path(sector,i)
            assert np.isfinite(data["vm"]).all()
            assert len(data["tets"])==m["tetrahedra"]
            assert m["min_sampled_p2_jacobian"]>0
            assert m["balance"]["imbalance"]<1e-8
            assert m["STEP_unit_audit"]["relative_volume_vs_native_FEM_CAD"]<1e-5
            assert "SI_UNIT(.MILLI.,.METRE.)" in p.read_text()
            total+=len(data["tets"])
    assert total==63564

def test_invalid_requests_rejected():
    with pytest.raises(ValueError):load_case("unknown",0)
    with pytest.raises(ValueError):step_path(SECTORS[0],True)
    with pytest.raises(ValueError):case_report(SECTORS[1],6)

def test_local_refinement_keeps_sharp_peak_review():
    from pinneapple_hub.zoo.civil_industrial_geometry import local_fixture_refinement_report,load_local_fixture_refinement
    report=local_fixture_refinement_report()
    assert report["status"]=="REVIEW"
    assert len(report["levels"])==5
    a,b=report["levels"][-2:]
    assert b["common_rel_L2_vs_previous"]<.05
    assert b["roi_volume_weighted_centroid_p99_MPa_relative_change"]<.01
    assert b["roi_gauss_peak_MPa_relative_change"]>.1
    assert b["roi_element_node_peak_MPa_relative_change"]>.1
    for k,row in enumerate(report["levels"][2:]):
        field=load_local_fixture_refinement(k)
        assert len(field["tets"])==row["tets"]
        assert np.array_equal(field["parameters"],load_case("manufacturing_fixture",4)["parameters"])
        assert row["force_balance_relative"]<1e-8 and row["p2_min_J"]>0
    with pytest.raises(ValueError):load_local_fixture_refinement(3)
    with pytest.raises(ValueError):load_local_fixture_refinement(True)

def test_rounded_fixture_separate_cad_and_no_peak_approval():
    from pinneapple_hub.zoo.civil_industrial_geometry import rounded_top_fixture_report,load_rounded_top_fixture,rounded_top_step_path
    report=rounded_top_fixture_report()
    assert report["status"]=="REVIEW" and report["original_locked_case_preserved"]
    assert report["common_rel_L2"]<.05 and report["relative_change"]["element_node_peak_MPa"]>.1
    for i,row in enumerate(report["levels"]):
        a=load_rounded_top_fixture(i);step=rounded_top_step_path(i)
        assert np.isfinite(a["vm"]).all() and len(a["tets"])==row["tetrahedra"]
        assert "SI_UNIT(.MILLI.,.METRE.)" in step.read_text()
        assert row["min_p2_J"]>0 and row["force_balance"]<1e-8
        assert step.read_bytes()!=step_path("manufacturing_fixture",4).read_bytes()
    with pytest.raises(ValueError):rounded_top_step_path(2)
