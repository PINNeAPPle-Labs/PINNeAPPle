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
