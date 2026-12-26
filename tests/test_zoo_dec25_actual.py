"""Replay public immutable December 25 research entries."""
import io
import json

import numpy as np
import pytest

import pinneapple as pp

CFD="campaign_civil_heated_pipe_corrected_cfd_data"
STRUCT="campaign_civil_structural_six_native_cases_data"
HST="hst_wfc3_stis_real_observations"

@pytest.mark.parametrize("name,split,count,verdict",[
 (CFD,"train",5,"REJECT"),(STRUCT,"test",1,"REJECT"),
 ("campaign_native_civil_wall_channel_fv_data","reference",10,"NOT_RUN"),
 ("campaign_native_regional_tet_elasticity_data","reference",3,"REVIEW"),
 ("campaign_astro_plummer_equilibrium_data","reference",5,"NOT_RUN"),
 ("campaign_experimental_lab_flume_celerity_data","reference",12,"NOT_RUN"),
 ("campaign_experimental_cantilever_dic_data","reference",15,"NOT_RUN"),
 (HST,"reference",1024,"NOT_RUN"),
])
def test_dataset(name,split,count,verdict):
    assert pp.datasets.load(name,split,offline=True).n_rows==count
    report=json.loads(pp.datasets.evidence_member(name,"campaign/report.json",offline=True))
    assert report["status"]==verdict and report["no_production_approval"]


def test_actual_cfd_replay():
    model=pp.zoo.load("campaign_civil_heated_pipe_scalar_mlp",offline=True)
    assert model.card.trust_decision=="REJECT"
    report=json.loads(pp.datasets.evidence_member(CFD,"verified_campaign/veriphysics.json",offline=True))
    for split in ("test","shift"):
        data=pp.datasets.load(CFD,split,offline=True)
        pred=model.predict({k:data[k] for k in model.input_names},allow_extrapolation=True)
        np.testing.assert_allclose(np.column_stack([pred[k] for k in model.output_names]),report["predictions"][split]["predicted"],rtol=3e-6,atol=1e-8)
    with pytest.raises(ValueError,match="Outside"):
        model.predict([[100,60,110,90,2]])


def test_actual_structural_replay():
    model=pp.zoo.load("campaign_civil_structural_pod_ridge_smoke",offline=True)
    assert model.card.trust_decision=="REJECT"
    with np.load(io.BytesIO(pp.datasets.evidence_member(STRUCT,"locked_2.npz",offline=True)),allow_pickle=False) as a:
        with pytest.raises(ValueError,match="Outside"):
            model.predict(a["design"])
        result=model.predict(a["design"],allow_extrapolation=True)
        assert set(result)=={"displacement","ood"}
        np.testing.assert_allclose(result["displacement"][0],a["grid_prediction"],rtol=0,atol=5.6e-12)


def test_actual_hst_replay():
    m=pp.zoo.load("hst_stis_grw70_empirical_continuum_v1",offline=True)
    assert m.card.trust_decision=="REVIEW"
    np.testing.assert_allclose(m.evaluate_splits(offline=True)["heldout/relative_l2"],0.021968477397054046,rtol=1e-12)
    r=m.predict([[1500]])
    assert r["flux_uncertainty"][0]>0
    with pytest.raises(ValueError,match="Outside"):
        m.predict([[1800]])


def test_experimental_measurements():
    fl=pp.datasets.load("campaign_experimental_lab_flume_celerity_data","reference",offline=True)
    mask=fl["headline_interior"]
    assert int(mask.sum())==6
    relative=np.linalg.norm((fl["native_finest_celerity_m_s"]-fl["experimental_celerity_m_s"])[mask])/np.linalg.norm(fl["experimental_celerity_m_s"][mask])
    assert 0.132 <relative<0.134
    f=pp.datasets.load("campaign_experimental_cantilever_dic_data","reference",offline=True)
    assert len(np.unique(f["material"]))==3 and f.n_rows==15
    np.testing.assert_allclose(np.mean(abs(f["relative_error_pct"][-3:])),5.25036295978461,rtol=1e-6)

@pytest.mark.parametrize("name",["archived_civil_heated_pipe_cad","archived_civil_structural_six_meshes","archived_native_wall_channel_meshes","archived_native_regional_tet_meshes","archived_experimental_cantilever_fem_meshes"])
def test_geometry(name,tmp_path,monkeypatch):
    monkeypatch.setenv("PINNEAPPLE_GEOMETRY_CACHE",str(tmp_path))
    info=pp.geometries.info(name)
    for fmt,member in info["files"].items():
        p=pp.geometries.load(name,format=fmt,allow_download=False)
        assert p.read_bytes()==pp.datasets.evidence_member(info["dataset"],member,offline=True)
