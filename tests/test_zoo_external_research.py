"""Regression tests of exact external pretrained research checkpoints."""
import hashlib
import io
import json
import zipfile

import numpy as np
import pytest

import pinneapple as pp
from pinneapple_hub.zoo import _artifacts as art


@pytest.mark.parametrize("name,decision",[
    ("external_torch_poisson_pinn","REVIEW"),
    ("external_jax_poisson_pinn","REVIEW"),
    ("external_torch_poisson_deeponet","REJECT"),
])
def test_original_checkpoint_and_locked_prediction(name,decision):
    m=pp.zoo.load(name,offline=True)
    dataset=m.card.data_lineage["dataset"]
    spec=art.entry("models",name)
    assert spec["tier"]=="experimental" and spec["production_approved"] is False
    weights="weights.npz" if spec["weights_format"]=="npz" else "weights.pt"
    assert hashlib.sha256(art.fetch("models",name,weights,offline=True).read_bytes()).hexdigest()==m.card.data_lineage["original_checkpoint_sha256"]
    d=pp.datasets.load(dataset,split="locked",offline=True)
    if "deeponet" in name:
        pred=m.predict_grid(d["sensors"],d["x_eval"][0])
        with zipfile.ZipFile(art.fetch("datasets",dataset,"evidence.zip",offline=True)) as z:
            with np.load(io.BytesIO(z.read("artifacts/locked_predictions.npz")),allow_pickle=False) as source:
                np.testing.assert_allclose(pred,source["trained"],atol=1e-12,rtol=1e-10)
    else:
        np.testing.assert_allclose(m.predict(x=d["x"])["u"],d["prediction"],atol=1e-12,rtol=1e-10)
    actual=pp.zoo.evaluate(m,offline=True)
    assert actual["matches_card"]
    assert actual["max_rel_diff_vs_card"] < 1e-6
    assert pp.zoo.validate(m,offline=True).decisao==decision
    assert m.card.trust_decision==decision
    assert m.card.validate()==[]

@pytest.mark.parametrize("name",["external_torch_poisson_pinn","external_jax_poisson_pinn","external_torch_poisson_deeponet"])
def test_source_archive_and_split_integrity(name):
    m=pp.zoo.load(name,offline=True)
    ds=m.card.data_lineage["dataset"]
    data=pp.datasets.load(ds,offline=True)
    e=json.loads(art.fetch("datasets",ds,"evidence.json",offline=True).read_text())
    with zipfile.ZipFile(art.fetch("datasets",ds,"evidence.zip",offline=True)) as z:
        for member,want in e["original_member_sha256"].items():
            if member not in e["omitted_from_evidence_zip"]:
                assert hashlib.sha256(z.read(member)).hexdigest()==want
    if "deeponet" in name:
        coeffs=[tuple(row) for s in data.values() for row in s["coeff"]]
        assert len(coeffs)==len(set(coeffs))==280
        assert {k:v.n_rows for k,v in data.items()}=={"train":160,"validation":32,"calibration":40,"locked":48}
    else:
        assert not set(data["collocation"]["x"]) & set(data["locked"]["x"])
        assert not set(data["calibration"]["x"]) & set(data["uq_test"]["x"])

@pytest.mark.parametrize('name,digest,metric,expected',[
    ('cad_channel_archived_pinn','ef29364605f0a8a2b9bba5569698046506d097d55dfb0a2bef8e9fb890546435','locked/max_abs_error',1.057920490099562e-8),
    ('cad_channel_archived_operator','34f5e09a255b6257e19339472cb771dbd9cec6209b5639b5c41dfef1842cf75c','locked/relative_l2',7.102963118403863e-9),
])
def test_original_cad_channel_numeric_checkpoint(name,digest,metric,expected):
    model=pp.zoo.load(name,offline=True)
    assert hashlib.sha256(art.fetch('models',name,'weights.npz',offline=True).read_bytes()).hexdigest()==digest
    result=pp.zoo.evaluate(model,offline=True)
    assert result['matches_card'] and result['metrics'][metric]==pytest.approx(expected,rel=1e-6,abs=0)
    assert pp.zoo.validate(model,offline=True).decisao=='REVIEW'
    assert model.card.trust_decision=='REVIEW'
    assert model.card.validate()==[]
    assert model.card.data_lineage['original_study_admitted'] is True


def test_original_double_well_forecast_and_causal_calibration():
    name = "campaign_double_well_forecast"
    model = pp.zoo.load(name, offline=True)
    ds = model.card.data_lineage["dataset"]
    assert model.card.trust_decision == "REJECT"
    problems = model.card.validate()
    assert len(problems) == 1 and "publication is blocked" in problems[0]
    assert pp.zoo.validate(model, offline=True).decisao == "REJECT"
    assert hashlib.sha256(art.fetch("models", name, "weights.pt", offline=True).read_bytes()).hexdigest() == model.card.data_lineage["original_checkpoint_sha256"]
    raw = pp.datasets.evidence_member(ds, "data.npz", offline=True)
    assert hashlib.sha256(raw).hexdigest() == model.card.data_lineage["original_data_sha256"]
    with np.load(io.BytesIO(raw), allow_pickle=False) as native:
        obs = native["obs"]
        assert native["state"].shape == obs.shape == (20, 512)
        for role, groups, count in (("train", range(12), 2124), ("dev", range(12, 16), 708),
                                    ("locked", range(16, 20), 708)):
            data = pp.datasets.load(ds, role, offline=True)
            x, y = data.xy(model.input_names, model.output_names)
            assert x.shape == (count, 32) and y.shape == (count, 8)
            assert set(data["trajectory_id"]) == set(groups)
            g, t = int(data["trajectory_id"][0]), int(data["origin_index"][0])
            np.testing.assert_array_equal(x[0], obs[g, t-31:t+1])
            np.testing.assert_array_equal(y[0], obs[g, t+np.array([1,2,4,8,16,32,64,128])])
            assert pp.zoo.evaluate(model, split=role, offline=True)["max_rel_diff_vs_card"] < 1e-6
        interval = model.interval(x[:2])
        assert all(v.shape == (2, 2) and np.all(v[:, 0] <= v[:, 1]) for v in interval.values())
    assert not art.entry("models", name)["production_approved"]


@pytest.mark.parametrize("name,shape,counts,metric_count", [
    ("campaign_lorenz63_forecast", (20,601,3), (9972,3324,3324), 75),
    ("campaign_lorenz96_forecast", (20,512,40), (2652,884,884), 14),
])
def test_original_lorenz_forecast_checkpoint_and_split(name, shape, counts, metric_count):
    m = pp.zoo.load(name, offline=True)
    ds = m.card.data_lineage["dataset"]
    assert pp.zoo.validate(m, offline=True).decisao == "REJECT"
    r = pp.zoo.evaluate(m, offline=True)
    assert r["matches_card"] and r["max_rel_diff_vs_card"] < 1e-6 and len(r["metrics"]) == metric_count
    assert hashlib.sha256(art.fetch("models", name, "weights.pt", offline=True).read_bytes()).hexdigest() == m.card.data_lineage["original_checkpoint_sha256"]
    member = "trajectories.npz" if shape[2] == 3 else "data.npz"
    raw = pp.datasets.evidence_member(ds, member, offline=True)
    assert hashlib.sha256(raw).hexdigest() == m.card.data_lineage["original_data_sha256"]
    with np.load(io.BytesIO(raw), allow_pickle=False) as native:
        assert native["clean" if shape[2] == 3 else "state"].shape == shape
    for role, groups, count in zip(("train","dev","locked"), (range(12),range(12,16),range(16,20)), counts, strict=True):
        data = pp.datasets.load(ds, role, offline=True)
        assert data.n_rows == count and set(data["trajectory_id"]) == set(groups)
        x, _ = data.xy(m.input_names, m.output_names)
        assert all(a.shape == (2,2) for a in m.interval(x[:2]).values())
        if shape[2] == 40:
            assert pp.zoo.evaluate(m, split=role, offline=True)["matches_card"]


@pytest.mark.parametrize("name,verdict,shape,counts,metric_count", [
    ("campaign_mackey_glass_forecast", "REVIEW", (20,601,1), (10332,3444,3444), 45),
    ("campaign_ou_forecast", "REJECT", (20,512), (2700,900,900), 18),
    ("campaign_random_walk_forecast", "REJECT", (20,1201), (6924,2308,2308), 20),
])
def test_additional_forecast_exact_original_metrics(name, verdict, shape, counts, metric_count):
    m = pp.zoo.load(name, offline=True)
    ds = m.card.data_lineage["dataset"]
    assert m.card.trust_decision == pp.zoo.validate(m, offline=True).decisao == verdict
    result = pp.zoo.evaluate(m, offline=True)
    assert result["matches_card"] and result["max_rel_diff_vs_card"] < 1e-6
    assert len(result["metrics"]) == metric_count
    assert hashlib.sha256(art.fetch("models", name, "weights.pt", offline=True).read_bytes()).hexdigest() == m.card.data_lineage["original_checkpoint_sha256"]
    member = "data.npz" if "campaign_ou" in name else "trajectories.npz"
    raw = pp.datasets.evidence_member(ds, member, offline=True)
    assert hashlib.sha256(raw).hexdigest() == m.card.data_lineage["original_data_sha256"]
    with np.load(io.BytesIO(raw), allow_pickle=False) as native:
        assert native["clean" if "mackey" in name else "state"].shape == shape
    for role, groups, count in zip(("train","dev","locked"), (range(12),range(12,16),range(16,20)), counts, strict=True):
        data = pp.datasets.load(ds, role, offline=True)
        assert data.n_rows == count and set(data["trajectory_id"]) == set(groups)
        x,y = data.xy(m.input_names,m.output_names)
        assert all(a.shape == (2,2) for a in m.interval(x[:2]).values())
        if "campaign_ou" in name:
            assert pp.zoo.evaluate(m, split=role, offline=True)["matches_card"]
            assert m.known_law(x[:2]).shape == y[:2].shape
        if "random_walk" in name:
            assert all(a.shape == (2,2) for a in m.known_law_interval(x[:2]).values())


@pytest.mark.parametrize("name,counts,metric_count", [
    ("campaign_stochastic_oscillator_forecast", (2508,836,836), 21),
    ("campaign_sunspots_historical_forecast", (174,44,43), 28),
    ("campaign_fx_historical_forecast", (1985,599,599), 10),
])
def test_mathematical_and_historical_forecast_archives(name, counts, metric_count):
    m=pp.zoo.load(name,offline=True)
    ds=m.card.data_lineage["dataset"]
    assert pp.zoo.validate(m,offline=True).decisao=="REJECT"
    r=pp.zoo.evaluate(m,offline=True)
    assert r["matches_card"] and r["max_rel_diff_vs_card"] < 1e-6 and len(r["metrics"]) == metric_count
    assert hashlib.sha256(art.fetch("models",name,"weights.pt",offline=True).read_bytes()).hexdigest()==m.card.data_lineage["original_checkpoint_sha256"]
    raw=pp.datasets.evidence_member(ds,"dataset.npz" if "sunspots" in name else "data.npz",offline=True)
    assert hashlib.sha256(raw).hexdigest()==m.card.data_lineage["original_data_sha256"]
    for role,n in zip(("train","dev","locked"),counts,strict=True):
        a=pp.datasets.load(ds,role,offline=True)
        assert a.n_rows==n
        x,y=a.xy(m.input_names,m.output_names)
        if "oscillator" in name:
            assert m.known_law(x[:2],a["origin_index"][:2]).shape==y[:2].shape
        elif "sunspots" in name:
            lo,hi={"train":(1700,1889),"dev":(1890,1949),"locked":(1950,2008)}[role]
            assert a["origin_year"].min()-11>=lo and a["origin_year"].max()+5<=hi
        else:
            lo,hi={"train":("1999-01-01","2014-12-31"),"dev":("2015-01-01","2019-12-31"),"locked":("2020-01-01","2024-12-31")}[role]
            assert all(lo<=v<=hi for v in a["origin_date"])
        if "sunspots" not in name:
            assert pp.zoo.evaluate(m,split=role,offline=True)["matches_card"]


@pytest.mark.parametrize("name,counts,metric_count", [
    ("campaign_white_noise_forecast", (6924,2308,2308),35),
    ("campaign_aggregate_count_historical_forecast",(47,30,40),10),
])
def test_white_noise_and_aggregate_count_forecast(name,counts,metric_count):
    m=pp.zoo.load(name,offline=True)
    ds=m.card.data_lineage["dataset"]
    result=pp.zoo.evaluate(m,offline=True)
    assert result["matches_card"] and result["max_rel_diff_vs_card"] < 1e-6 and len(result["metrics"])==metric_count
    assert pp.zoo.validate(m,offline=True).decisao=="REJECT"
    assert hashlib.sha256(art.fetch("models",name,"weights.pt",offline=True).read_bytes()).hexdigest()==m.card.data_lineage["original_checkpoint_sha256"]
    raw=pp.datasets.evidence_member(ds,"data.npz" if "aggregate" in name else "trajectories.npz",offline=True)
    assert hashlib.sha256(raw).hexdigest()==m.card.data_lineage["original_data_sha256"]
    with np.load(io.BytesIO(raw),allow_pickle=False) as data:
        if "aggregate" in name:
            assert set(data.files)=={"dates","values","totals"} and len(data["dates"])==205
        else:
            assert data["state"].shape==(20,1201)
    for role,count in zip(("train","dev","locked"),counts,strict=True):
        d=pp.datasets.load(ds,role,offline=True)
        assert d.n_rows==count
        if "aggregate" in name:
            assert pp.zoo.evaluate(m,split=role,offline=True)["matches_card"]
        else:
            x,_=d.xy(m.input_names,m.output_names)
            assert all(v.shape==(2,2) for v in m.known_law_interval(x[:2]).values())


def test_historical_log_views_exact_original_aggregate():
    m=pp.zoo.load("campaign_historical_log_views_forecast",offline=True)
    ds=m.card.data_lineage["dataset"]
    r=pp.zoo.evaluate(m,offline=True)
    assert r["matches_card"] and r["max_rel_diff_vs_card"] < 1e-6 and len(r["metrics"])==35
    assert pp.zoo.validate(m,offline=True).decisao=="REJECT"
    raw=pp.datasets.evidence_member(ds,"data.npz",offline=True)
    with np.load(io.BytesIO(raw),allow_pickle=False) as data:
        assert set(data.files)=={"dates","summed_views","entries","values"} and len(data["dates"])==205
        np.testing.assert_array_equal(np.log10(data["summed_views"]),data["values"])
    assert hashlib.sha256(raw).hexdigest()==m.card.data_lineage["original_data_sha256"]
    for role,n in zip(("train","dev","locked"),(47,30,40),strict=True):
        assert pp.datasets.load(ds,role,offline=True).n_rows==n


def test_abstract_inference_is_dataset_only_and_exact():
    name="campaign_abstract_exponential_inference_data"
    assert name not in pp.zoo.list()
    assert pp.datasets.split_files(name)==["data.npz"]
    assert pp.datasets.info(name).splits["locked"]["n"]==4
    for role,groups in (("train",range(12)),("dev",range(12,16)),("locked",range(16,20))):
        d=pp.datasets.load(name,role,offline=True)
        assert set(d["configuration_id"])==set(groups)
        assert d["observed_response"].shape==(len(groups),4,5)
    f=pp.datasets.artifact(name,"inference.npz",offline=True)
    assert hashlib.sha256(f.read_bytes()).hexdigest()=="3469dc84562075e118e61f757fb44c650f8273083f9a8ec33e29c2d2e6b15f1c"
    raw=pp.datasets.evidence_member(name,"data.npz",offline=True)
    assert hashlib.sha256(raw).hexdigest()=="9a557b9d22f6c4a16ccd190b80b4d3e65f90dbaaf3fe496e6e3d473b5108b7e4"
    with np.load(f,allow_pickle=False) as posterior,np.load(io.BytesIO(raw),allow_pickle=False) as native:
        err=posterior["2_coordinate_prediction"][native["locked"]]-native["observed"][native["locked"],2:]
        report=json.loads(pp.datasets.evidence_member(name,"report.json",offline=True))
        assert np.sqrt(np.mean(err**2))==pytest.approx(report["metrics"]["2_coordinate"]["locked"]["prediction_rmse"])
        assert report["decision"]=="REVIEW"


@pytest.mark.parametrize("name,artifact,raw_name,inf_sha,data_sha,verdict",[
    ("campaign_cooling_ratio_inference_data","posterior.npz","source.npz",
     "49bc212c63d619acc475f55f9722c854200f2c00170733cd6cdf17f9a1cb35e0",
     "2e3e0867420ea1625464711ddcf0c9d0cb2d3484f90dc42824992f9af8c3d5fd","REJECT"),
    ("campaign_civil_fin_inverse_data","inference.npz","data.npz",
     "5939f2bf3a65e7540eeb8de5ae6131e7d05ac682493a3bd46f733619530133be",
     "e572dba0e1f80627122b3312bf21c4b9a7fec5ae6911eecbd76d25fd840ef9a0","REVIEW"),
])
def test_civil_inverse_dataset_and_actual_posterior(name,artifact,raw_name,inf_sha,data_sha,verdict):
    assert name not in pp.zoo.list()
    assert pp.datasets.split_files(name)==["data.npz"]
    for role,groups in (("train",range(12)),("dev",range(12,16)),("locked",range(16,20))):
        d=pp.datasets.load(name,role,offline=True)
        assert set(d["configuration_id"])==set(groups)
        if "fin" in name:
            assert d["nodes_m"].shape==(len(groups),257)
            assert d["connectivity"].shape==(len(groups),256,2)
            assert d["temperature_field_C"].shape==(len(groups),257)
    f=pp.datasets.artifact(name,artifact,offline=True)
    raw=pp.datasets.evidence_member(name,raw_name,offline=True)
    assert hashlib.sha256(f.read_bytes()).hexdigest()==inf_sha and hashlib.sha256(raw).hexdigest()==data_sha
    report=json.loads(pp.datasets.evidence_member(name,"report.json",offline=True))
    assert report.get("status",report.get("decision"))==verdict
    with np.load(f,allow_pickle=False) as inf,np.load(io.BytesIO(raw),allow_pickle=False) as source:
        if "fin" in name:
            np.testing.assert_array_equal(source["nodes_m"],source["geometry"][:,1,None]*source["coordinate"])
            assert inf["hk_flux_pred"].shape==(20,6)
        else:
            assert inf["forecast"].shape==(20,2048,8)
            err=abs(source["observed"][16:,31:]-inf["center_pred"][16:])
            assert np.mean(err<=inf["calibrated_width"][16:])==.9375


@pytest.mark.parametrize("name,posterior,raw_name,inf_sha,data_sha", [
    ("campaign_civil_plate_inverse_data","posterior.npz","source.npz","d7b229d38f78e3bfc92098e7d9e65fbca37ef99d7da4d45b08b63ba8ea77a65c","ff98c46d13501013453ee473e17f45dc409ab73c7c451617822e987face91e18"),
    ("campaign_civil_rod_inverse_data","inference.npz","data.npz","a89f9cbccf0d88c9c48ac1afaacabb2847e5c94b9c685b12fb26fe680bd4d7d5","93e340a57e09e1f9b4030ada7d3e0621dd98ee2190695dbca5e732e6de558d16"),
])
def test_plate_and_rod_native_geometry_inference(name,posterior,raw_name,inf_sha,data_sha):
    assert name not in pp.zoo.list()
    assert pp.datasets.split_files(name)==["data.npz"]
    for role,groups in (("train",range(12)),("dev",range(12,16)),("locked",range(16,20))):
        d=pp.datasets.load(name,role,offline=True)
        assert set(d["configuration_id"])==set(groups)
        if "plate" in name:
            assert d["spectral_truth_field_C"].shape==(len(groups),60,96)
            assert d["sensor_xy_m"].shape==(len(groups),12,2)
            assert d["field_x_centers_m"].shape==(len(groups),96)
        else:
            assert d["nodes_m"].shape==(len(groups),257)
            assert d["connectivity"].shape==(len(groups),256,2)
            assert d["h_field_field"].shape==(len(groups),257)
            assert d["base_bc_field"].shape==(len(groups),257)
    path=pp.datasets.artifact(name,posterior,offline=True)
    raw=pp.datasets.evidence_member(name,raw_name,offline=True)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==inf_sha
    assert hashlib.sha256(raw).hexdigest()==data_sha
    report=json.loads(pp.datasets.evidence_member(name,"report.json",offline=True))
    assert report.get("status",report.get("decision"))=="REVIEW"

def test_original_symbolic_heat_exact():
    n="campaign_symbolic_heat_grouped"
    m=pp.zoo.load(n,offline=True)
    d=n+"_data"
    assert hashlib.sha256(pp.datasets.evidence_member(d,"data.npz",offline=True)).hexdigest()=="65ed846c698ede5de9791d747c5af3c13ed35ec2deb3973c82692f6722fcaa94"
    for role,ids in (("train",range(12)),("dev",range(12,16)),("locked",range(16,20))):
        s=pp.datasets.load(d,role,offline=True)
        assert set(s["group"])==set(ids)
        assert s["native_u"].shape==(len(ids),41,33,33)
    r=pp.zoo.evaluate(m,offline=True)
    assert r["matches_card"]
    assert len(r["metrics"])==36
    assert r["metrics"]["locked/group18_symbolic_residual_relative"]>.05
    assert r["metrics"]["locked/group19_independent_discrete_residual_relative"]>.05
    assert pp.zoo.validate(m,offline=True).decisao=="REJECT"

@pytest.mark.parametrize("name,sha",[
 ("campaign_abstract_ellipse_quadrature_data","d68ddd7cf836b3406d273058f38696cbeb634b7daab48b32279758699e4164a1"),
 ("campaign_abstract_box_divergence_data","1264a54bac664df248ebcd9a42f7b1f72ed50e03ed9aaa076536d8b6d0d6b455")])
def test_original_abstract_quadrature_data(name,sha):
    assert name not in pp.zoo.list()
    d=pp.datasets.load(name,"reference",offline=True)
    assert d.n_rows==20 and d["levels"].shape==(20,4)
    assert hashlib.sha256(pp.datasets.evidence_member(name,"quadrature.npz",offline=True)).hexdigest()==sha
    r=json.loads(pp.datasets.evidence_member(name,"report.json",offline=True))
    assert r["decision"]=="REVIEW"
    if "ellipse" in name:
        assert d["vertices_128"].shape==(20,128,2)
        assert np.max(d["green_error"])<1e-11
        assert np.max(d["orientation_error"])<1e-11
        np.testing.assert_allclose(np.log2(d["relative_error"][:,:-1]/d["relative_error"][:,1:]).min(),r["min_observed_order"])
    else:
        assert d["bounds"].shape==(20,2,3)
        for k,v in r["metrics"].items():
            e=d[k]
            np.testing.assert_allclose(e.mean(0),v["mean"])
            np.testing.assert_allclose(e.max(0),v["max"])
            np.testing.assert_allclose(np.log2(e[:,:-1]/e[:,1:]).min(),v["min_order"])

def test_original_civil_converter_pointwise():
    n="campaign_civil_converter_lining_pointwise";d=n+"_data"
    model=pp.zoo.load(n,offline=True)
    r=pp.zoo.evaluate(model,offline=True)
    assert r["matches_card"] and len(r["metrics"])==51
    assert r["metrics"]["locked/surrogate_max_energy_residual"]>.02
    assert pp.zoo.validate(model,offline=True).decisao=="REJECT"
    for role,ids in (("train",range(12)),("dev",range(12,16)),("locked",range(16,20))):
        s=pp.datasets.load(d,role,offline=True)
        assert set(s["configuration_id"])==set(ids)
        assert s.n_rows==3060*len(ids)
    hashes=json.loads(pp.datasets.evidence_member(d,"hashes.json",offline=True))
    assert len(hashes)==20
    for name,digest in hashes.items():
        raw=pp.datasets.evidence_member(d,name,offline=True)
        assert hashlib.sha256(raw).hexdigest()==digest
        with np.load(io.BytesIO(raw),allow_pickle=False) as f:
            assert f["vertices"].shape==(12240,3)
            assert f["faces"].shape==(6120,3)
            assert f["temperature"].shape==(3060,12)
    failure=json.loads(pp.datasets.evidence_member(d,"failure_provenance.json",offline=True))
    assert hashlib.sha256(pp.datasets.evidence_member(d,"failed_train06.npz",offline=True)).hexdigest()==failure["original_member_hashes"]["failed_train06.npz"]

@pytest.mark.parametrize("n,cells,depth,vertices,faces,metrics,hashfile",[
 ("campaign_civil_ladle_lining_coupled",672,9,2664,1320,23,"native_hashes.json"),
 ("campaign_civil_rh_lining_pointwise",1464,12,5856,2928,51,"hashes.json")])
def test_original_additional_civil_lining(n,cells,depth,vertices,faces,metrics,hashfile):
    d=n+"_data";m=pp.zoo.load(n,offline=True)
    r=pp.zoo.evaluate(m,offline=True)
    assert r["matches_card"] and len(r["metrics"])==metrics
    assert pp.zoo.validate(m,offline=True).decisao=="REJECT"
    for role,ids in (("train",range(12)),("dev",range(12,16)),("locked",range(16,20))):
        s=pp.datasets.load(d,role,offline=True)
        assert set(s["configuration_id"])==set(ids) and s.n_rows==len(ids)*cells
    hashes=json.loads(pp.datasets.evidence_member(d,hashfile,offline=True))
    assert len(hashes)==20
    for name,digest in hashes.items():
        raw=pp.datasets.evidence_member(d,name,offline=True)
        assert hashlib.sha256(raw).hexdigest()==digest
        with np.load(io.BytesIO(raw),allow_pickle=False) as f:
            assert f["vertices"].shape==(vertices,3)
            assert f["faces"].shape==(faces,3)
            assert f["temperature"].shape==(cells,depth)
            if "ladle" in n:assert f["edges"].shape==(1320,2)

@pytest.mark.parametrize("n,cells,vertices,faces,metrics,hashfile",[
 ("campaign_civil_stepped_shaft_lining",816,3240,1608,23,"native_hashes.json"),
 ("campaign_civil_steel_ladle_lining_pointwise",1944,7776,3852,51,"hashes.json")])
def test_original_final_civil_lining(n,cells,vertices,faces,metrics,hashfile):
    d=n+"_data";m=pp.zoo.load(n,offline=True)
    r=pp.zoo.evaluate(m,offline=True)
    assert r["matches_card"] and len(r["metrics"])==metrics
    assert pp.zoo.validate(m,offline=True).decisao=="REJECT"
    for role,ids in (("train",range(12)),("dev",range(12,16)),("locked",range(16,20))):
        s=pp.datasets.load(d,role,offline=True)
        assert set(s["configuration_id"])==set(ids) and s.n_rows==len(ids)*cells
    hashes=json.loads(pp.datasets.evidence_member(d,hashfile,offline=True))
    assert len(hashes)==20
    for name,digest in hashes.items():
        raw=pp.datasets.evidence_member(d,name,offline=True)
        assert hashlib.sha256(raw).hexdigest()==digest
        with np.load(io.BytesIO(raw),allow_pickle=False) as f:
            assert f["vertices"].shape==(vertices,3)
            assert f["faces"].shape==(faces,3)
            assert f["temperature"].shape==(cells,12)
            if "stepped" in n:
                assert f["edges"].shape==(1608,2) and f["profile"].shape==(6,2)
            else:
                assert f["face_cell"].shape==(3852,) and f["face_cell"].max()<cells
                tri=f["vertices"][f["faces"]]
                assert np.all(np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)>0)

def test_adjunct_abstract_unilateral():
    n="campaign_abstract_unilateral_variation";m=pp.zoo.load(n,offline=True)
    r=pp.zoo.evaluate(m,offline=True)
    assert r["matches_card"] and len(r["metrics"])==7 and r["metrics"]["locked/minimum_slack"]<0
    assert pp.zoo.validate(m,offline=True).decisao=="REJECT"
    assert hashlib.sha256(pp.datasets.evidence_member(n+"_data","dataset.npz",offline=True)).hexdigest()=="01ef8ea2f7855bc2cda59cac641e6ac04fed1b68e175a1be87e105efe229875e"

def test_adjunct_civil_planar_coupon():
    n="campaign_civil_planar_coupon_contact";d=n+"_data";m=pp.zoo.load(n,offline=True)
    r=pp.zoo.evaluate(m,offline=True)
    assert r["matches_card"] and len(r["metrics"])==16
    assert pp.zoo.validate(m,offline=True).decisao=="REJECT"
    assert r["metrics"]["locked/pressure_over_nominal_model"]>r["metrics"]["locked/pressure_over_nominal_baseline"]
    red=json.loads(pp.datasets.evidence_member(d,"native_redaction_manifest.json",offline=True))
    assert len(red["modified_members"])==24
    for path,meta in red["modified_members"].items():
        raw=pp.datasets.evidence_member(d,path,offline=True)
        assert hashlib.sha256(raw).hexdigest()==meta["distributed_sha256"]
        assert meta["original_sha256"]==red["original_member_hashes"][path]
        assert json.loads(raw)["solver"]["binary"]=="ccx"
    for role,ids in (("train",range(12)),("dev",range(12,16)),("locked",range(16,20))):
        s=pp.datasets.load(d,role,offline=True);assert s.n_rows==len(ids)*49 and s["coords_mm"].shape==(s.n_rows,3)

def test_adjunct_endpoint_weighted_quadrature():
    n="campaign_abstract_endpoint_weight_quadrature_data"
    assert n not in pp.zoo.list()
    d=pp.datasets.load(n,"reference",offline=True)
    assert d["estimates"].shape==(20,5,3) and np.max(d["errors"][:,1:,2])<1e-12
    assert hashlib.sha256(pp.datasets.evidence_member(n,"dataset.npz",offline=True)).hexdigest()=="f215bc0ac138f251527a0bf66a32b19302d6f0d20b5e33f944f629f266b84612"

@pytest.mark.parametrize("n,nodes",[
 ("campaign_civil_double_interface_contact",98),("campaign_civil_static_inclined_coupon_contact",49)])
def test_adjunct_additional_civil_coupon(n,nodes):
    d=n+"_data";m=pp.zoo.load(n,offline=True);r=pp.zoo.evaluate(m,offline=True)
    assert r["matches_card"] and len(r["metrics"])==16
    assert pp.zoo.validate(m,offline=True).decisao=="REJECT"
    assert r["metrics"]["locked/pressure_over_nominal_model"]>r["metrics"]["locked/pressure_over_nominal_baseline"]
    s=pp.datasets.load(d,"locked",offline=True);assert s.n_rows==4*nodes and s["coords_mm"].shape==(4*nodes,3)
    red=json.loads(pp.datasets.evidence_member(d,"native_redaction_manifest.json",offline=True))
    assert len(red["modified_members"])==24
    for path,meta in red["modified_members"].items():
        raw=pp.datasets.evidence_member(d,path,offline=True)
        assert hashlib.sha256(raw).hexdigest()==meta["distributed_sha256"]
        assert json.loads(raw)["solver"]["binary"]=="ccx"

def test_adjunct_reduced_passive_dye():
    n="campaign_civil_passive_dye_reference";m=pp.zoo.load(n,offline=True);r=pp.zoo.evaluate(m,offline=True)
    assert r["matches_card"] and len(r["metrics"])==5 and r["metrics"]["locked/mass"]>.001
    assert pp.zoo.validate(m,offline=True).decisao=="REJECT"
    d=n+"_data";raw=pp.datasets.evidence_member(d,"dataset.npz",offline=True)
    assert hashlib.sha256(raw).hexdigest()=="bb96f18af52c4b167b16898624fcb2c482a64deebe7e7e6bc2f4b083a223dd9e"
    with np.load(io.BytesIO(raw),allow_pickle=False) as a:
        assert a["field"].shape==a["no_stir"].shape==(20,32,32)

def test_adjunct_civil_laminar_elbow():
    n="campaign_civil_laminar_elbow"; d=n+"_data";m=pp.zoo.load(n,offline=True)
    r=pp.zoo.evaluate(m,offline=True)
    assert r["matches_card"] and len(r["metrics"])==14
    assert pp.zoo.validate(m,offline=True).decisao=="REJECT"
    assert r["metrics"]["locked/kinematic_pressure_over_straight_drop_model"]>r["metrics"]["locked/kinematic_pressure_over_straight_drop_baseline"]
    red=json.loads(pp.datasets.evidence_member(d,"native_redaction_manifest.json",offline=True))
    assert len(red["modified_members"])==75
    assert len(red["original_member_hashes"])==672
    for i in range(20):
        name=f"campaign/case_{i:02}/fields.npz";raw=pp.datasets.evidence_member(d,name,offline=True)
        assert hashlib.sha256(raw).hexdigest()==red["original_member_hashes"][name]
        with np.load(io.BytesIO(raw),allow_pickle=False) as a:
            assert a["centers_m"].shape==(3072,3) and a["U_m_s"].shape==(3072,3)
            assert a["p_kinematic"].shape==(3072,) and len(a["phi_m3_s"])>3072
    s=pp.datasets.load(d,"locked",offline=True);assert s.n_rows==192

def test_adjunct_legacy_laminar_pipe():
    n="campaign_civil_legacy_laminar_pipe_reference_data"
    assert n not in pp.zoo.list()
    d=pp.datasets.load(n,"reference",offline=True)
    assert d.n_rows==60300 and d["velocity_m_s"].shape==(60300,3)
    red=json.loads(pp.datasets.evidence_member(n,"native_redaction_manifest.json",offline=True))
    assert len(red["modified_members"])==9 and len(red["original_member_hashes"])==82
    raw=pp.datasets.evidence_member(n,"report.json",offline=True)
    assert hashlib.sha256(raw).hexdigest()=="1e4e424b6c8fcfe8158bb4ed55fb26ed799a337b28987f3a85e8c879ce3aa7dc"
    r=json.loads(raw);assert r["decision"]=="REVIEW" and r["original_default_analytic_screens_pass"]
    assert sum(g["passed"] is False for g in r["gates"])==3
    for i,sz in enumerate((4800,17100,38400)):
        p=f"campaign/tier{i}/fields.npz";b=pp.datasets.evidence_member(n,p,offline=True)
        assert hashlib.sha256(b).hexdigest()==red["original_member_hashes"][p]
        with np.load(io.BytesIO(b),allow_pickle=False) as f:
            assert f["centers"].shape==(sz,3) and f["U"].shape==(sz,3)
            assert len(f["phi"])>sz

def test_adjunct_civil_3d_plate():
    n="campaign_civil_3d_elastic_plate_coupon";d=n+"_data";m=pp.zoo.load(n,offline=True)
    r=pp.zoo.evaluate(m,offline=True);assert r["matches_card"] and len(r["metrics"])==13
    assert pp.zoo.validate(m,offline=True).decisao=="REJECT"
    meta=json.loads(pp.datasets.evidence_member(d,"native_derivative_manifest.json",offline=True))
    assert len(meta["derived_members"])==19 and len(meta["modified_members"])==19
    for path,info in meta["derived_members"].items():
        b=pp.datasets.evidence_member(d,path,offline=True)
        assert hashlib.sha256(b).hexdigest()==info["distributed_sha256"]
        with np.load(io.BytesIO(b),allow_pickle=False) as m:
            assert m["connectivity"].shape[1]==10 and m["query_stress_Pa"].shape==(512,6)
    for k in ("case_13","mesh_2"):
        path=f"campaign/{k}/fields.npz";b=pp.datasets.evidence_member(d,path,offline=True)
        assert hashlib.sha256(b).hexdigest()==meta["original_member_hashes"][path]

def test_adjunct_civil_fillet_shelf_native():
    n="campaign_civil_fillet_shelf_native_reference_data";assert n not in pp.zoo.list()
    d=pp.datasets.load(n,"reference",offline=True);assert d.n_rows==4
    m=json.loads(pp.datasets.evidence_member(n,"native_archive_manifest.json",offline=True))
    for k in ("tier0","tier1","tier2","linearity"):
        path=f"campaign/{k}/fields.npz";b=pp.datasets.evidence_member(n,path,offline=True)
        assert hashlib.sha256(b).hexdigest()==m["original_member_hashes"][path]
        with np.load(io.BytesIO(b),allow_pickle=False) as a:
            assert a["elements"].shape[1]==10 and a["coords"].shape==a["displacement"].shape

def test_adjunct_civil_column_eigen():
    n="campaign_civil_column_eigen_reference_data";assert n not in pp.zoo.list()
    d=pp.datasets.load(n,"reference",offline=True);assert d.n_rows==16 and d["mode_factors"].shape==(16,2)
    b=pp.datasets.evidence_member(n,"dataset.json",offline=True)
    assert hashlib.sha256(b).hexdigest()=="a6946cfb4fd8e1ac2d4654acb28731f16325a0c28e53399f4a93264bfb632fb2"
    a=pp.datasets.evidence_member(n,"campaign/mesh_2/fields.npz",offline=True)
    with np.load(io.BytesIO(a),allow_pickle=False) as f:
        assert f["modes"].shape==(2,1525,3) and f["reference_state"].shape==(1525,3)

def test_adjunct_legacy_fin_heat():
    n="campaign_civil_legacy_fin_heat_reference_data";assert n not in pp.zoo.list()
    d=pp.datasets.load(n,"reference",offline=True);assert d.n_rows==5466 and d["native_flux"].shape==(5466,3)
    report=json.loads(pp.datasets.evidence_member(n,"report.json",offline=True))
    assert report["decision"]=="REVIEW"
    for i in range(3):
        path=f"campaign/tier{i}/fields.npz";a=pp.datasets.evidence_member(n,path,offline=True)
        assert hashlib.sha256(a).hexdigest()==report["file_sha256"][f"tier{i}/fields.npz"]
        with np.load(io.BytesIO(a),allow_pickle=False) as f:
            assert f["native_flux"].shape==f["coords"].shape


def test_adjunct_civil_bonded_thermal_coupon():
    n = "campaign_civil_bonded_thermal_coupon"; d = n + "_data"
    m = pp.zoo.load(n, offline=True); r = pp.zoo.evaluate(m, offline=True)
    assert r["matches_card"] and len(r["metrics"]) == 14
    assert pp.zoo.validate(m, offline=True).decisao == "REJECT"
    assert pp.datasets.load(d, "train", offline=True).n_rows == 5000
    assert pp.datasets.load(d, "locked", offline=True).n_rows == 1500
    meta = json.loads(pp.datasets.evidence_member(d, "native_archive_manifest.json", offline=True))
    for i in range(16):
        path = f"campaign/case_{i:02d}/fields.npz"; b = pp.datasets.evidence_member(d, path, offline=True)
        assert hashlib.sha256(b).hexdigest() == meta["original_member_hashes"][path]
        with np.load(io.BytesIO(b), allow_pickle=False) as a:
            assert a["connectivity"].shape == (288, 8) and a["temperature_K"].shape == (500,)
            assert a["displacement_m"].shape == (500, 3)


def test_adjunct_conjugate_channel_reduced():
    n="campaign_civil_conjugate_channel_reference";d=n+"_data"
    m=pp.zoo.load(n,offline=True);r=pp.zoo.evaluate(m,offline=True)
    assert r["matches_card"] and len(r["metrics"])==9
    assert pp.zoo.validate(m,offline=True).decisao=="REJECT"
    assert pp.datasets.load(d,"train",offline=True).n_rows==768
    assert pp.datasets.load(d,"locked",offline=True).n_rows==256
    b=pp.datasets.evidence_member(d,"dataset.npz",offline=True)
    assert hashlib.sha256(b).hexdigest()=="92cd108205d422de0043356eaed6b31e12b3bf6bb74a0e778e4e9a316e3e9b04"
    with np.load(io.BytesIO(b),allow_pickle=False) as a:
        assert a["faces"].shape==(20,65) and a["native"].shape==(20,64,2)

def test_adjunct_inverse_heat_spectral_posterior():
    n="campaign_inverse_heat_spectral_data";assert n not in pp.zoo.list()
    assert {k:pp.datasets.load(n,k,offline=True).n_rows for k in ("train","dev","locked")}=={"train":12,"dev":4,"locked":5}
    path=pp.datasets.artifact(n,"inference.npz",offline=True)
    assert hashlib.sha256(path.read_bytes()).hexdigest()=="c8aa3c600d25c3c24eb59f2bc720606b7ff89a16e016acc0cb73b80b62cabbb4"
    with np.load(path,allow_pickle=False) as a:
        assert a["masses"].shape==(80,801)
        np.testing.assert_allclose(a["masses"].sum(1),1)
    r=json.loads(pp.datasets.evidence_member(n,"report.json",offline=True))
    assert r["decision"]=="REJECT" and r["dev_predictive_inflation"]>50000


def test_adjunct_paired_beam_reference():
    n="campaign_civil_paired_beam_reference_data";assert n not in pp.zoo.list()
    d=pp.datasets.load(n,"reference",offline=True)
    assert d.n_rows==16 and d["modal_frequencies_Hz"].shape==(16,4)
    b=pp.datasets.evidence_member(n,"dataset.json",offline=True)
    assert hashlib.sha256(b).hexdigest()=="cfd48da412127163b213c547f846bb142bbda9890c09e2ca3768e447f916abe9"
    meta=json.loads(pp.datasets.evidence_member(n,"native_archive_manifest.json",offline=True))
    for i in range(16):
        for mode in ("static","modal"):
            path=f"campaign/case_{i:02}_{mode}/fields.npz";b=pp.datasets.evidence_member(n,path,offline=True)
            assert hashlib.sha256(b).hexdigest()==meta["original_member_hashes"][path]
            with np.load(io.BytesIO(b),allow_pickle=False) as a:
                assert a["connectivity"].shape==(432,8)
                assert a["native_modes"].shape==(4,700,3) if mode=="modal" else a["native_u_m"].shape==(700,3)

def test_adjunct_simply_supported_reference():
    n="campaign_civil_simply_supported_reference_data";assert n not in pp.zoo.list()
    d=pp.datasets.load(n,"reference",offline=True)
    assert d.n_rows==3 and d["elements"].tolist()==[80,640,3840]
    r=json.loads(pp.datasets.evidence_member(n,"report.json",offline=True))
    assert r["decision"]=="REVIEW"
    for i in range(3):
        path=f"campaign/tier{i}/fields.npz";b=pp.datasets.evidence_member(n,path,offline=True)
        assert hashlib.sha256(b).hexdigest()==r["file_sha256"][f"tier{i}/fields.npz"]
        with np.load(io.BytesIO(b),allow_pickle=False) as a:
            assert a["native_displacement"].shape==a["coords"].shape


def test_adjunct_square_bar_reference():
    n="campaign_civil_square_bar_reference_data";assert n not in pp.zoo.list()
    d=pp.datasets.load(n,"reference",offline=True)
    assert d.n_rows==16 and np.all(d["elements"]==864)
    b=pp.datasets.evidence_member(n,"dataset.json",offline=True)
    assert hashlib.sha256(b).hexdigest()=="14f1b727dd929ecb4d6cacfc6aa95609d7994bed9490c02280cca28eb0ce98b3"
    meta=json.loads(pp.datasets.evidence_member(n,"native_archive_manifest.json",offline=True))
    for i in range(16):
        p=f"campaign/case_{i:02}/fields.npz";b=pp.datasets.evidence_member(n,p,offline=True)
        assert hashlib.sha256(b).hexdigest()==meta["original_member_hashes"][p]
        with np.load(io.BytesIO(b),allow_pickle=False) as a:
            assert a["connectivity"].shape==(864,8) and a["native_u_m"].shape==(1225,3)


def test_adjunct_civil_beam_pod_archive():
    n="campaign_civil_beam_pod_archive_data";assert n not in pp.zoo.list()
    assert {k:pp.datasets.load(n,k,offline=True).n_rows for k in ("train","dev","locked")}=={"train":12,"dev":4,"locked":4}
    p=pp.datasets.artifact(n,"rom.npz",offline=True)
    assert hashlib.sha256(p.read_bytes()).hexdigest()=="7777cf3425b84b9e6faf75333b31f428752727b47b63f39fff77fde0a7ccc1f3"
    with np.load(p,allow_pickle=False) as a:
        assert a["basis"].shape==(2604,4) and int(a["rank"])==4
        np.testing.assert_allclose(a["basis"].T@a["basis"],np.eye(4),atol=1e-12)
    raw=pp.datasets.evidence_member(n,"dataset.npz",offline=True)
    assert hashlib.sha256(raw).hexdigest()=="c17ac97de0c58d112e757d521b44afccfd2a67846ffd2ca025f9dcee22336fd3"
    r=json.loads(pp.datasets.evidence_member(n,"report.json",offline=True))
    assert r["decision"]=="REJECT" and r["locked_metrics"]["free_residual"]>14


def test_adjunct_civil_wake_rom_archive():
    n="campaign_civil_wake_rom_archive_data";assert n not in pp.zoo.list()
    assert {k:pp.datasets.load(n,k,offline=True).n_rows for k in ("train","dev","locked")}=={"train":6,"dev":2,"locked":2}
    p=pp.datasets.artifact(n,"rom.npz",offline=True)
    assert hashlib.sha256(p.read_bytes()).hexdigest()=="a1e0979bfe88477bd0c45290511f19447ea846ca97149e23a27d427a91e04479"
    with np.load(p,allow_pickle=False) as a:
        assert a["basis"].shape==(25596,16) and int(a["rank"])==16
    meta=json.loads(pp.datasets.evidence_member(n,"native_derivative_manifest.json",offline=True))
    assert len(meta["derived_members"])==15
    for i in (0,7,8,9):
        path=f"campaign/case_{i:02}/selected_snapshots.npz";b=pp.datasets.evidence_member(n,path,offline=True)
        assert hashlib.sha256(b).hexdigest()==meta["derived_members"][path]["distributed_sha256"]
        with np.load(io.BytesIO(b),allow_pickle=False) as a:
            assert a["mask"].shape==(144,60) and a["rho"].shape==((60 if i<6 else 13),144,60)
    r=json.loads(pp.datasets.evidence_member(n,"report.json",offline=True));assert r["status"]=="REJECT"


def test_adjunct_civil_roadcar_lbm_reference():
    n="campaign_civil_roadcar_lbm_reference_data";assert n not in pp.zoo.list()
    d=pp.datasets.load(n,"reference",offline=True)
    assert d.n_rows==3 and d["cells"].tolist()==[10560,34560,84000]
    r=json.loads(pp.datasets.evidence_member(n,"report.json",offline=True));assert r["decision"]=="REJECT"
    for tier,steps in ((16,200),(24,300),(32,400)):
        path=f"level{tier}/original_geometry.npz";b=pp.datasets.evidence_member(n,"campaign/"+path,offline=True)
        assert hashlib.sha256(b).hexdigest()==r["file_sha256"][path]
        with np.load(io.BytesIO(b),allow_pickle=False) as a:
            assert a["body_vertices"].shape==(22402,3) and a["body_faces"].shape==(44800,3)
        path=f"level{tier}/step_{steps}.npz";b=pp.datasets.evidence_member(n,"campaign/"+path,offline=True)
        assert hashlib.sha256(b).hexdigest()==r["file_sha256"][path]
        with np.load(io.BytesIO(b),allow_pickle=False) as a:
            assert a["rho"].shape==a["body_mask"].shape==a["q_normalized"].shape


def test_adjunct_analytical_kovasznay_reference():
    n="campaign_analytical_kovasznay_reference_data";assert n not in pp.zoo.list()
    d=pp.datasets.load(n,"reference",offline=True)
    assert d.n_rows==16 and d["u"].shape==(16,65,65)
    assert np.isnan(d["boundary_target"][:,:,2]).all()
    b=pp.datasets.evidence_member(n,"complete/case_20.npz",offline=True)
    assert hashlib.sha256(b).hexdigest()=="d5db3125ba2f9e90412ba72cbbf8c16ff0e28f08da921648944dd3737899b9c3"
    b=pp.datasets.evidence_member(n,"complete/report.json",offline=True)
    assert hashlib.sha256(b).hexdigest()=="17d405c6dbaa60f0fb180d9f8f8f2db8c84a76edc24fa70cd435a27fdcefa23e"


def test_adjunct_abstract_allen_cahn_contract():
    n="campaign_abstract_allen_cahn_contract_data";assert n not in pp.zoo.list()
    d=pp.datasets.load(n,"reference",offline=True);assert d.n_rows==20 and d["periodic"].sum()==10
    for name,shape in (("eps00_periodic",(51,512)),("eps00_dirichlet",(51,513))):
        b=pp.datasets.evidence_member(n,f"campaign/{name}.npz",offline=True)
        with np.load(io.BytesIO(b),allow_pickle=False) as a:assert a["reference"].shape==shape
    r=json.loads(pp.datasets.evidence_member(n,"report.json",offline=True));assert r["status"]=="REJECT"

def test_safe_particle_catalogue_contains_only_reconciled_processes():
    n="campaign_native_particle_methods_data"
    assert "campaign_native_educational_boris_data" not in pp.datasets.list()
    d=pp.datasets.load(n,offline=True);assert set(d)=={"water","beads"}
    b=pp.datasets.evidence_member(n,"results/process_snapshots.npz",offline=True)
    assert hashlib.sha256(b).hexdigest()=="d972098537a80b3142282d9cbd8c60bc793934928739fad33a97b07c2917483d"
    assert d["water"]["positions_m"].shape==(11,30,2) and d["beads"]["positions_m"].shape==(12,12,3)
