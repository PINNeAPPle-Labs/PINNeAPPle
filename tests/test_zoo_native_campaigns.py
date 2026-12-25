"""Regression tests through the public model and dataset APIs, using the original research checkpoints."""
import hashlib
import io
import json
import zipfile

import numpy as np
import pytest

pytest.importorskip("torch")

import pinneapple as pp
from pinneapple_hub.zoo import _artifacts, publish

CAMPAIGNS = {
    "campaign_abstract_bounded_weak_parameter_integral": ("8814561fdef0776594cffcc5c397d4f3a2a193cc42b49b7339b68bcd86f151fd", .12042870209763931, (14,2,4)),
    "campaign_academic_disk_radial": ("b6e84eea06c5de398dd798f7db6d5325fc9ec03968f0cd234e80ea1860a77075", .10855550694307549, (8,4,4)),
    "campaign_abstract_three_state_bilinear_exchange": ("f0dc2e723ee3918fc3ba5df62f8ce653f79fdd52afdcf0b27cae3fedc4179991", .18262669381611268, (14,2,4)),
    "campaign_academic_nfw_radial": ("74055e6ce34ae49a0beca94727bd388bc27425ef29519840fa528d57c58977b2", .5786422987737371, (8,4,4)),
    "campaign_abstract_two_compartment_transfer": ("5ece2d4d82b0fba2df78ef0efd3d6116df9ac7ec91d140580844f251f60d0a1b", .1748254423256417, (14,2,4)),
    "campaign_civil_plane_strain_hole": ("414e33b2d5f1871db43dcbc5ec5aa00ad6fe7317fd002544171a1b38b8d1d8dc", .3145752498970325, (8,4,4)),
    "campaign_fredholm_unit_exp": ("8f45bfbb8efe11f1dc85a6e2e4e2d55dc52243772c71abdea8a237afe602328d", .13180066971298635, (8,4,4)),
    "campaign_volterra_unit_exp": ("2c022247eeca158e1f4c519c9a4066d7a2c04aa6c0f8b61e4a05579d04a2f38a", .1261917220582955, (8,4,4)),
    "campaign_academic_lane_emden": ("420065b35a71a7081e2b3a2c1e65d3974da6fa5610341f9364dce9b19eed76cb", .3621705163024934, (8,4,4)),
    "campaign_steel_footbridge_frame": ("6d2539eae2639bb40bf04b898d11b63cbf4529b72a5ae34cb54ea678fd01697c", .14212892378515626, (14,2,4)),
    "campaign_iron_reduction_shaft": ("206d8b6fc70ed7928406583f0c53af42e0cebaab3f89a0a93bbb85084ef68743", .9842885286890958, (3,1,2)),
    "campaign_reservoir_history_match_fv": ("fd78fa40d632869edb0343e1226be7330b522355a848d935f7297716f0544a6a", .5108996866228018, (3,1,2)),
    "campaign_civil_water_distribution_eps": ("dca35a4efd6c9b56e162982b49d3f808f5b6d63c2310991510e22f002039eb27", .09593753903118064, (14,2,4)),
    "campaign_civil_phasefield_tensile_coupon": ("1ab326f284b0683c92e54dbbe583163ebb2015c910ef27e1932f1c3153586fbc", .17399886913116525, (14,2,4)),
}


@pytest.mark.parametrize("name", CAMPAIGNS)
def test_model_loaded_offline_and_card_reproduced(name):
    expected, l2, _counts = CAMPAIGNS[name]
    assert name in pp.zoo.list(tier="experimental") and name not in pp.zoo.list(tier="verified")
    assert _artifacts.sha256_file(_artifacts.fetch("models", name, "weights.pt", offline=True)) == expected
    card = pp.zoo.info(name, offline=True)
    assert card.trust_decision == "REJECT"
    assert card.validate() == []
    model = pp.zoo.load(name, offline=True)
    result = pp.zoo.evaluate(model, offline=True)
    assert result["matches_card"]
    assert result["metrics"]["locked/relative_l2"] == pytest.approx(l2, rel=1e-5)
    assert pp.zoo.validate(model, offline=True).decisao == "REJECT"
    ex = model.example()
    assert ex["outputs"] and ex["trust_decision"] == "REJECT"


@pytest.mark.parametrize("name", CAMPAIGNS)
def test_original_grouped_splits_and_native_array_integrity(name):
    ds = name + "_data"
    splits = pp.datasets.load(ds, offline=True)
    groups = [{int(g) for g in d["geometry_id"]} for d in splits.values()]
    assert {s:d.n_rows for s,d in splits.items()} == dict(zip(("train", "validation", "locked"), CAMPAIGNS[name][2], strict=True))
    assert not any(g & h for i,g in enumerate(groups) for h in groups[i+1:])
    assert not pp.datasets.info(ds).published
    assert "Hub not published" in pp.datasets.info(ds).to_markdown()
    idx = json.loads(pp.datasets.artifact(ds,"evidence.json",offline=True).read_text())
    original = {}
    for row in idx["members"]:
        with zipfile.ZipFile(pp.datasets.artifact(ds,row.get("archive","evidence.zip"),offline=True)) as z:
            raw = z.read(row["name"])
        assert hashlib.sha256(raw).hexdigest() == row["sha256"]
        assert len(raw) == row["size"]
        original[row["name"]] = raw
    nm = json.loads(original["native_manifest.json"])
    vp = json.loads(original["model/industrial_veriphysics.json"])
    assert hashlib.sha256(original["locked_veriphysics.json"]).hexdigest() == vp["sha256"]
    for split,data in splits.items():
        for label in data["label"]:
            label=str(label)
            got = pp.datasets.design(ds,label,split=split,offline=True)
            with np.load(io.BytesIO(original[f"dataset/designs/{label}.npz"]),allow_pickle=False) as orig:
                assert set(got)==set(orig.files)
                for key in got:
                    np.testing.assert_array_equal(got[key],orig[key])
            native = pp.datasets.native_case(ds,label,offline=True)
            assert native["geometry"] and native["native_fields"] and native["provenance"]
            for filename, row in nm["cases"][label]["files"].items():
                raw = pp.datasets.native_file(ds,label,filename,offline=True)
                assert hashlib.sha256(raw).hexdigest() == row["sha256"] and len(raw) == row["bytes"]
    assert any(k.endswith(".zip") for k in pp.datasets.artifacts(ds))
    assert all(i["name"] not in {name,ds} for i in publish.plan(need_files=False))


def test_actual_civil_connectivity_not_fabricated():
    d = pp.datasets.load("campaign_reservoir_history_match_fv_data", split="locked")
    label = str(d["label"][0])
    n = pp.datasets.native_case(d.name, label)
    assert n["geometry"]["hex_cells"].shape == (40, 8)
    assert n["geometry"]["vertices_m"].shape == (108, 3)
    assert b"\nv " in pp.datasets.native_file(d.name,label,"surface.obj") and b"\nf " in pp.datasets.native_file(d.name,label,"surface.obj")
    f = pp.datasets.load("campaign_steel_footbridge_frame_data",split="locked")
    g = pp.datasets.native_case(f.name,str(f["label"][0]))["geometry"]
    assert g["surface_triangles"].shape == (912,3)

def test_official_stage_plan_fails_closed_on_corrupt_bytes(tmp_path):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("publisher", Path(__file__).resolve().parents[1] /
                                                  "scripts/zoo/publish_campaign_stage.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    name = "campaign_fixture"
    root = tmp_path / "assets" / "models" / name
    root.mkdir(parents=True)
    path = root / "weights.pt"
    path.write_bytes(b"fixture")
    data = {"models":{name:{"research_only":True,"published":False,
                            "hf_repo":"PINNeAPPle-Labs/campaign-fixture","repo_type":"model",
                            "version":"0.1.0","revision":"v0.1.0","source_pr":"https://example.invalid",
                            "files":{"weights.pt":{"size":7,"sha256":hashlib.sha256(b"fixture").hexdigest()}}}},
            "datasets":{}}
    (tmp_path/"manifest.fragment.json").write_text(json.dumps(data))
    manifest, items = module.plan(tmp_path)
    assert items[0]["files"]["weights.pt"] == path
    assert not manifest["models"][name]["published"]
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        module.plan(tmp_path)


def test_pinned_raw_parts_atomic_integrity_and_allowlist(tmp_path, monkeypatch):
    from pinneapple_hub.zoo import _artifacts as art

    class Response(io.BytesIO):
        def __init__(self, url, payload):
            super().__init__(payload)
            self.url = url

        def geturl(self):
            return self.url

    base = "https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/" + "a"*40 + "/assets/datasets/campaign_fixture/"
    chunks = [b"native", b"-exact"]
    parts = [{"url":base+str(i),"size":len(c),"sha256":hashlib.sha256(c).hexdigest()}
             for i,c in enumerate(chunks)]
    spec = {"size":sum(map(len,chunks)),"sha256":hashlib.sha256(b"".join(chunks)).hexdigest()}
    monkeypatch.setattr(art,"_open_raw",lambda url:Response(url,chunks[int(url[-1])]))
    p = tmp_path / "data"
    art._download_source_parts(parts,spec,p)
    assert p.read_bytes() == b"native-exact"
    p.unlink()
    bad = [dict(parts[0],sha256="0"*64), parts[1]]
    with pytest.raises(art.ChecksumMismatchError):
        art._download_source_parts(bad,spec,p)
    assert not p.exists()
    with pytest.raises(art.ArtifactUnavailableError,match="immutable official"):
        art._download_source_parts([dict(parts[0],url="https://evil.invalid"),parts[1]],spec,p)


def test_legacy_native_files_and_explicit_redacted_provenance(tmp_path, monkeypatch):
    import pinneapple_hub.zoo.datasets as ds

    label = "original"
    prefix = f"native/{label}/"
    payload = io.BytesIO()
    np.savez(payload, field=np.array([1., 2.]))
    original = b'{"path":"/workspace/private/run"}'
    derived = b'{"path":"[RUNTIME_LOCATOR_REDACTED]"}'
    files = {"lpm_fields.npz": payload.getvalue(), "ccx/job.inp": b"*NODE\n1,0,0,0\n",
             "provenance.json.public.json": derived}
    arc = tmp_path / "evidence.zip"
    members = []
    with zipfile.ZipFile(arc, "w") as z:
        for n, raw in files.items():
            z.writestr(prefix+n, raw)
            members.append({"name": prefix+n, "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
    transform = {"original_name": prefix+"provenance.json", "original_sha256": hashlib.sha256(original).hexdigest(),
                 "derived_name": prefix+"provenance.json.public.json", "derived_sha256": hashlib.sha256(derived).hexdigest()}
    (tmp_path/"evidence.json").write_text(json.dumps({"members": members, "redaction_transformations": [transform]}))
    monkeypatch.setattr(ds, "artifact", lambda _name, filename, **kw: tmp_path/filename)
    c = ds.native_case("fixture", label, offline=True)
    assert c["missing_standardized_files"] == ["geometry.npz", "native_fields.npz"]
    assert c["provenance_redaction"] == transform and c["provenance"]["path"] == "[RUNTIME_LOCATOR_REDACTED]"
    np.testing.assert_array_equal(c["lpm_fields"]["field"], [1.,2.])
    assert ds.native_file("fixture",label,"ccx/job.inp",offline=True) == files["ccx/job.inp"]
    with pytest.raises(KeyError):
        ds.native_file("fixture",label,"provenance.json",offline=True)
    with pytest.raises(KeyError):
        ds.native_case("fixture","missing",offline=True)


def test_compact_native_evidence_preserves_alias_digest_and_explicit_omissions(tmp_path, monkeypatch):
    import pinneapple_hub.zoo.datasets as ds

    label = "original"
    prefix = f"native/{label}/"
    payload = io.BytesIO()
    np.savez(payload, hex_cells=np.array([[0,1,2,3,4,5,6,7]]))
    raw = payload.getvalue()
    prov = b'{"source":"original"}'
    omitted = {"name":prefix+"native_fields.npz","size":3000000,"sha256":"f"*64,
               "reason":"original staged privately; compact budget"}
    members = [
        {"name":"native/another/geometry.npz","sha256":hashlib.sha256(raw).hexdigest(),"size":len(raw)},
        {"name":prefix+"geometry.npz","stored_name":"native/another/geometry.npz",
         "sha256":hashlib.sha256(raw).hexdigest(),"size":len(raw)},
        {"name":prefix+"provenance.json","sha256":hashlib.sha256(prov).hexdigest(),"size":len(prov)}]
    q={"kind":"compact_original_evidence","original_member_count":4,"distributed_member_count":3,
       "private_staged_member_count":1,"full_original_evidence_available":False}
    with zipfile.ZipFile(tmp_path/"evidence.zip","w") as z:
        z.writestr("native/another/geometry.npz",raw)
        z.writestr(prefix+"provenance.json",prov)
    (tmp_path/"evidence.json").write_text(json.dumps({"members":members,"compact_distribution":q,
                                                      "compact_omitted_members":[omitted]}))
    monkeypatch.setattr(ds,"artifact",lambda _name,filename,**kw:tmp_path/filename)
    c=ds.native_case("fixture",label,offline=True)
    np.testing.assert_array_equal(c["geometry"]["hex_cells"],[[0,1,2,3,4,5,6,7]])
    assert c["native_evidence_scope"]["full_original_evidence_available"] is False
    assert c["omitted_native_files"]==[omitted] and c["missing_standardized_files"]==["native_fields.npz"]
    assert "native_fields" not in c
    with pytest.raises(KeyError):
        ds.native_file("fixture",label,"native_fields.npz",offline=True)


def test_geometry_first_compaction_prioritizes_all_native_geometry_and_provenance(monkeypatch):
    from pathlib import Path
    import importlib
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts/zoo'))
    compact = importlib.import_module('compact_campaign_stage')
    names = ['native/custom-0000000/ccx/job.inp', 'native/custom-0000000/geometry.npz',
             'native/custom-0000001/geometry.npz', 'native/custom-0000001/provenance.json',
             'native/custom-0000000/native_fields.npz', 'source_archive_provenance.json']
    ordered = sorted(names, key=lambda n: compact.priority_key(n, True))
    assert ordered[0] == 'source_archive_provenance.json'
    assert all(n.endswith('/geometry.npz') for n in ordered[1:3])
    assert ordered[3].endswith('/provenance.json')
    assert ordered[4].endswith('/native_fields.npz')
    assert ordered[5].endswith('/job.inp')


def test_axial_refined_hull_original_nonconvergence_visible():
    name = 'campaign_civil_full_ship_axial_refined'
    m = pp.zoo.info(name)
    assert m.data_lineage['mesh_converged'] is False
    assert m.data_lineage['split']['geometry_count'] == {'train': 5, 'validation': 1, 'locked': 2}
    assert m.data_lineage['mesh_sensitivity']['final_4_to_6_relative_changes']['max_displacement_m'] > 0.1
    assert m.trust_decision == 'REJECT'
    assert m.data_lineage['dataset'] != 'campaign_civil_full_ship_smoke_data'
    assert 'unconverged' in pp.datasets.info(m.data_lineage['dataset']).verification


def test_joint_peak_stress_nonconvergence_and_independent_numerical_scope():
    model = pp.zoo.info('campaign_civil_drill_joint_static')
    assert model.data_lineage['local_peak_stress_converged'] is False
    gate = model.data_lineage['mesh_sensitivity']['finest_changes']['peak_gauss_stress_pa']
    assert gate['relative_change'] > gate['limit'] and gate['pass'] is False
    assert model.data_lineage['native_comparator']['solver'] == '2.20'
    assert model.trust_decision == 'REJECT'
    info = pp.datasets.info(model.data_lineage['dataset'])
    assert 'not met' in info.verification
    assert info.splits['train']['n'] == 8 and info.splits['validation']['n'] == info.splits['locked']['n'] == 4


def test_profiled_coupon_recovery_preserves_failed_scope_and_distinct_new_dataset():
    m = pp.zoo.info('campaign_civil_profiled_plasticity')
    scope = m.data_lineage['recovery_scope']
    assert scope['initial_failed_case'] == 'custom-0000012'
    assert scope['retry_increments'] == [0.0125, 0.00625]
    assert scope['no_failed_label_admission'] and scope['final_native_cases'] == 16
    assert m.trust_decision == 'REJECT'
    assert m.data_lineage['dataset'] != 'campaign_elastoplastic_coupon_expanded_data'
    info = pp.datasets.info(m.data_lineage['dataset'])
    assert info.native_evidence_scope['kind'] == 'compact_original_evidence_direct'
    assert info.splits['train']['n'] + info.splits['validation']['n'] + info.splits['locked']['n'] == 16


def test_axisymmetric_countercurrent_reference_is_not_3d_or_legacy_alias():
    m = pp.zoo.info('campaign_countercurrent_axisymmetric_cht')
    assert m.data_lineage['measured_source_commit'] == '6d046893517b1c19e333e0100bb415820fec8b74'
    assert m.data_lineage['final_evidence_commit'] == 'a0725b8a87e0fd9f4d4c34a03d71603b46fec926'
    assert 'no 3D OpenFOAM result' in m.data_lineage['reference_dimension_scope']
    assert all(v['passed'] for v in m.data_lineage['mesh_time_sensitivity']['checks'].values())
    assert m.trust_decision == 'REJECT'
    assert m.data_lineage['dataset'] != 'campaign_exchanger_cht_expanded_data'
    assert 'no 3D OpenFOAM field result' in pp.datasets.info(m.data_lineage['dataset']).verification


def test_refractory_cold_face_nonconvergence_and_planar_control_scope():
    m = pp.zoo.info('campaign_civil_profiled_lining_thermal')
    assert m.data_lineage['cold_face_transient_converged'] is False
    values = m.data_lineage['mesh_time_sensitivity']['cold_heat_j']
    assert values['mesh3'] < values['mesh2']
    assert 'distinct planar transient furnace wall' in pp.datasets.info(m.data_lineage['dataset']).verification
    assert m.trust_decision == 'REJECT'
    assert m.data_lineage['dataset'] != 'campaign_furnace_wall_expanded_data'


def test_cornerpoint_native_opm_scope_and_water_saturation_gate(monkeypatch):
    from pathlib import Path
    import importlib
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts/zoo'))
    compact = importlib.import_module('compact_campaign_stage')
    assert compact.priority('native/custom-0000000/flow/RESERVOIR.EGRID') == 1
    assert compact.priority('native/custom-0000000/flow/RESERVOIR.DATA') == 1
    m = pp.zoo.info('campaign_cornerpoint_waterflood_balance')
    lineage = m.data_lineage
    assert lineage['local_saturation_converged'] is False
    assert lineage['locked_water_saturation_relative_l2'] > lineage['water_saturation_tolerance']
    assert lineage['initial_failed_PVDO_excluded'] is True
    assert lineage['dataset'] != 'campaign_oil_reservoir_expanded_data'
    assert m.trust_decision == 'REJECT'
