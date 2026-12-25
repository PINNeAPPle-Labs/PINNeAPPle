import io

import numpy as np
import pytest

import pinneapple as pp


@pytest.mark.parametrize("name,split,source,original,actual",[
 ("campaign_native_particle_methods_data","water","results/process_snapshots.npz","water","positions_m"),
 ("campaign_native_particle_methods_data","beads","results/process_snapshots.npz","beads","positions_m"),
 ("campaign_native_pic_flip_tank_data","tank","results/snapshots.npz","positions","positions"),
 ("campaign_native_geometry_variants_data","furnace_lining","geometry-verified-inputs/furnace_lining/geometry.npz","vertices_m","vertices_m"),
])
def test_original_nontrained_datasets(name,split,source,original,actual):
    d=pp.datasets.load(name,split=split,offline=True)
    with np.load(io.BytesIO(pp.datasets.evidence_member(name,source,offline=True)),allow_pickle=False) as z:
        np.testing.assert_array_equal(d[actual],z[original])
    assert name not in pp.zoo.list()
    assert "not independent" in pp.datasets.info(name).verification


def test_archived_geometry_load_exact_and_preserves_procedural_list(tmp_path,monkeypatch):
    monkeypatch.setenv("PINNEAPPLE_GEOMETRY_CACHE",str(tmp_path))
    archives=pp.geometries.archived_list()
    assert len(archives)>=44
    assert not set(archives)&set(pp.geometries.list())
    assert set(archives)<=set(pp.geometries.list(include_archived=True))
    for name in archives:
        g=pp.geometries.info(name)
        assert g["procedural_build"] is False
        if pp.datasets.info(g["dataset"]).storage == "github-raw":
            assert pp.datasets.artifacts(g["dataset"])["evidence.zip"]["source_parts"]
            assert g["files"] and g["native_counts"]["format_count"] > 0
        else:
            for fmt,member in g["files"].items():
                raw=pp.datasets.evidence_member(g["dataset"],member,offline=True)
                p=pp.geometries.load(name,format=fmt,allow_download=False)
                assert p.read_bytes()==raw
        with pytest.raises(ValueError,match="archived formats"):
            pp.geometries.load(name,format="unsupported")
    assert pp.geometries.info("archived_furnace_lining")["native_counts"]["cells"]==6400
    assert pp.geometries.info("archived_exchanger_double_pipe_refined")["native_counts"]["planned_cells"]==13312

def test_research_inventory_does_not_make_pending_models_downloadable():
    r = pp.zoo.research_inventory()
    assert len(r) >= 150
    assert sum(x["kind"] == "campaign_front" for x in r) >= 95
    for x in r:
        if x["status"].startswith("registered") and x.get("model"):
            assert x["model"] in pp.zoo.list(tier="experimental")
        if x["status"].startswith("registered") and x.get("dataset"):
            assert x["dataset"] in pp.datasets.list()
    ids = {x["id"] for x in r if x["status"]=="verified_private_staging_pending_distribution"}
    assert not ids.intersection(pp.zoo.list())


def test_partial_coupon_is_only_four_original_simulations_not_training():
    name = "campaign_native_profiled_coupon_partial_data"
    info = pp.datasets.info(name)
    assert set(info.splits) == {f"custom_{i:07d}" for i in range(4)}
    assert all(x["n"] == 224 for x in info.splits.values())
    from pinneapple_hub.zoo import _artifacts as art
    assert art.entry("datasets", name)["experimental"]
    assert "failed" in info.verification
    assert name not in pp.zoo.list()
    r = next(x for x in pp.zoo.research_inventory() if x["id"] == "profiled_coupon_partial")
    assert r["admitted_cases"] == 4 and r["planned_cases"] == 12
    assert not r["model_generated"] and "model" not in r


def test_original_visualization_derivatives_not_new_training():
    name = "campaign_native_industrial_visual_derivatives_data"
    info = pp.datasets.info(name)
    assert name not in pp.zoo.list()
    assert len(info.splits) == 7
    assert sum(x["n"] for x in info.splits.values()) == 1843
    scope = info.native_evidence_scope
    assert scope["original_member_count"] == 67
    assert scope["distributed_original_member_count"] == 53
    assert scope["distributed_derivative_member_count"] == 7
    assert scope["private_staged_member_count"] == 14
    assert "explicitly transformed public derivatives" in info.to_markdown()
    assert "REJECT" in info.verification


def test_repeat_checkpoint_shares_prior_training_dataset_and_sensitivity_is_separate():
    from pinneapple_hub.zoo import _artifacts as art
    original = 'campaign_automotive_full_car_impact'
    repeat = original + '_repeat80'
    a = pp.zoo.info(original)
    b = pp.zoo.info(repeat)
    assert b.data_lineage['dataset'] == a.data_lineage['dataset']
    assert b.data_lineage['dataset_manifest_sha256'] == a.data_lineage['dataset_manifest_sha256']
    assert b.data_lineage['checkpoint_sha256'] != a.data_lineage['checkpoint_sha256']
    assert b.data_lineage['previously_exposed_locked'] and not b.data_lineage['fresh_validation']
    assert b.data_lineage['new_training_cases'] == 0
    assert b.trust_decision == 'REJECT'
    assert repeat + '_data' not in pp.datasets.list()
    sensitivity = 'campaign_native_car_mesh_time_sensitivity_data'
    assert b.data_lineage['repeat_evidence_dataset'] == sensitivity
    assert art.entry('datasets', sensitivity)['model_generated'] is False
    assert len(pp.datasets.info(sensitivity).splits) == 8
    assert sensitivity not in pp.zoo.list()
