import io

import numpy as np
import pytest

import pinneapple as pp


@pytest.mark.parametrize("name,split,source,original,actual",[
 ("campaign_native_particle_methods_data","wcsph","examples/particle_methods/results/trajectories.npz","wcsph","trajectory_or_history"),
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
