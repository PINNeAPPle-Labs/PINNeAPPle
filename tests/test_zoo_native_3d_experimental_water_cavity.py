import io
import json
import hashlib
import numpy as np
import pytest
import pinneapple as pp

NAME="campaign_native_3d_experimental_water_cavity_data"
RUNS=("n16_dt1","n24_dt1","n32_dt1","n32_dt2","n40_dt1","n48_dt1")

def test_original_profile_replay():
    d=pp.datasets.load(NAME,"reference",offline=True)
    assert d.n_rows==72
    r=json.loads(pp.datasets.evidence_member(NAME,"outputs/comparison_metrics.json",offline=True))
    y=d["velocity_over_lid_speed"]
    for label in RUNS:
        np.testing.assert_allclose(np.linalg.norm(d[label]-y)/np.linalg.norm(y),r["metrics"][label]["relative_l2"],rtol=1e-12)
    assert 0.0976<r["metrics"]["n48_dt1"]["relative_l2"]<0.0977
    report=json.loads(pp.datasets.evidence_member(NAME,"campaign/report.json",offline=True))
    assert report["status"]=="NOT_RUN"

def test_lossless_compact_selection():
    m=json.loads(pp.datasets.evidence_member(NAME,"compact/selection_manifest.json",offline=True))
    assert m["original_figures_excluded"] and m["full_original_native_volume_files_privately_retained"]
    for t in m["transforms"]:
        assert hashlib.sha256(pp.datasets.evidence_member(NAME,t["name"],offline=True)).hexdigest()==t["public_sha256"]
    def a(member):
        return np.load(io.BytesIO(pp.datasets.evidence_member(NAME,member,offline=True)),allow_pickle=False)
    with a("outputs/n16_dt1.npz") as full,a("compact/n16_dt1_central_span_cell_plane.npz") as plane:
        k=int(plane["span_cell_index"])
        np.testing.assert_array_equal(plane["velocity"],full["velocity"][:,:,:,k,:])
        np.testing.assert_array_equal(plane["coordinates"],full["coordinates"][:,:,k,:])
    with a("compact/n48_dt1_cartesian_axes.npz") as grid:
        assert tuple(grid["shape"])==(48,48,96)
        np.testing.assert_array_equal(grid["dimensions_m"],[.062,.062,.124])

def test_archived_geometry(tmp_path,monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setenv("PINNEAPPLE_GEOMETRY_CACHE",str(tmp_path))
    n="archived_native_3d_water_cavity_cartesian_grids"
    info=pp.geometries.info(n)
    assert info["native_counts"]["mesh_count"]==5
    for fmt,member in info["files"].items():
        assert pp.geometries.load(n,format=fmt,allow_download=False).read_bytes()==pp.datasets.evidence_member(NAME,member,offline=True)
