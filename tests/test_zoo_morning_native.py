"""Actual original morning numerical datasets, exact public entry points."""

import hashlib
import io
import json

import numpy as np
import pytest

import pinneapple as pp

NAMES = [
    "campaign_nc50_civil_static_research_data",
    "campaign_julia_waterlily_periodic_shear_data",
    "campaign_julia_networkdynamics_thermal_data",
    "campaign_jax_phiflow_numerical_data",
    "campaign_jax_exponax_numerical_data",
    "campaign_jax_fluxfem_numerical_data",
    "campaign_julia_gridap_heat_numerical_data",
]


@pytest.mark.parametrize("name", NAMES)
def test_numerical_source_integrity(name):
    assert name in pp.datasets.list() and name not in pp.zoo.list()
    info = pp.datasets.info(name)
    assert info.storage == "github-raw" and "experimental" in info.tags
    for split, d in pp.datasets.load(name, offline=True).items():
        assert d.n_rows == info.splits[split]["n"]
    report = json.loads(pp.datasets.evidence_member(name, "campaign/report.json", offline=True))
    assert report["status"] == ("REJECT" if "nc50" in name else "NOT_RUN")


def test_replay_nc50_exact_original_mesh(tmp_path, monkeypatch):
    monkeypatch.setenv("PINNEAPPLE_GEOMETRY_CACHE", str(tmp_path))
    name = NAMES[0]
    rows = pp.datasets.load(name, "reference", offline=True)
    assert rows["element_count"].tolist() == [1728, 5184, 13824, 27648]
    for label, n, m, digest in [
        ("coarse", 2592, 1728, "391a7640c08bb9c24fe326bbbeabee159b932aebb50f656f32d80c8d84b569d1"),
        ("medium", 6896, 5184, "073fa71549ab6e4a587d4416395fca16abe7e1608f35b0d0f9ec5d0c5050e7e5"),
        ("fine", 17232, 13824, "ef961e96d3c829c521ebc7f5dc95b406a71363cafa665716f09d5d90cb38cd5d"),
        (
            "interface_refined",
            34240,
            27648,
            "7f8ee6bcd99f42c48f53ffb59f9ab1534292e0f831c173ea9dfb5a311456cbed",
        ),
    ]:
        raw = pp.datasets.evidence_member(name, f"study/{label}/fields.npz", offline=True)
        assert hashlib.sha256(raw).hexdigest() == digest
        with np.load(io.BytesIO(raw), allow_pickle=False) as a:
            assert a["nodes"].shape == (n, 3) and a["elements"].shape == (m, 8)
    p = pp.geometries.load(
        "archived_nc50_civil_static_research", format="vtk", allow_download=False
    )
    assert (
        hashlib.sha256(p.read_bytes()).hexdigest()
        == "a5036c67f53c4104c9303d57e205d357cfdf483236e7be1b8974587143658217"
    )
    r = json.loads(pp.datasets.evidence_member(name, "study/report.json", offline=True))
    assert not r["three_mesh"]["pass"] and r["additional_interface"]["pass"]


def test_julia_original_metrics():
    for split in ("flow_16", "flow_32", "flow_64"):
        d = pp.datasets.load(NAMES[1], split, offline=True)
        r = json.loads(pp.datasets.evidence_member(NAMES[1], "metrics.json", offline=True))[split]
        np.testing.assert_allclose(
            np.linalg.norm(d["velocity"] - d["reference"]) / np.linalg.norm(d["reference"]),
            r["relative_l2"],
            rtol=1e-12,
        )
    d = pp.datasets.load(NAMES[2], "thermal", offline=True)
    np.testing.assert_allclose(
        abs(d["temperature"] - d["reference"]).max(), 1.2818929917557398e-8, rtol=1e-12
    )
    d = pp.datasets.load(NAMES[-1], "gridap_32", offline=True)
    np.testing.assert_allclose(
        abs(d["temperature"] - d["reference"]).max(), 0.016022558593135727, rtol=1e-12
    )


def test_jax_original_metrics():
    for name in NAMES[3:6]:
        d = pp.datasets.load(name, "reference", offline=True)
        meta = json.loads(pp.datasets.evidence_member(name, "metadata.json", offline=True))
        raw = pp.datasets.evidence_member(name, "fields.npz", offline=True)
        assert hashlib.sha256(raw).hexdigest() == meta["npz_sha256"] and d.n_rows == 2
        with np.load(io.BytesIO(raw), allow_pickle=False) as a:
            assert set(a.files) == set(meta["arrays"])
            if meta["backend"] == "phiflow":
                np.testing.assert_allclose(
                    np.linalg.norm(a["n32_u"][-1] - a["n32_u_exact"][-1])
                    / np.linalg.norm(a["n32_u_exact"][-1]),
                    d["relative_l2"][-1],
                )
            elif meta["backend"] == "exponax":
                np.testing.assert_allclose(
                    np.linalg.norm(a["n48_omega"][-1] - a["n96_omega"][-1, ::2, ::2])
                    / np.linalg.norm(a["n96_omega"][-1, ::2, ::2]),
                    d["relative_l2"][-1],
                )
            else:
                assert a["m4x2x2_hex8_cells"].shape == (16, 8)
                np.testing.assert_allclose(
                    np.max(abs(a["m4x2x2_stress_voigt_quadrature"] - a["m4x2x2_stress_exact"])),
                    d["stress_max_abs_error_pa"][-1],
                )
