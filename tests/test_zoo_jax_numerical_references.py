"""Verified original numerical-reference data, with no fake trained model."""

import hashlib
import io
import json

import numpy as np
import pytest

import pinneapple as pp

MD = "campaign_jax_md_native_reference_data"
SPH = "campaign_jax_sph_native_reference_data"
SOLVERS = "campaign_jax_diffrax_optimistix_numerical_data"


@pytest.mark.parametrize("name,decision", [(MD, "REVIEW"), (SPH, "REVIEW"), (SOLVERS, "REJECT")])
def test_reference_entry(name, decision):
    assert name in pp.datasets.list() and name not in pp.zoo.list()
    info = pp.datasets.info(name)
    assert info.storage == "github-raw" and "experimental" in info.tags
    for split, d in pp.datasets.load(name, offline=True).items():
        assert d.n_rows == info.splits[split]["n"]
    report = json.loads(pp.datasets.evidence_member(name, "campaign/report.json", offline=True))
    assert report["status"] == decision


def test_md_original_refinement():
    d = pp.datasets.load(MD, "reference", offline=True)
    assert d["steps"].tolist() == [100, 200, 400]
    for i, n in enumerate(d["steps"]):
        raw = pp.datasets.evidence_member(MD, f"md_final/md_{n}.npz", offline=True)
        with np.load(io.BytesIO(raw), allow_pickle=False) as a:
            assert len(a["time"]) == n + 1
            np.testing.assert_allclose(
                abs(a["coordinates"] - a["exact_coordinates"]).max(), d["max_position_error"][i]
            )
            np.testing.assert_allclose(
                abs(a["energy"] - a["energy"][0]).max() / a["energy"][0],
                d["energy_relative_drift"][i],
            )
    report = json.loads(pp.datasets.evidence_member(MD, "md_final/report.json", offline=True))
    assert report["verification"]["status"] == "REVIEW"


def test_sph_original_fields_and_redaction():
    d = pp.datasets.load(SPH, "reference", offline=True)
    assert d["particles"].tolist() == [100, 400, 1600]
    for i, n in enumerate(d["n"]):
        raw = pp.datasets.evidence_member(SPH, f"sph_final/sph_{n}/fields.npz", offline=True)
        with np.load(io.BytesIO(raw), allow_pickle=False) as a:
            assert a["coordinates"].shape == (5, n * n, 2)
            np.testing.assert_allclose(
                np.linalg.norm(a["velocity"] - a["exact_velocity"], axis=(1, 2))
                / np.linalg.norm(a["exact_velocity"], axis=(1, 2)),
                d["relative_velocity_l2"][i],
            )
    original = json.loads(
        pp.datasets.evidence_member(SPH, "original_archive_manifest.json", offline=True)
    )
    assert (
        original["source_archive_sha256"]
        == "b02dd4f1855f48cb342a8a86ac872e553a6c15203e25d2a298c96f8031198aa5"
    )
    assert sum(n.endswith(".h5") for n in original["original_members"]) == 15
    for m in original["transformed"]:
        raw = pp.datasets.evidence_member(SPH, m["name"], offline=True)
        assert hashlib.sha256(raw).hexdigest() == m["public_sha256"] and b"/workspace/" not in raw
        assert m["public_sha256"] != m["original_sha256"]


def test_diffrax_optimistix_numeric_results():
    r = json.loads(pp.datasets.evidence_member(SOLVERS, "campaign/report.json", offline=True))
    assert r["status"] == "REJECT"
    for i, m in enumerate(r["ode"]):
        d = pp.datasets.load(SOLVERS, f"ode_{i}", offline=True)
        np.testing.assert_allclose(abs(d["state_0000"] - d["exact"]).max(), m["absolute_error"])
    d = pp.datasets.load(SOLVERS, "stiff", offline=True)
    np.testing.assert_allclose(
        abs(d["state_0000"] - d["independent"]).max(), r["stiff_radau_error"]
    )
    d = pp.datasets.load(SOLVERS, "least_squares", offline=True)
    np.testing.assert_allclose(np.linalg.norm(d["residual"]), r["least_squares"]["residual_norm"])
