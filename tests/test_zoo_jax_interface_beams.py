"""Real interface and civil beam dataset regressions, no fictitious model counts."""

import hashlib
import io
import json

import numpy as np
import pytest

import pinneapple as pp

DIPS = "campaign_jax_dips_interface_reference_data"
SSO = "campaign_jaxsso_civil_beam_reference_data"


@pytest.mark.parametrize("name,decision", [(DIPS, "REVIEW"), (SSO, "NOT_RUN")])
def test_numerical_reference_entry(name, decision):
    assert name in pp.datasets.list() and name not in pp.zoo.list()
    d = pp.datasets.load(name, "reference", offline=True)
    assert d.n_rows == 3
    r = json.loads(pp.datasets.evidence_member(name, "campaign/report.json", offline=True))
    assert r["status"] == decision


def test_dips_exact_numeric_reference():
    d = pp.datasets.load(DIPS, "reference", offline=True)
    assert d["n"].tolist() == [17, 25, 33]
    for i, n in enumerate(d["n"]):
        raw = pp.datasets.evidence_member(DIPS, f"actual/interface_{n}.npz", offline=True)
        with np.load(io.BytesIO(raw), allow_pickle=False) as a:
            assert a["coordinates"].shape == (n**3, 3)
            band = abs(a["exact_phi"]) < 2 * d["dx"][i]
            rms = np.sqrt(((a["phi"] - a["exact_phi"]) ** 2 * band).sum(axis=1) / band.sum(axis=1))
            np.testing.assert_allclose(rms, d["band_rms"][i], rtol=1e-12, atol=1e-15)
            np.testing.assert_allclose(a["cell_area"].sum(axis=1), d["area"][i], rtol=3e-6)
            np.testing.assert_allclose(a["cell_volume"].sum(axis=1), d["volume"][i], rtol=3e-6)
    original = json.loads(
        pp.datasets.evidence_member(DIPS, "original_archive_manifest.json", offline=True)
    )
    assert (
        original["source_archive_sha256"]
        == "b62d5e12dad85cfd065712adc07fa500991688846494b19d993fd4891e778b81"
    )
    for m in original["transformed"]:
        raw = pp.datasets.evidence_member(DIPS, m["name"], offline=True)
        assert hashlib.sha256(raw).hexdigest() == m["public_sha256"] and b"/workspace/" not in raw


def test_jaxsso_exact_mesh_fields_and_tip(tmp_path, monkeypatch):
    monkeypatch.setenv("PINNEAPPLE_GEOMETRY_CACHE", str(tmp_path))
    d = pp.datasets.load(SSO, "reference", offline=True)
    assert d["elements"].tolist() == [2, 4, 8]
    raw = pp.datasets.evidence_member(SSO, "fields.npz", offline=True)
    meta = json.loads(pp.datasets.evidence_member(SSO, "metadata.json", offline=True))
    assert hashlib.sha256(raw).hexdigest() == meta["npz_sha256"]
    p = pp.geometries.load("archived_jaxsso_civil_beams", format="npz", allow_download=False)
    assert p.read_bytes() == raw
    with np.load(io.BytesIO(raw), allow_pickle=False) as a:
        for i, k in enumerate(d["case"]):
            assert len(a[k + "_beam_cells"]) == d["elements"][i]
            np.testing.assert_allclose(
                a[k + "_displacement_rotation"][-1, 1], d["tip_displacement_m"][i]
            )
