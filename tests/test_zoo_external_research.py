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
