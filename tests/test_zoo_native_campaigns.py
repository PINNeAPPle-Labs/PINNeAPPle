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
    "campaign_fredholm_unit_exp": ("8f45bfbb8efe11f1dc85a6e2e4e2d55dc52243772c71abdea8a237afe602328d", .13180066971298635),
    "campaign_volterra_unit_exp": ("2c022247eeca158e1f4c519c9a4066d7a2c04aa6c0f8b61e4a05579d04a2f38a", .1261917220582955),
    "campaign_academic_lane_emden": ("420065b35a71a7081e2b3a2c1e65d3974da6fa5610341f9364dce9b19eed76cb", .3621705163024934),
}


@pytest.mark.parametrize("name", CAMPAIGNS)
def test_model_loaded_offline_and_card_reproduced(name):
    expected, l2 = CAMPAIGNS[name]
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
    assert {s:d.n_rows for s,d in splits.items()} == {"train":8,"validation":4,"locked":4}
    assert not any(g & h for i,g in enumerate(groups) for h in groups[i+1:])
    assert not pp.datasets.info(ds).published
    assert "Hub not published" in pp.datasets.info(ds).to_markdown()
    idx = json.loads(pp.datasets.artifact(ds,"evidence.json",offline=True).read_text())
    with zipfile.ZipFile(pp.datasets.artifact(ds,"evidence.zip",offline=True)) as z:
        for row in idx["members"]:
            raw = z.read(row["name"])
            assert hashlib.sha256(raw).hexdigest() == row["sha256"]
            assert len(raw) == row["size"]
        for split,data in splits.items():
            for label in data["label"]:
                label=str(label)
                got = pp.datasets.design(ds,label,split=split,offline=True)
                with np.load(io.BytesIO(z.read(f"dataset/designs/{label}.npz")),allow_pickle=False) as orig:
                    assert set(got)==set(orig.files)
                    for key in got:
                        np.testing.assert_array_equal(got[key],orig[key])
                native = pp.datasets.native_case(ds,label,offline=True)
                assert native["geometry"] and native["native_fields"] and native["provenance"]
    assert pp.datasets.artifacts(ds)["evidence.zip"]["sha256"]
    assert all(i["name"] not in {name,ds} for i in publish.plan(need_files=False))
