"""Actual supplementary research entry points, no fabricated model approval."""

import hashlib
import io
import json

import numpy as np

import pinneapple as pp


def test_tgv_supplementary_contract():
    n = "campaign_abstract_tgv_arena_contract_data"
    assert n not in pp.zoo.list()
    d = pp.datasets.load(n, "reference", offline=True)
    assert d.n_rows == 4 and d["n"].tolist() == [8, 16, 32, 64]
    b = pp.datasets.evidence_member(n, "campaign/native_n64.npz", offline=True)
    assert (
        hashlib.sha256(b).hexdigest()
        == "d3d3cfa81655abbd78156aa6a32b6dd684173d71b4d4d8b6f72fff60984cd85c"
    )
    with np.load(io.BytesIO(b), allow_pickle=False) as a:
        assert a["uvp"].shape == (21, 3, 64, 64)
    r = json.loads(pp.datasets.evidence_member(n, "campaign/report.json", offline=True))
    assert r["status"] == "REJECT" and not r["original_protocol"]["original_group_holdout"]


def test_duffing_supplementary_contract():
    n = "campaign_abstract_duffing_contract_data"
    assert n not in pp.zoo.list()
    d = pp.datasets.load(n, "reference", offline=True)
    assert d.n_rows == 16 and d["errors"].shape == (16, 3)
    b = pp.datasets.evidence_member(n, "campaign/case_00.npz", offline=True)
    assert (
        hashlib.sha256(b).hexdigest()
        == "beeaeda3a498fd555becd8fac3386842d3ff4188eb257ce44e13d301af6c8794"
    )
    with np.load(io.BytesIO(b), allow_pickle=False) as a:
        assert a["state_0p005"].shape == (4000, 2)
    r = json.loads(pp.datasets.evidence_member(n, "campaign/report.json", offline=True))
    assert r["status"] == "REVIEW"


def test_wine_supplementary_contract():
    n = "campaign_uci_wine_quality_grouped_audit_data"
    assert n not in pp.zoo.list()
    assert pp.datasets.info(n).license == "cc-by-4.0"
    for v, counts in (("red", (1118, 241, 240)), ("white", (3401, 729, 768))):
        ds = [pp.datasets.load(n, v + "_" + k, offline=True) for k in ("train", "dev", "locked")]
        assert tuple(d.n_rows for d in ds) == counts
        groups = [set(d["group_id"]) for d in ds]
        assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        p = pp.datasets.artifact(n, "baseline.npz", offline=True)
        with np.load(p, allow_pickle=False) as a:
            z = (ds[-1]["X"] - a[v + "_feature_mean"]) / a[v + "_feature_scale"]
            np.testing.assert_allclose(
                z @ a[v + "_ridge_coefficients"] + a[v + "_target_mean"], ds[-1]["ridge_prediction"]
            )
    b = pp.datasets.evidence_member(n, "source/winequality-red.csv", offline=True)
    assert (
        hashlib.sha256(b).hexdigest()
        == "4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e"
    )
    assert b"CC BY 4.0" in pp.datasets.evidence_member(n, "ATTRIBUTION.txt", offline=True)
    r = json.loads(pp.datasets.evidence_member(n, "campaign/report.json", offline=True))
    assert r["status"] == "REJECT"
    assert [i["legacy_eval_rows_with_duplicate_train_features"] for i in r["rows"]] == [99, 100]


def test_reconciliation_does_not_duplicate_entries():
    rows = {r["id"]: r for r in pp.zoo.research_inventory()}
    for q, p in ((160, 161), (186, 187), (207, 208)):
        assert rows[f"adjunct_{q}"]["prior_inventory_id"] == f"adjunct_{p}"
        assert not rows[f"adjunct_{q}"]["new_dataset_generated"]
    assert rows["adjunct_253"]["status"] == "excluded_scope_no_generation"
    assert len(pp.zoo.list()) == 190 and len(pp.datasets.list()) == 236
