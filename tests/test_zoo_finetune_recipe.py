"""The small-data fine-tuning recipe (issue #117): leakage-safe split, 5 % of the rows, the three-way comparison on the
untouched test split, and a claim that is refused when the defined error was not reached."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pinneapple_hub import zoo  # noqa: E402
from pinneapple_hub.zoo import datasets  # noqa: E402
from pinneapple_hub.zoo.recipe import _small_data_split  # noqa: E402

AIRFOIL = "airfoil_cst_rans_mlp"
HEATSINK = "heatsink_forced_mlp"


@pytest.fixture(scope="module")
def airfoil_recipe():
    """One run of the default recipe on the airfoil model (5 %, 16 of 314 rows), shared by the tests below."""
    return zoo.finetune_recipe(AIRFOIL, offline=True)


# ------------------------------------------------------------------ the benchmark
def test_default_recipe_reaches_the_defined_error_on_the_airfoil(airfoil_recipe):
    r = airfoil_recipe
    assert r.dataset == "airfoil_rans_cst_re4e6"
    assert r.rows == {"train_pool": 314, "fit": 16, "validation": 60, "test": 60, "dropped_by_replay_mask": 26}
    assert set(r.targets) == {"test/Cl_mae", "test/Cd_mape_pct", "test/Cm_mae"}       # the published acceptance limits
    assert r.targets["test/Cd_mape_pct"] == 2.0 and r.targets["test/Cl_mae"] == 0.01
    assert r.meets and all(r.met.values())
    # measured, and measured against the gate: not a degenerate pass at either end
    assert 0.3 < r.finetuned["test/Cd_mape_pct"] < 1.0
    assert r.finetuned["test/Cl_mae"] < 0.01 and r.finetuned["test/Cm_mae"] < 0.002
    assert r.pretrained["test/Cd_mape_pct"] == pytest.approx(0.545, abs=0.05)
    assert r.claim().startswith(f"{AIRFOIL} fine-tuned on 16 rows")


def test_training_from_scratch_on_the_same_rows_misses_every_target(airfoil_recipe):
    r = airfoil_recipe
    assert r.scratch is not None
    assert r.scratch_met == {"test/Cl_mae": False, "test/Cd_mape_pct": False, "test/Cm_mae": False}
    # the from-scratch model is worse by a factor, not by a rounding error, on every metric
    for k, v in r.advantage().items():
        assert v > 3.0, (k, v)


def test_second_adapter_reaches_its_own_gate_through_the_generic_readout():
    r = zoo.finetune_recipe(HEATSINK, offline=True)
    assert r.rows["fit"] == 195 and r.rows["validation"] == 741          # 5 % of 3900 train rows
    assert r.meets, r.met
    assert r.scratch_met == {"test/R_mean_abs_pct": False, "test/R_p95_abs_pct": False, "test/dP_mean_abs_pct": False}
    # the fine-tune improved on the shipped model here, and the scratch baseline is several times worse
    assert r.finetuned["test/R_mean_abs_pct"] < r.pretrained["test/R_mean_abs_pct"]
    assert r.scratch["test/R_mean_abs_pct"] > 4.0
    assert all(v > 5.0 for v in r.advantage().values())


# ------------------------------------------------------------------ refusing the claim
def test_unmet_target_refuses_to_claim_success():
    r = zoo.finetune_recipe(AIRFOIL, offline=True, recipe=zoo.Recipe(epochs=50),
                            targets={"test/Cl_mae": 1e-9, "test/Cd_mape_pct": 2.0})
    assert r.met == {"test/Cl_mae": False, "test/Cd_mape_pct": True}
    assert not r.meets
    with pytest.raises(zoo.FinetuneClaimError, match="does not reach the defined error"):
        r.claim()
    assert "NOT reached" in r.summary()
    assert "**no**" in r.table()


def test_no_acceptance_limit_and_no_target_is_an_error():
    m = zoo.load(AIRFOIL, offline=True)
    m.spec = {}
    with pytest.raises(zoo.ZooError, match="acceptance limit"):
        zoo.finetune_recipe(m, offline=True)


# ------------------------------------------------------------------ the split
def test_split_is_seeded_leakage_free_and_disjoint_from_the_test_split():
    m = zoo.load(AIRFOIL, offline=True)
    recipe = zoo.Recipe()
    a = _small_data_split(m, "airfoil_rans_cst_re4e6", recipe, offline=True)
    b = _small_data_split(m, "airfoil_rans_cst_re4e6", recipe, True)
    c = _small_data_split(m, "airfoil_rans_cst_re4e6", zoo.Recipe(seed=7), offline=True)
    assert np.array_equal(a["fit"][0], b["fit"][0])                     # the same seed draws the same rows
    assert not np.array_equal(a["fit"][0], c["fit"][0])
    rows = lambda A: {row.tobytes() for row in np.ascontiguousarray(A)}  # noqa: E731
    held = rows(a["test"][0])
    assert not (rows(a["fit"][0]) & held)
    assert not (rows(a["val"][0]) & held)
    assert not (rows(a["fit"][0]) & rows(a["val"][0]))
    assert len(a["fit"][0]) + len(a["val"][0]) <= a["rows"]["train_pool"]


def test_a_train_row_that_is_also_a_test_row_stops_the_run(monkeypatch):
    """A leaky split must raise, not quietly average the held-out cases into the fit."""
    m = zoo.load(AIRFOIL, offline=True)
    train = datasets.load("airfoil_rans_cst_re4e6", split="train", offline=True)
    test = datasets.load("airfoil_rans_cst_re4e6", split="test", offline=True)
    keep = np.asarray(m.replay_mask(train), bool)
    leaky = {k: np.concatenate([v[keep], test[k]]) for k, v in train.items() if k in test}
    leaky = datasets.DatasetSplit(leaky, train.name, "train", train.info)
    monkeypatch.setattr(datasets, "load", lambda name, split=None, **kw: leaky if split == "train" else test)
    with pytest.raises(zoo.ZooError, match="leakage-safe"):
        _small_data_split(m, "airfoil_rans_cst_re4e6", zoo.Recipe(fraction=1.0), offline=True)


# ------------------------------------------------------------------ the policy
def test_readout_policy_trains_only_the_output_layers():
    m = zoo.load(AIRFOIL, offline=True)
    k, width = m.config["k"], m.config["width"]
    readout = [p.numel() for mod in m.readout() for p in mod.parameters()]
    everything = [p.numel() for p in m.module.parameters()]
    assert len(m.readout()) == k                                        # one head per ensemble member
    assert sum(readout) == k * (width * 3 + 3)                          # 5 x (96 x 3 + 3) = 1455
    assert sum(everything) == k * (8 * width + width + 2 * (width * width + width) + width * 3 + 3)
    assert sum(readout) * 20 < sum(everything)                          # 1.5 % of the parameters


def test_design_space_models_are_refused(monkeypatch):
    class FieldModel:
        name, field_model = "lpm_anything", True

    monkeypatch.setattr(zoo, "load", lambda name, **kw: FieldModel())
    with pytest.raises(zoo.ZooError, match="design-space"):
        zoo.finetune_recipe("lpm_anything")


@pytest.mark.parametrize("kw", [{"fraction": 0.0}, {"fraction": 1.5}, {"trainable": "trunk"}, {"lr": 0.0},
                                {"epochs": 0}, {"patience": -1}, {"validation_fraction": 1.0}])
def test_recipe_rejects_parameters_it_would_misreport(kw):
    with pytest.raises(ValueError):
        zoo.Recipe(**kw)


# ------------------------------------------------------------------ the artifact
def test_the_fine_tuned_model_saves_and_reloads_with_its_recipe(tmp_path):
    r = zoo.finetune_recipe(AIRFOIL, offline=True, recipe=zoo.Recipe(epochs=40, patience=10))
    d = r.save(tmp_path / "airfoil_ft")
    assert (d / "recipe.json").is_file() and (d / "weights.pt").is_file()
    import json
    spec = json.loads((d / "recipe.json").read_text())
    assert spec["rows"]["fit"] == 16 and spec["meets"] is True and spec["recipe"]["fraction"] == 0.05
    back = zoo.load_dir(d)
    assert back.finetuned_from == AIRFOIL and back.card.name == f"{AIRFOIL}-finetuned"
    X, _ = r.model.reference("test")
    np.testing.assert_allclose(back.predict(X, warn=False)["Cm"], r.model.predict(X, warn=False)["Cm"], atol=1e-6)
