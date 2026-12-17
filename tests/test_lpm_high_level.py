"""High-level LPM training and the new operator backbone contracts."""
import os

import numpy as np
import pytest
import torch

import pinneapple as pp
from pinneapple_neural.lpm import Design, LargePhysicsModel, fit, stack_designs
from pinneapple_neural.lpm_stages import training


def test_lpm_public_door_and_architectures():
    assert pp.lpm is pp.advanced.lpm
    assert pp.lpm.train is pp.lpm.fit
    choices = pp.lpm.architectures()
    assert choices["geotokens"]["available"]
    assert "smart" in choices["geotokens"]["aliases"]
    assert choices["physicsnemo_domino"]["requires"] == "PhysicsNeMo"
    assert choices["physicsnemo_geotransolver"]["query"] == "surface"
    assert pp.lpm.family("pp_airfoil")["field_names"]
    assert "pp_fin3d" in pp.lpm.families()


def test_smart_query_independence_training_and_ragged_batches():
    model = LargePhysicsModel(dim=2, n_fields=1, width=16, code=8, n_heads=2,
                              backbone="smart", attn_layers=1, smart_latent_tokens=8,
                              smart_sample_points=12)
    designs = [Design.ellipse(1, 0.8, 24), Design.ellipse(0.9, 0.7, 17)]
    before = model.smart.head[-1].weight.detach().clone()
    history = fit(model, designs, epochs=2, batch_designs=2)
    assert len(history) == 2 and np.isfinite(history).all()
    assert not torch.equal(before, model.smart.head[-1].weight)
    model.eval()
    first = designs[0]
    pred = model(first)
    subset = Design(first.points, first.normals, first.query[::3], first.params)
    torch.testing.assert_close(model(subset), pred[::3])
    torch.testing.assert_close(model(stack_designs(designs))[0, :len(first.query)], pred)
    assert torch.isfinite(model.predict(first)["std"]).all()


def test_high_level_smart_fit_save_load_and_predict(tmp_path):
    result = pp.lpm.fit("pp_airfoil", out_dir=tmp_path, architecture="smart", n_geometries=8,
                        conditions_per_geometry=1, epochs=2, width=16, code=8, n_heads=2,
                        attn_layers=1, smart_latent_tokens=8, smart_sample_points=12,
                        batch_designs=2, evidence_designs=1, device="cpu")
    assert result["architecture"] == "geotokens"
    assert np.isfinite(result["held_out_relative_l2"])
    assert "gates" in result and "ood_probes_flagged" in result
    card = pp.lpm.card(tmp_path)
    assert card["model"]["config"]["backbone"] == "geotokens"
    assert card["model"]["config"]["smart_latent_tokens"] == 8
    assert card["split"]["n_train_geometries"] + card["split"]["n_holdout_geometries"] == 8
    assert card["trust"]["not_measured"]
    model = pp.lpm.load(tmp_path, device="cpu")
    assert model.backbone == "geotokens" and model.smart.latent_tokens == 8
    desc = pp.lpm.family("pp_airfoil")
    params = {name: (lo + hi) / 2 for name, (lo, hi) in
              {**desc["geometry_params"], **desc["operating_params"]}.items()}
    answer = pp.lpm.predict(tmp_path, device="cpu", **params)
    assert answer["mean"].shape == (len(answer["points_m"]), len(answer["fields"]))
    assert np.isfinite(answer["mean"]).all()
    assert answer["trust"] == card["trust"] and "ood" in answer
    with pytest.raises(FileExistsError, match="Dataset manifest"):
        pp.lpm.fit("pp_airfoil", out_dir=tmp_path)


def test_invalid_and_unavailable_architectures_fail_before_generating_data(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="unknown LPM backbone"):
        pp.lpm.fit("pp_airfoil", out_dir=tmp_path, architecture="nonexistent")
    monkeypatch.setattr(training, "availability", lambda: {"domino": False, "geotransolver": False})
    with pytest.raises(ImportError, match="PhysicsNeMo"):
        pp.lpm.fit("pp_airfoil", out_dir=tmp_path, architecture="physicsnemo_domino")
    assert not (tmp_path / "dataset").exists()
    with pytest.raises(ValueError, match="distinct"):
        pp.lpm.benchmark(tmp_path, out_dir=tmp_path, architectures=["smart", "geotokens"])


@pytest.mark.parametrize("backbone", ["physicsnemo_domino", "physicsnemo_geotransolver"])
def test_physicsnemo_adapter_uses_registered_torch_operator(backbone, monkeypatch):
    # A fake operator isolates the adapter/gradient path; it is not numerical evidence for PhysicsNeMo.
    class Operator(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.linear = torch.nn.Linear(2, width)

        def forward(self, data=None, **kwargs):
            out = self.linear((data or kwargs)["points"])
            return (None, out) if data is not None else out

    class Member:
        neighbors = 8

        def __init__(self, n_fields, **kwargs):
            self.model = Operator(n_fields)

        def bundle(self, design):
            return {"points": design.points[None]}

    monkeypatch.setattr(training, "DoMINOMember", Member)
    monkeypatch.setattr(training, "GeoTransolverMember", Member)
    model = LargePhysicsModel(dim=2, n_fields=1, width=16, code=8, n_heads=2, backbone=backbone)
    designs = [Design.ellipse(1.0, 0.7, 24), Design.ellipse(0.8, 0.9, 20)]
    before = model.external.linear.weight.detach().clone()
    fit(model, designs, epochs=2, batch_designs=2)
    assert not torch.equal(before, model.external.linear.weight)
    assert "external.linear.weight" in model.state_dict()
    model.eval()
    d = designs[0]
    assert model(d).shape == (24, 1)
    with pytest.raises(ValueError, match="surface points"):
        model(Design(d.points, d.normals, d.query[:3], d.params))


@pytest.mark.skipif(os.environ.get("PINNEAPPLE_TEST_PHYSICSNEMO_LPM") != "1",
                    reason="opt-in: requires compatible PhysicsNeMo runtime")
@pytest.mark.parametrize("backbone", ["physicsnemo_domino", "physicsnemo_geotransolver"])
def test_real_physicsnemo_operator_smoke(backbone):
    pytest.importorskip("physicsnemo")
    model = LargePhysicsModel(dim=2, n_fields=1, width=16, code=8, n_heads=2,
                              backbone=backbone, attn_layers=1)
    designs = [Design.ellipse(1, 0.8, 24), Design.ellipse(0.9, 0.7, 24)]
    history = fit(model, designs, epochs=1, batch_designs=1)
    assert np.isfinite(history).all()
    model.eval()
    assert torch.isfinite(model(designs[0])).all()


def test_benchmark_reuses_dataset_and_geometry_split(tmp_path):
    dataset = tmp_path / "dataset"
    pp.lpm.generate_dataset("pp_airfoil", dataset, n_geometries=8, conditions_per_geometry=1,
                            cache_local=False)
    results = pp.lpm.benchmark(dataset, architectures=["attention", "smart"], out_dir=tmp_path / "runs",
                               epochs=1, width=16, code=8, n_heads=2, attn_layers=1,
                               smart_latent_tokens=8, smart_sample_points=12, batch_designs=2,
                               evidence_designs=1, device="cpu", seed=13)
    cards = [pp.lpm.card(tmp_path / "runs" / name) for name in results]
    assert len({c["dataset"]["id"] for c in cards}) == 1
    assert cards[0]["split"] == cards[1]["split"]
    assert set(results) == {"attention", "geotokens"}


@pytest.mark.skipif(os.environ.get("PINNEAPPLE_TEST_PHYSICSNEMO_LPM") != "1",
                    reason="opt-in: requires compatible PhysicsNeMo runtime")
@pytest.mark.parametrize("architecture", ["physicsnemo_domino", "physicsnemo_geotransolver"])
def test_real_physicsnemo_pipeline_checkpoint_and_evidence(tmp_path, architecture):
    pytest.importorskip("physicsnemo")
    result = pp.lpm.fit("pp_airfoil", architecture=architecture, out_dir=tmp_path,
                        n_geometries=8, conditions_per_geometry=1, epochs=1, width=16,
                        code=8, n_heads=2, attn_layers=1, batch_designs=2,
                        evidence_designs=1, device="cpu")
    assert result["architecture"] == architecture
    assert np.isfinite(result["held_out_relative_l2"])
    card = pp.lpm.card(tmp_path)
    assert "PhysicsNeMo" in card["model"]["integration"]
    assert card["trust"]["not_measured"]
    assert pp.lpm.load(tmp_path, device="cpu").backbone == architecture
