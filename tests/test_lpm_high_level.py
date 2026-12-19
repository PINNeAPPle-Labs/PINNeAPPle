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


@pytest.mark.parametrize("surface", [False, True])
def test_smart_query_independence_training_and_ragged_batches(surface):
    model = LargePhysicsModel(dim=2, n_fields=1, width=16, code=8, n_heads=2,
                              backbone="smart", attn_layers=1, smart_latent_tokens=8,
                              smart_sample_points=12, smart_surface=surface)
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


@pytest.mark.parametrize("surface", [False, True])
def test_high_level_smart_fit_save_load_and_predict(tmp_path, surface):
    result = pp.lpm.fit("pp_airfoil", out_dir=tmp_path, architecture="smart", n_geometries=8,
                        conditions_per_geometry=1, epochs=2, width=16, code=8, n_heads=2,
                        attn_layers=1, smart_latent_tokens=8, smart_sample_points=12,
                        batch_designs=2, evidence_designs=1, device="cpu", smart_surface=surface)
    assert result["architecture"] == "geotokens"
    assert np.isfinite(result["held_out_relative_l2"])
    assert "gates" in result and "ood_probes_flagged" in result
    card = pp.lpm.card(tmp_path)
    assert card["model"]["config"]["backbone"] == "geotokens"
    assert card["model"]["config"]["smart_latent_tokens"] == 8
    assert card["split"]["n_train_geometries"] + card["split"]["n_holdout_geometries"] == 8
    assert card["trust"]["not_measured"]
    model = pp.lpm.load(tmp_path, device="cpu")
    assert model.smart_surface is surface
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


def _custom_problem():
    return pp.lpm.problem("custom_heat", dim=2, fields={"temperature": "K"},
                          geometry_params={"radius": (0.5, 1.5)}, operating_params={"heater": (290., 350.)},
                          field_scale=(300.,), characteristic_length_m=2.,
                          reference={"name": "manufactured linear field", "implements": "analytic",
                                     "provenance": "test-only manufactured field", "licence": "Apache-2.0"})


def _heat_data(spec, *, surface=False):
    theta = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    normals = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    points = spec.geometry["radius"] * normals
    query = points if surface else points[::3] * 0.5
    target = (spec.operating["heater"] + query[:, 0])[:, None]
    return pp.lpm.case(spec, points=points, normals=normals, query=query, target=target)


def test_custom_problem_solver_callback_and_portable_inference(tmp_path):
    problem = _custom_problem()
    result = pp.lpm.fit(problem, simulate=_heat_data, out_dir=tmp_path, architecture="smart",
                        n_geometries=8, conditions_per_geometry=2, epochs=2, width=16, code=8, n_heads=2,
                        attn_layers=1, smart_latent_tokens=8, smart_sample_points=12,
                        holdout_fraction=0.5, locked_fraction=0.5, evidence_designs=1, device="cpu")
    assert result["architecture"] == "geotokens"
    assert np.isfinite(result["held_out_relative_l2"])
    card = pp.lpm.card(tmp_path)
    assert card["family"]["kind"] == "custom"
    assert np.isfinite(card["held_out"]["per_field_relative_l2"]["temperature"])
    assert card["split"]["n_train_geometries"] == 4 and card["split"]["n_holdout_geometries"] == 2
    assert card["split"]["n_locked_designs"] == 4
    assert card["evidence"]["gates"]["residual"]["status"] == "not run"
    assert card["ood"]["extrapolation_probes_total"] == 0
    import json
    view = json.loads((tmp_path / "model" / "view.json").read_text())
    groups = {}
    for row in view["designs"]:
        assert groups.setdefault(row["geometry_id"], row["split"]) == row["split"]
    from pinneapple_neural.lpm_pipeline import DesignSpec
    data = _heat_data(DesignSpec({"radius": 1.}, {"heater": 320.}, 99))
    inference = pp.lpm.case(data.spec, points=data.points, normals=data.normals, query=data.query)
    prediction = pp.lpm.predict(tmp_path, case=inference, device="cpu")
    assert prediction["mean"].shape == (len(data.query), 1)
    np.testing.assert_allclose(prediction["points_m"], data.query, atol=1e-6)
    assert prediction["units"] == ["K"]
    # Refit persisted data, without the simulator or a custom problem object.
    other = pp.lpm.fit(dataset=tmp_path / "dataset", out_dir=tmp_path / "refit", architecture="attention",
                       epochs=1, width=16, code=8, n_heads=2, attn_layers=1, device="cpu")
    assert other["family"] == "custom_heat"


def test_custom_import_validates_geometry_groups_and_data(tmp_path):
    from pinneapple_neural.lpm_pipeline import DesignSpec
    a = _heat_data(DesignSpec({"radius": 1.}, {"heater": 300.}, 0))
    b = _heat_data(DesignSpec({"radius": 1.2}, {"heater": 310.}, 1))
    manifest = pp.lpm.generate_dataset(_custom_problem(), tmp_path / "valid", cases=[a, b])
    assert manifest["n_geometries"] == 2 and manifest["n_designs"] == 2
    assert manifest["family"]["reference"]["provenance"] == "test-only manufactured field"
    wrong_id = pp.lpm.case(geometry={"radius": 1.}, operating={"heater": 310.}, geometry_id=1,
                           points=a.points, normals=a.normals, query=a.query, target=a.target)
    with pytest.raises(ValueError, match="Identical point clouds"):
        pp.lpm.generate_dataset(_custom_problem(), tmp_path / "leak", cases=[a, wrong_id])
    assert not (tmp_path / "leak" / "manifest.json").exists()
    invalid = pp.lpm.case(b.spec, points=b.points, normals=b.normals, query=b.query,
                          target=np.full_like(b.target, np.nan))
    with pytest.raises(ValueError, match="target must be finite"):
        pp.lpm.generate_dataset(_custom_problem(), tmp_path / "invalid", cases=[a, invalid])
    path = tmp_path / "valid" / manifest["designs"][0]["file"]
    with path.open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        pp.lpm.fit(dataset=tmp_path / "valid", out_dir=tmp_path / "tampered", epochs=1)


@pytest.mark.skipif(os.environ.get("PINNEAPPLE_TEST_PHYSICSNEMO_LPM") != "1",
                    reason="opt-in: requires compatible PhysicsNeMo runtime")
@pytest.mark.parametrize("architecture", ["physicsnemo_domino", "physicsnemo_geotransolver"])
def test_custom_problem_physicsnemo_surface_and_volume_rejection(tmp_path, architecture):
    pytest.importorskip("physicsnemo")
    result = pp.lpm.fit(_custom_problem(), simulate=lambda spec: _heat_data(spec, surface=True),
                        architecture=architecture, out_dir=tmp_path / "surface", n_geometries=4,
                        conditions_per_geometry=1, epochs=1, width=16, code=8, n_heads=2,
                        evidence_designs=1, batch_designs=1, device="cpu")
    assert result["architecture"] == architecture and np.isfinite(result["held_out_relative_l2"])
    with pytest.raises(ValueError, match="queries identical to surface points"):
        pp.lpm.fit(_custom_problem(), simulate=_heat_data, architecture=architecture,
                   out_dir=tmp_path / "interior", n_geometries=4, conditions_per_geometry=1, epochs=1)


def test_custom_physics_hook_uses_physical_query_coordinates(tmp_path):
    from pinneapple_neural.lpm_pipeline import CustomProblem

    observed_residuals = []

    class HeatProblem(CustomProblem):
        def field_residual(self, spec, points, field):
            # Manufactured relation, not a general PDE. The exact field has zero residual
            # only if the points are passed in metres, not normalized coordinates.
            residual = (field[:, 0] - spec.operating["heater"] - points[:, 0]) / 300.
            observed_residuals.append(float(np.abs(residual).max()))
            return residual

    desc = _custom_problem().describe()
    problem = HeatProblem.from_description(desc)
    run = pp.lpm.fit(problem, simulate=_heat_data, out_dir=tmp_path, epochs=1,
                     n_geometries=4, conditions_per_geometry=1, width=16, code=8,
                     n_heads=2, attn_layers=1, evidence_designs=1, device="cpu")
    assert run["gates"]["residual"] in ("passed", "failed")
    assert min(observed_residuals) < 1e-6
    assert run["gates"]["conservation"] == "not run"
    restored = pp.lpm.fit(dataset=tmp_path / "dataset", out_dir=tmp_path / "metadata-only", epochs=1,
                          width=16, code=8, n_heads=2, attn_layers=1, evidence_designs=1, device="cpu")
    assert restored["gates"]["residual"] == "not run"


def test_smart_surface_normals_and_backbone():
    from pinneapple_neural.lpm import _surface_normals

    points = torch.tensor([[0., 0., 0.], [0., 0., 0.01], [1., 0., 0.]])
    normals = torch.tensor([[0., 0., -1.], [0., 0., 1.], [1., 0., 0.]])
    order = [1, 0, 2, 1]
    torch.testing.assert_close(_surface_normals(points, normals, points[order]), normals[order])
    with pytest.raises(ValueError, match="smart_surface"):
        LargePhysicsModel(dim=3, n_fields=1, backbone="mlp", smart_surface=True)
