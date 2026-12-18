"""Structural field workflow uses the existing FEA, CAE, dataset and surrogate APIs."""
import numpy as np
import torch

import pinneapple as pp


def _mesh(length):
    x = np.eye(4, 3, k=-1) * length
    model = pp.fea.FEModel(x, np.array([[0, 1, 2, 3]]), "C3D4",
                           pp.fea.Material("synthetic", E=2e9, nu=.25))
    u = x * np.array([.001, -.00025, -.00025])
    stress = np.tile([2e6, 0, 0, 0, 0, 0], (4, 1))
    # The x=0 face has zero x displacement and prescribed lateral contraction.
    step = pp.fea.Static(fix=[([0, 2, 3], 1), ([0], (2, 3))],
                         prescribed=[([2], 2, u[2, 1]), ([3], 3, u[3, 2])],
                         loads=[([1], (2e6 * length**2 / 6, 0., 0.))])
    result = pp.fea.Result(model, u=u, stress=stress)
    return pp.fea.to_cae(model, step, result, units="SI")


def test_existing_public_apis(tmp_path):
    assert "structural" not in pp._SUBMODULES
    assert "serialized_point_regressor" in pp.list_models()
    rep = pp.surrogate.representation("3d", "point_cloud")
    assert pp.surrogate.compatible("serialized_point_regressor", rep)[0]
    assert not pp.surrogate.compatible("serialized_point_regressor", pp.surrogate.representation("2d", "point_cloud"))[0]
    meshes = [_mesh(length) for length in (.7, 1., 1.3)]
    samples = [pp.cae.structural_field_sample(mesh, case_id=str(i), geometry_id=str(i))
               for i, mesh in enumerate(meshes)]
    data = pp.dataset.FieldDataset("structural", samples, {"train": ["0"], "val": ["1"], "test": ["2"]})
    data.validate_grouped_splits()
    net = pp.surrogate.fit(data, architecture="serialized_point_regressor", budget_seconds=20, seed=7,
                           workflow={"epochs": 1, "batch_size": 1, "device": "cpu",
                                     "model_options": {"width": 16, "heads": 4, "patch_size": 4, "depth": 1}})
    with torch.no_grad():
        pred = net.predict(pp.cae.structural_inputs(meshes[2])).detach().cpu().numpy()[0]
    assert pred.shape == samples[2].values.shape and np.isfinite(pred).all()
    path = net.save(tmp_path / "model.pt")
    restored = pp.surrogate.load(path)
    with torch.no_grad():
        again = restored.predict(pp.cae.structural_inputs(meshes[2])).detach().cpu().numpy()[0]
    np.testing.assert_allclose(again, pred, rtol=2e-5, atol=1e-6)
    assert "serialized_point_regressor" in [r["name"] for r in pp.arena.fieldbench.build_model_specs()]


def test_geometry_group_leakage():
    mesh = _mesh(1.)
    samples = [pp.cae.structural_field_sample(mesh, case_id=str(i), geometry_id=str(i)) for i in range(3)]
    data = pp.dataset.FieldDataset("leaked", samples, {"train": ["0"], "val": ["1"], "test": ["2"]})
    try:
        data.validate_grouped_splits()
    except ValueError as exc:
        assert "leakage" in str(exc)
    else:
        raise AssertionError("identical geometry must not cross partitions")
