"""Tiny public-facade train/predict round trip with analytic cases."""
import numpy as np

import pinneapple as pp
from pinneapple_arena.fieldbench import predict_field_model


def test_structural_facade_training_roundtrip():
    s = pp.structural
    assert pp.structure is not s
    material = s.Material(name="synthetic", properties={"young_modulus": 2., "poisson_ratio": .25},
                          units={"young_modulus": "GPa", "poisson_ratio": "1"})
    cases, results = [], {}
    for i, length in enumerate((.7, 1., 1.3)):
        x = np.eye(4, 3, k=-1) * length
        mesh = s.Mesh(x, [s.CellBlock("tetra", np.array([[0, 1, 2, 3]]))])
        u = x * np.array([.001, -.00025, -.00025])
        mask = np.broadcast_to(x[:, :1] == 0, x.shape).copy()
        forces = np.zeros_like(x)
        forces[1, 0] = 2e6 * length**2 / 6
        cid = str(i)
        cases.append(s.StructuralCase(cid, cid, mesh, "m", material, mask, np.where(mask, u, 0.), forces))
        results[cid] = s.StructuralResult(u, np.tile([2e6, 0, 0, 0, 0, 0], (4, 1)))
    splits = {"train": ["0"], "val": ["1"], "test": ["2"]}
    data = s.dataset(cases, results, splits)
    assert data["0"].extra.shape == (4, 11)
    net, _ = s.fit(cases, results, splits, epochs=1, batch_size=1, device="cpu", seed=7,
                   model_options={"width": 16, "heads": 4, "patch_size": 4, "depth": 1})
    got = s.predict(net, cases[2]).channels()
    expected = predict_field_model(net, data, ["2"], device="cpu", uses_parts=False, uses_extra=True)[0]
    assert got.shape == (4, 9) and np.isfinite(got).all()
    np.testing.assert_allclose(got, expected, rtol=2e-5, atol=1e-6)
