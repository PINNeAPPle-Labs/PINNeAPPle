"""The boundary-integral operator: the torch kernel against the numpy panel method, and one training step.

Everything runs on a synthetic cylinder — the one section whose inviscid solution is exact in closed form, so the tests
can assert on a value rather than on a shape.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pinneapple_simulation.pipelines.airfrans_benchmark import operator as op  # noqa: E402
from pinneapple_simulation.pipelines.airfrans_benchmark.panel import panel_flow, panel_influence  # noqa: E402

RADIUS = 0.5


def _circle_fixture(n_points: int = 600, seed: int = 0):
    """A cylinder of radius 0.5 in a unit freestream along x: contour, features and exact targets."""
    rng = np.random.default_rng(seed)
    angles = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
    contour = np.stack([RADIUS * np.cos(angles), RADIUS * np.sin(angles)], axis=1)
    radius = RADIUS + np.concatenate([np.zeros(64), rng.uniform(0.02, 1.5, n_points - 64)])
    theta = rng.uniform(0.0, 2.0 * math.pi, n_points)
    points = np.stack([radius * np.cos(theta), radius * np.sin(theta)], axis=1)
    points[:64] = contour
    sdf = radius - RADIUS
    normals = points / radius[:, None]
    surface = np.zeros(n_points)
    surface[:64] = 1.0
    freestream = np.tile([30.0, 0.0], (n_points, 1))
    features = np.concatenate([points, sdf[:, None], normals, surface[:, None], freestream], axis=1)
    first, second = contour, np.roll(contour, -1, axis=0)
    flow = panel_flow(first, second, np.array([30.0, 0.0]), points)
    targets = np.concatenate([flow["velocity"], flow["pressure"][:, None]], axis=1)
    return {"contour": contour, "features": features, "targets": targets, "points": points}

def test_the_torch_kernel_reproduces_the_numpy_panel_influence():
    case = _circle_fixture()
    first = torch.from_numpy(case["contour"])
    second = torch.roll(first, -1, dims=0)
    # the points off the contour: on a panel vertex the sheet's induced velocity is two-valued and rounding alone
    # decides which side the numpy evaluation lands on, so the identity is asserted where it is well defined
    query = torch.from_numpy(case["points"][64:184])
    sigma = torch.from_numpy(np.random.default_rng(1).normal(size=len(case["contour"])))
    gamma = torch.from_numpy(np.random.default_rng(2).normal(size=len(case["contour"])))
    velocity = op.source_vortex_velocity(query, first, second, sigma, gamma).numpy()
    source_u, source_v, vortex_u, vortex_v = panel_influence(case["points"][64:184], case["contour"],
                                                             np.roll(case["contour"], -1, axis=0))
    expected = np.stack([source_u @ sigma.numpy() + vortex_u @ gamma.numpy(),
                         source_v @ sigma.numpy() + vortex_v @ gamma.numpy()], axis=1)
    assert np.allclose(velocity, expected, atol=1e-6, rtol=1e-6)


def test_the_kernel_agrees_on_the_fluid_side_of_a_wall_node():
    """A wall node nudged off the contour is a point where both implementations are well defined and must agree."""
    case = _circle_fixture()
    first = torch.from_numpy(case["contour"])
    second = torch.roll(first, -1, dims=0)
    wall = case["points"][:64]
    normals = wall / np.linalg.norm(wall, axis=1)[:, None]
    nudged = wall + 1e-6 * normals
    sigma = torch.from_numpy(np.random.default_rng(4).normal(size=len(case["contour"])))
    gamma = torch.from_numpy(np.random.default_rng(5).normal(size=len(case["contour"])))
    velocity = op.source_vortex_velocity(torch.from_numpy(nudged), first, second, sigma, gamma).numpy()
    source_u, source_v, vortex_u, vortex_v = panel_influence(nudged, case["contour"],
                                                             np.roll(case["contour"], -1, axis=0))
    expected = np.stack([source_u @ sigma.numpy() + vortex_u @ gamma.numpy(),
                         source_v @ sigma.numpy() + vortex_v @ gamma.numpy()], axis=1)
    assert np.allclose(velocity, expected, atol=1e-5, rtol=1e-5)


def test_a_closed_vortex_sheet_induces_the_point_vortex_of_its_circulation():
    angles = np.linspace(0.0, 2.0 * math.pi, 400, endpoint=False)
    contour = np.stack([RADIUS * np.cos(angles), RADIUS * np.sin(angles)], axis=1)
    first = torch.from_numpy(contour)
    second = torch.roll(first, -1, dims=0)
    length = torch.linalg.vector_norm(second - first, dim=1)
    circulation = 2.5
    gamma = torch.full((len(contour),), circulation / float(length.sum()))
    sigma = torch.zeros(len(contour))
    distance = 3.0
    velocity = op.source_vortex_velocity(torch.tensor([[distance, 0.0]]), first, second, sigma, gamma).numpy()[0]
    # a closed vortex sheet of total circulation Γ is a point vortex: |u| = Γ/(2πr), and the sign is the sheet's own
    # orientation — the kernel uses the frame of panel_influence, whose normal is inward on a counter-clockwise contour
    assert abs(abs(velocity[1]) - circulation / (2.0 * math.pi * distance)) < 1e-3 * circulation / distance
    assert velocity[1] < 0.0
    assert abs(velocity[0]) < 1e-3 * circulation / distance


def test_the_untrained_operator_returns_the_panel_solution_and_no_slip_on_the_wall():
    """Zero strengths and a 2 % correction: the far field is the case's panel solution, the wall is exactly at rest."""
    from pinneapple_simulation.pipelines.airfrans_benchmark import panel_prior, point_features

    case = _circle_fixture()
    spec = op.OperatorSpec(panels=32, hidden=16, width=32, depth=1)
    model = op.BoundaryOperator(spec).eval()
    tokens = torch.from_numpy(op.segment_tokens(case["contour"], np.array([30.0, 0.0]), 30.0, 1.0))
    query = torch.from_numpy(point_features(case["features"], case["contour"]).astype(np.float32))
    prior = torch.from_numpy(panel_prior(case["features"], case["contour"], panels=32).astype(np.float32))
    first = torch.from_numpy(case["contour"]).float()
    second = torch.roll(first, -1, dims=0)
    with torch.no_grad():
        out = model(tokens, query, prior, first, second, torch.tensor([1.0, 0.0]))
    wall = torch.from_numpy(case["features"][:, 5] > 0.5)
    far = torch.from_numpy(np.abs(case["features"][:, 2]) > 0.02)
    assert out.shape == (len(query), 3) and torch.isfinite(out).all()
    assert float(torch.linalg.vector_norm(out[wall, :2], dim=1).max()) < 1e-6          # no slip, by construction
    assert float((out[far, :2] - prior[far, :2]).abs().max()) < 0.2                     # the panel solution, plus 2 %


def _write_store(root):
    names = ["case0", "case1", "case2"]
    for index, name in enumerate(names):
        case = _circle_fixture(seed=index)
        features = case["features"].astype(np.float32)
        np.savez_compressed(os.path.join(root, f"{name}.npz"), features=features,
                            targets=case["targets"].astype(np.float32),
                            airfoil_points=case["contour"].astype(np.float32),
                            airfoil_normals=np.zeros((len(case["contour"]), 2), np.float32),
                            case=np.array([name]), inlet_velocity=np.array([30.0], np.float32),
                            aoa_deg=np.array([0.0], np.float32), n_points=np.array([len(features)], np.int32))
    return names


def test_training_and_prediction_write_weights_and_the_four_native_arrays(tmp_path):
    root = tmp_path / "store"
    root.mkdir()
    names = _write_store(str(root))
    spec = op.OperatorSpec(panels=32, hidden=16, heads=2, boundary_layers=1, width=32, depth=1,
                           points_per_case=128, cases_per_step=1, epochs=2, wall_weight=1.0)
    record = op.train_operator(str(root), names[:2], names[2:], str(tmp_path / "run"), spec, device="cpu")
    assert len(record["history"]) == 2 and record["architecture"] == op.OPERATOR_ARCHITECTURE
    weights = tmp_path / "run" / "model.pt"
    assert record["weights_sha256"] == __import__("hashlib").sha256(weights.read_bytes()).hexdigest()
    assert json.loads((tmp_path / "run" / "training.json").read_text())["panels"] == 32
    entry = tmp_path / "entry"
    entry.mkdir()
    result = op.predict_operator(str(root), str(weights), names[2:], str(entry), chunk=128, device="cpu")
    assert result["cases"] == 1
    with np.load(entry / "predictions" / f"{names[2]}.npz") as data:
        assert data["velocity"].shape == (600, 2) and data["pressure"].shape == (600,)
        assert data["internal_points"].shape == (600, 2) and data["airfoil_points"].shape == (64, 2)
        assert np.isfinite(data["velocity"]).all() and np.isfinite(data["pressure"]).all()


def test_the_prior_sidecar_is_written_once_and_read_back_unchanged(tmp_path):
    from pinneapple_simulation.pipelines.airfrans_benchmark import panel_prior
    from pinneapple_simulation.pipelines.airfrans_benchmark.operator import _case_inputs

    root = tmp_path / "store"
    root.mkdir()
    names = _write_store(str(root))
    spec = op.OperatorSpec(panels=32)
    record = op.write_priors(str(root), names, spec, parallel=1)
    assert record["written"] == len(names) and not record["failures"]
    assert all(os.path.exists(op.prior_sidecar(str(root), name)) for name in names)
    again = op.write_priors(str(root), names, spec, parallel=1)      # a second call reuses what exists
    assert again["written"] == len(names)
    with np.load(root / f"{names[0]}.npz") as data:
        features, airfoil = np.asarray(data["features"], float), np.asarray(data["airfoil_points"], float)
    direct = panel_prior(features, airfoil, panels=32, wall_clearance=spec.wall_clearance)
    cached = _case_inputs(str(root), names[0], spec)["prior"]
    assert np.allclose(cached, direct, atol=1e-6)


def test_the_wall_store_slope_reaches_the_sample_and_supervises_the_readout(tmp_path):
    """The slope truth is per surface node, in the store's own order, and the loss reads it only on the wall."""
    from pinneapple_simulation.pipelines.airfrans_benchmark.operator import _case_inputs

    root = tmp_path / "store"
    root.mkdir()
    names = _write_store(str(root))
    wall_store = tmp_path / "wall-store"
    wall_store.mkdir()
    for index, name in enumerate(names):
        with np.load(root / f"{name}.npz") as data:
            size, wall = len(data["features"]), data["features"][:, 5] > 0.5
        slope = np.zeros((size, 2))
        slope[wall] = [1.5e-3 * (index + 1), -0.5e-3 * (index + 1)]
        np.savez_compressed(wall_store / f"{name}.npz", slope=slope, forces=np.zeros(3))
    spec = op.OperatorSpec(panels=32, wall_store=str(wall_store), slope_weight=1.0)
    item = _case_inputs(str(root), names[0], spec)
    with np.load(root / f"{names[0]}.npz") as data:
        wall = data["features"][:, 5] > 0.5
    assert np.allclose(item["slope"][wall], [1.5e-3, -0.5e-3])
    assert np.allclose(item["slope"][~wall], 0.0)
    small = op.OperatorSpec(panels=32, hidden=16, heads=2, boundary_layers=1, width=32, depth=1,
                            points_per_case=128, cases_per_step=1, epochs=2, wall_weight=1.0,
                            wall_store=str(wall_store), slope_weight=1.0)
    record = op.train_operator(str(root), names[:2], names[2:], str(tmp_path / "run"), small, device="cpu")
    assert record["slope_weight"] == 1.0 and np.isfinite(record["final_val_mse"])


def test_the_pool_path_samples_nodes_without_touching_the_panels(tmp_path):
    """The pool holds per-node rows and the case's own boundary separately; a sample must slice only the nodes."""
    root = tmp_path / "store"
    root.mkdir()
    names = _write_store(str(root))
    spec = op.OperatorSpec(panels=32, hidden=16, heads=2, boundary_layers=1, width=32, depth=1,
                           points_per_case=64, pool_points=256, cases_per_step=1, epochs=2, wall_weight=1.0)
    record = op.train_operator(str(root), names[:2], names[2:], str(tmp_path / "run"), spec, device="cpu")
    assert record["final_val_mse"] == record["final_val_mse"]      # finite
    assert record["history"][-1]["train"] < record["history"][0]["train"]


def test_a_sample_of_near_stagnation_wall_nodes_does_not_blow_the_slope_term_up(tmp_path):
    """The floor is the case's own scale: a sample whose median slope is near zero must not divide the loss by it."""
    root = tmp_path / "store"
    root.mkdir()
    names = _write_store(str(root))
    spec = op.OperatorSpec(panels=32)
    batch = op.case_tensors(str(root), names[0], spec, indices=np.arange(0, 200))
    batch["slope"] = torch.zeros_like(batch["slope"])          # every wall node at a stagnation point
    batch["wall"] = torch.ones_like(batch["wall"])
    batch["has_slope"] = torch.ones_like(batch["has_slope"])
    model = op.BoundaryOperator(op.OperatorSpec(panels=32, width=32, depth=1, hidden=16), query_features=11)
    model.spec = op.OperatorSpec(panels=32, slope_weight=0.5)
    loss = op._loss(model, batch)
    assert torch.isfinite(loss)
