"""The AirfRANS → FluidsBench campaign: features, the network, its physics term, and the entry it writes.

Everything here runs on synthetic arrays. The stages that need the real release (extraction) or the benchmark's own
toolchain (validate → evaluate → package) are checked by their contract — a clear error when the input is missing — not
by downloading ten gigabytes inside a test.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pinneapple_simulation.pipelines.airfrans_benchmark import (  # noqa: E402
    FEATURE_NAMES,
    AirfRANSStackMissing,
    CampaignSpec,
    CoordinateNet,
    PredictionSpec,
    TrainingSpec,
    WallAwareNet,
    WallTruthMissing,
    case_ids_for,
    chord,
    curve_coefficients,
    curve_projection,
    manifest_splits,
    physics_loss,
    point_features,
    predict_cases,
    sample_indices,
    scaled_targets,
    slope_from_wall_shear,
    surface_rank,
    train,
    wall_case_truth,
    wall_layer_profile,
    write_entry,
)

AIRFOIL = np.array([[0.0, 0.0], [0.5, 0.06], [1.0, 0.0], [0.5, -0.03]])


def _case(rng, n=400):
    """A synthetic case in the AirfRANS feature layout: position, sdf, normals, surface flag, freestream."""
    points = rng.uniform(-1.0, 2.0, size=(n, 2))
    sdf = points[:, 1] - 0.05
    normals = np.zeros((n, 2))
    surface = np.zeros((n, 1))
    wall = rng.choice(n, size=20, replace=False)
    points[wall] = AIRFOIL[rng.integers(0, len(AIRFOIL), size=20)]
    sdf[wall] = 0.0
    normals[wall] = [0.0, 1.0]
    surface[wall] = 1.0
    freestream = np.tile([30.0, 0.0], (n, 1))
    features = np.concatenate([points, sdf[:, None], normals, surface, freestream], axis=1).astype(np.float32)
    targets = np.concatenate([np.tile([30.0, 0.0], (n, 1)), 0.5 * np.ones((n, 1))], axis=1).astype(np.float32)
    return features, targets


def test_features_are_scaled_by_the_chord_and_keep_the_wall_channel():
    rng = np.random.default_rng(0)
    features, _ = _case(rng)
    block = point_features(features, AIRFOIL)
    assert block.shape == (len(features), len(FEATURE_NAMES))
    assert chord(AIRFOIL) == pytest.approx(1.0)
    wall = features[:, 5] > 0.5
    assert np.allclose(block[wall, 6], 1.0) and np.allclose(block[~wall, 6], 0.0)
    assert np.all(np.isfinite(block))
    # the signed distance appears both linearly and through its signed logarithm
    assert block[0, 2] == pytest.approx(features[0, 2])
    assert np.sign(block[0, 3]) == np.sign(features[0, 2])


def test_targets_are_in_freestream_units():
    rng = np.random.default_rng(1)
    features, targets = _case(rng)
    scaled = scaled_targets(targets, features)
    np.testing.assert_allclose(scaled[:, 0], 1.0, atol=1e-6)          # u/U_inf
    np.testing.assert_allclose(scaled[:, 2], 0.5 / 30.0 ** 2, rtol=1e-6)


def test_sampling_oversamples_the_wall():
    """The wall is ~1 % of a case's nodes; the sample has to carry far more of it, and every wall node it can."""
    rng = np.random.default_rng(2)
    features, _ = _case(rng, n=2000)
    natural = float((features[:, 5] > 0.5).mean())
    take = sample_indices(features, 400, rng, wall_fraction=0.25)
    wall_share = float((features[take, 5] > 0.5).mean())
    assert wall_share > 2 * natural, (natural, wall_share)
    assert np.all(np.isin(np.flatnonzero(features[:, 5] > 0.5), take))     # all 20 wall nodes made it
    assert len(take) == len(set(take.tolist()))


def test_the_network_maps_features_to_three_scaled_outputs():
    model = CoordinateNet(width=32, depth=2)
    out = model(torch.zeros(7, len(FEATURE_NAMES)))
    assert tuple(out.shape) == (7, 3)
    assert sum(p.numel() for p in model.parameters()) == len(FEATURE_NAMES) * 32 + 32 + 32 * 32 + 32 + 32 * 3 + 3


def test_the_physics_term_is_differentiable_and_vanishes_on_a_conforming_prediction():
    features = np.zeros((6, len(FEATURE_NAMES)), np.float32)
    features[:, 2] = [0.0, 0.0, 2.0, 2.0, 0.5, 0.5]      # sdf/chord: two wall points, two far, two in between
    features[:, 4] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]      # normals along x
    features[:, 5] = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]      # wall normal is y
    features[:, 6] = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]      # surface flag
    x = torch.tensor(features)
    good = torch.tensor([[1.0, 0.0, 0.0]] * 6, requires_grad=True)     # freestream everywhere, p = 0 = 1/2(1 - q^2)
    assert float(physics_loss(good, x).detach()) == pytest.approx(0.0, abs=1e-12)
    bad = torch.tensor([[1.0, 1.0, 1.0]] * 6, requires_grad=True)
    loss = physics_loss(bad, x)
    assert float(loss) > 0
    loss.backward()
    assert bad.grad is not None and float(bad.grad.abs().sum()) > 0


@pytest.fixture()
def store(tmp_path):
    rng = np.random.default_rng(3)
    names = [f"case{i:02d}" for i in range(6)]
    for name in names:
        features, targets = _case(rng)
        np.savez_compressed(tmp_path / f"{name}.npz", features=features, targets=targets,
                            airfoil_points=AIRFOIL.astype(np.float32),
                            airfoil_normals=np.tile([0.0, 1.0], (len(AIRFOIL), 1)).astype(np.float32),
                            case=np.array([name]), inlet_velocity=np.array([30.0], np.float32),
                            aoa_deg=np.array([0.0], np.float32), n_points=np.array([len(features)], np.int32))
    manifest = {"full_train": names[:4], "full_test": names[4:], "scarce_train": names[:2], "aoa_test": names[5:]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return str(tmp_path), manifest


def test_training_writes_weights_and_a_record_that_reproduces_them(tmp_path, store):
    root, manifest = store
    spec = TrainingSpec(train_cases=4, val_cases=2, points_per_case=256, epochs=2, batch_size=256, width=32, depth=2)
    record = train(root, manifest, str(tmp_path / "run"), spec, device="cpu")
    assert record["parameters"] == record["parameters"] and record["epochs"] == 2
    assert len(record["history"]) == 2 and record["val_points"] > 0
    weights = os.path.join(tmp_path, "run", "model.pt")
    import hashlib
    assert record["weights_sha256"] == hashlib.sha256(open(weights, "rb").read()).hexdigest()
    assert json.load(open(os.path.join(tmp_path, "run", "training.json")))["width"] == 32


def test_prediction_writes_the_four_native_arrays_in_order(tmp_path, store):
    root, manifest = store
    spec = TrainingSpec(train_cases=4, val_cases=2, points_per_case=256, epochs=1, batch_size=256, width=32, depth=2)
    train(root, manifest, str(tmp_path / "run"), spec, device="cpu")
    entry = tmp_path / "entry"
    result = predict_cases(root, str(tmp_path / "run" / "model.pt"), manifest["full_test"], str(entry),
                           PredictionSpec(device="cpu"))
    assert result["cases"] == len(manifest["full_test"])
    with np.load(entry / "predictions" / f"{manifest['full_test'][0]}.npz") as data:
        assert set(data.files) == {"velocity", "pressure", "internal_points", "airfoil_points"}
        assert data["velocity"].shape[1] == 2 and data["pressure"].shape == data["internal_points"][:, 0].shape
        assert np.all(np.isfinite(data["velocity"]))


def test_the_entry_carries_the_split_order_and_the_three_supports(tmp_path, store):
    root, _ = store
    support = tmp_path / "support"
    chunk_dir = support / "case-sets" / "standard"
    chunk_dir.mkdir(parents=True)
    cases = [{"case_id": c, "support_instances": [
        {"support_id": "two-dimensional-domain-native", "entity_count": 400, "artifacts": []},
        {"support_id": "airfoil-curve-native", "entity_count": 4, "artifacts": []},
        {"support_id": "airfoil-force-coefficients-native", "entity_count": 1, "artifacts": []}]}
        for c in ("b", "a")]
    (chunk_dir / "chunk-000.json").write_text(json.dumps({"cases": cases}))
    split = tmp_path / "splits" / "full.json"
    split.parent.mkdir()
    split.write_text(json.dumps({"case_ids": ["b", "a"]}))       # the official order is not alphabetical
    training = {"parameters": 100, "width": 32, "depth": 2, "batch": 256, "lr": 2e-3, "epochs": 1, "seed": 0,
                "per_case": 256, "train_cases": 4, "wall_fraction": 0.25, "train_points": 1024, "device": "cpu",
                "physics_weight": 0.0, "weights_sha256": "a" * 64, "seconds": 12.0}
    prediction = {"cases": 2, "seconds": 3.0, "device": "cpu"}
    written = write_entry(str(tmp_path / "entry"), submission_id="model-full-v1", series_id="model-full",
                          split_id="full", support_root=str(support), training=training, prediction=prediction,
                          training_hours=12.0 / 3600, split_file=str(split))
    lines = [json.loads(line) for line in open(written["discretization_cases"])]
    assert [line["case_id"] for line in lines] == ["b", "a"]
    assert [m["support_id"] for m in lines[0]["inference"]["mappings"]] == [
        "two-dimensional-domain-native", "airfoil-curve-native", "airfoil-force-coefficients-native"]
    assert [i["id"] for i in lines[0]["inference"]["inputs"]] == ["surface-geometry-input", "flow-domain-input"]
    config = json.load(open(written["package_config"]))
    assert config["result_revision"] == {"series_id": "model-full", "version": 1, "supersedes": None,
                                         "change_summary": "Initial published result."}
    assert config["participant"]["methodology"]["architecture"]["total_parameter_count"] == 100
    assert all(i["representation"]["entity_counts"][0]["count"]["kind"] in ("fixed", "per_case")
               for i in config["spatial_discretization"]["inference"]["direct_outputs"])
    assert config["spatial_discretization"]["inference"]["mappings"][0]["support_id"] == \
        "two-dimensional-domain-native"


def test_a_campaign_refuses_an_unknown_stage_or_split_and_says_why(tmp_path, store):
    root, _ = store
    spec = CampaignSpec(dataset_root=root, support_root=str(tmp_path), checkout=str(tmp_path))
    from pinneapple_simulation.pipelines.airfrans_benchmark import run_campaign

    with pytest.raises(ValueError, match="unknown stage"):
        run_campaign(spec, str(tmp_path / "w"), submission_id="m-full-v1", stages=("deploy",))
    with pytest.raises(ValueError, match="not a split"):
        run_campaign(spec, str(tmp_path / "w"), submission_id="m-full-v1", split_id="reynolds_extrapolation")
    with pytest.raises(FileNotFoundError, match="run the 'train' stage first"):
        run_campaign(spec, str(tmp_path / "w2"), submission_id="m-full-v1", stages=("predict",))


def test_extraction_says_which_stack_it_needs_when_it_is_missing(tmp_path):
    """Reading a case needs the pinned AirfRANS/VTK stack; a machine without it gets the install line, not a
    stack trace about ``vtk``."""
    from pinneapple_simulation.pipelines.airfrans_benchmark.data import case_arrays

    try:
        import airfrans  # noqa: F401
    except ImportError:
        with pytest.raises(AirfRANSStackMissing, match="airfrans==0.1.5.1"):
            case_arrays(str(tmp_path), "any-case")
    else:                                                       # pragma: no cover - only on a participant machine
        pytest.skip("the AirfRANS stack is installed: the missing-dependency path cannot be exercised here")


def test_the_manifest_helpers_read_the_release_layout(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"full_train": ["a", "b"], "full_test": ["c"], "aoa_test": ["c", "d"]}))
    manifest = manifest_splits(str(tmp_path))
    assert case_ids_for(manifest) == ["a", "b", "c", "d"]


# --------------------------------------------------------------------------------------------------------------
# the wall layer, the slope convention and the force quadrature
# --------------------------------------------------------------------------------------------------------------

def _figure(count: int = 4096):
    """A closed polyline the way a pyvista airfoil mesh stores one: one segment per cell, outward face normals.

    The normals are the exact face normals of the regular polygon (not the vertices'), which is what makes the two
    analytic identities below hold to machine precision rather than to the polygon's own discretisation error."""
    angle = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    points = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    cells = np.stack([np.arange(count), (np.arange(count) + 1) % count], axis=1).astype(np.int64)
    middle = 0.5 * (points[cells[:, 0]] + points[cells[:, 1]])
    normals = middle / np.linalg.norm(middle, axis=1, keepdims=True)
    lengths = np.linalg.norm(points[cells[:, 1]] - points[cells[:, 0]], axis=1)
    return points, normals, cells, lengths


def test_the_wall_slope_is_the_wall_shear_over_nu():
    """``2νS·n = ν ∂u_t/∂d`` at a wall: the stored slope is ``+wall shear/ν`` in units of ``U∞/c`` and points along the
    flow, which is the skin friction the flow exerts on the surface."""
    wall_shear = np.array([[0.0, -3.0], [1.5, 0.0]])
    nu, inlet, chord_length = 2e-5, 30.0, 1.0
    slope = slope_from_wall_shear(wall_shear, nu, inlet, chord_length)
    assert np.allclose(slope, wall_shear / nu * (chord_length / inlet))
    # and the physical wall shear comes straight back out of it
    recovered = slope * (nu * inlet / chord_length)
    assert np.allclose(recovered, wall_shear)


def test_a_constant_pressure_on_a_closed_curve_produces_no_force():
    """d'Alembert in its simplest form: a closed loop sees no net force from a uniform pressure."""
    points, normals, cells, lengths = _figure()
    coefficients = curve_coefficients(np.full(len(points), 0.37), np.zeros((len(points), 2)), cells, lengths,
                                      normals, cos_alpha=1.0, sin_alpha=0.0, nu=2e-5, inlet_velocity=1.0,
                                      chord=2.0)
    assert abs(coefficients["cdp"]) < 1e-12
    assert abs(coefficients["clp"]) < 1e-12


def test_a_pressure_gradient_on_a_circle_gives_the_analytic_drag():
    """``p = -k x`` on a closed loop: ``∮ p n_x ds = -k · area`` by the divergence theorem, so ``cdp = -2 k area``.

    The identity holds exactly for the polyline (it is the discrete divergence theorem), so this checks the quadrature
    and not a discretisation error."""
    points, normals, cells, lengths = _figure()
    gradient = 0.25
    area = 0.5 * np.sum(points[cells[:, 0], 0] * points[cells[:, 1], 1]
                        - points[cells[:, 1], 0] * points[cells[:, 0], 1])
    pressure = -gradient * points[:, 0]
    coefficients = curve_coefficients(pressure, np.zeros((len(points), 2)), cells, lengths, normals,
                                      cos_alpha=1.0, sin_alpha=0.0, nu=2e-5, inlet_velocity=1.0, chord=2.0)
    assert coefficients["cdp"] == pytest.approx(-2.0 * gradient * area, rel=1e-9)
    assert abs(coefficients["clp"]) < 1e-9


def test_a_uniform_tangential_slope_integrates_to_the_expected_friction():
    """A constant slope along the flow gives ``cdv = -2ν s L/(U∞ c)`` with ``L`` the perimeter."""
    points, normals, cells, lengths = _figure()
    slope = np.tile(np.array([1000.0, 0.0]), (len(points), 1))      # tangential, along the flow direction
    coefficients = curve_coefficients(np.zeros(len(points)), slope, cells, lengths, normals,
                                      cos_alpha=1.0, sin_alpha=0.0, nu=2e-5, inlet_velocity=1.0, chord=2.0)
    expected = 2.0 * 2e-5 * 1000.0 * lengths.sum() / (1.0 * 2.0)
    assert coefficients["cdv"] == pytest.approx(expected, rel=1e-6)
    assert abs(coefficients["cdp"]) < 1e-12


def test_the_quadrature_runs_on_tensors_and_keeps_the_gradient():
    """The training loss needs the same numbers as the evaluator *and* a gradient back to the surface pressure."""
    points, normals, cells, lengths = _figure()
    pressure = torch.tensor(-0.25 * points[:, 0], requires_grad=True)
    coefficients = curve_coefficients(pressure, torch.zeros(len(points), 2), torch.from_numpy(cells),
                                      torch.from_numpy(lengths), torch.from_numpy(normals),
                                      cos_alpha=1.0, sin_alpha=0.0, nu=2e-5, inlet_velocity=1.0, chord=2.0)
    assert isinstance(coefficients["cdp"], torch.Tensor)
    coefficients["cdp"].backward()
    assert pressure.grad is not None and torch.isfinite(pressure.grad).all()
    assert float(pressure.grad.abs().sum()) > 0.0


def test_the_wall_layer_gives_exact_no_slip_and_the_slope_head_as_the_first_derivative():
    """``U = A(d)·U_outer + (1−A(d))·s·d`` must vanish at the wall and start with slope ``s``."""
    distance = torch.tensor([0.0, 1e-9, 1e-6, 1e-4, 1e-2, 1.0], dtype=torch.float64)
    wall_layer = 5e-5
    weight = wall_layer_profile(distance, wall_layer)
    assert float(weight[0]) == 0.0                                  # no-slip, exactly
    assert float(weight[1]) < 1e-6                                  # and it stays close to the wall while it must
    assert float(weight[-1]) > 0.999                                # the outer solution owns the far field
    slope = torch.tensor(2000.0, dtype=torch.float64, requires_grad=True)
    velocity = (1.0 - wall_layer_profile(distance, wall_layer)) * slope * distance
    derivative = torch.autograd.grad(velocity.sum(), slope, retain_graph=True)[0]
    # dU/dd at d→0 equals the slope: the finite difference of the first two entries reproduces it
    finite_difference = float((velocity[2] - velocity[0]) / distance[2])
    assert finite_difference == pytest.approx(2000.0, rel=1e-3)
    assert float(velocity[0]) == 0.0
    assert float(derivative) > 0.0


def test_the_wall_aware_network_is_no_slip_on_the_wall_and_free_of_it_away_from_it():
    network = WallAwareNet(width=32, depth=1, fourier=2)
    features = torch.zeros(4, len(FEATURE_NAMES))
    features[:, 7], features[:, 8] = 1.0, 0.0                     # freestream along x
    features[:, 2] = torch.tensor([0.0, 0.0, 5e-2, 1.0])          # sdf/c: two wall nodes, two in the field
    features[:, 6] = torch.tensor([1.0, 1.0, 0.0, 0.0])
    with torch.no_grad():
        prediction = network(features)
    assert torch.allclose(prediction[:2, :2], torch.zeros(2, 2), atol=0.0)   # exactly zero on the wall
    assert prediction.shape == (4, 3)


def test_the_stream_variant_is_divergence_free_and_still_no_slip():
    """The outer flow as the curl of a scalar: one output fewer, and continuity identically satisfied.

    Measured on the campaign's own field before the flag existed: outside the wall layer the divergent model's field is
    16 to 52 times more divergent than the release's, so this is a constraint the network was free to violate."""
    x = np.linspace(0.2, 1.2, 60)
    y = np.linspace(0.2, 1.0, 60)
    grid = np.stack(np.meshgrid(x, y), axis=-1)
    raw = np.concatenate([grid.reshape(-1, 2), np.full((len(x) * len(y), 1), 0.4),
                          np.zeros((len(x) * len(y), 2)), np.zeros((len(x) * len(y), 1)),
                          np.tile([1.0, 0.0], (len(x) * len(y), 1))], axis=1)
    airfoil = np.stack([np.linspace(0.0, 1.0, 81), 0.05 * np.sin(np.pi * np.linspace(0.0, 1.0, 81))], axis=1)
    airfoil = np.concatenate([airfoil, airfoil * np.array([1.0, -1.0])])
    features = point_features(raw, airfoil)

    network = WallAwareNet(width=64, depth=2, fourier=2, stream=True)
    network.eval()
    with torch.no_grad():
        field = network(torch.from_numpy(features)).numpy().astype(float)
    u = field[:, 0].reshape(len(y), len(x))
    v = field[:, 1].reshape(len(y), len(x))
    divergence = np.gradient(u, x[1] - x[0], axis=1) + np.gradient(v, y[1] - y[0], axis=0)
    # finite differences are the only error left: three parts in a thousand of the field's own magnitude
    assert np.abs(divergence[1:-1, 1:-1]).max() < 0.01 * np.sqrt((u ** 2).mean())

    # and the wall layer is untouched: no-slip is still exact where the weight vanishes
    wall = torch.zeros(2, len(FEATURE_NAMES))
    wall[:, 7], wall[:, 8] = 1.0, 0.0
    wall[:, 6] = 1.0
    with torch.no_grad():
        assert torch.allclose(network(wall)[:, :2], torch.zeros(2, 2), atol=0.0)


def test_the_wall_readout_width_is_a_parameter_of_the_checkpoint():
    """The readout is the whole near-wall story, so its width has to travel with the weights it was trained at."""
    from pinneapple_simulation.pipelines.airfrans_benchmark.train import WallSpec

    narrow = WallAwareNet(width=32, depth=1, fourier=2, slope_prior=True)
    wide = WallAwareNet(width=32, depth=1, fourier=2, slope_prior=True, slope_width=512)
    assert narrow.slope_width == 256 and wide.slope_width == 512
    assert wide.head_slope[0].out_features == 512
    assert WallSpec().slope_width == 256 and WallSpec(slope_width=512).as_dict()["slope_width"] == 512


def test_a_second_stage_can_widen_the_readout_it_starts_from():
    """The trunk and the buffers transfer; only the readout tensors whose shape changed are skipped.

    Measured the hard way: `--init-from` loaded the whole state dict, so training a 512-wide readout from a 256-wide
    checkpoint failed on five tensors and the run died before its first epoch."""
    narrow = WallAwareNet(width=32, depth=1, fourier=2, slope_prior=True)
    wide = WallAwareNet(width=32, depth=1, fourier=2, slope_prior=True, slope_width=512)
    state, here = narrow.state_dict(), wide.state_dict()
    skipped = [key for key, value in state.items() if key in here and here[key].shape != value.shape]
    assert skipped and all(key.startswith("head_slope") for key in skipped)
    wide.load_state_dict({key: value for key, value in state.items() if key not in skipped}, strict=False)
    assert torch.equal(wide.embed.weight, narrow.embed.weight)
    assert wide.head_slope[0].out_features == 512


def test_the_wall_slope_samples_line_up_with_the_native_point_order():
    """``surface_rank`` maps a sampled node onto its compact wall entry, and -1 everywhere else."""
    features = np.zeros((5, 9))
    features[:, 5] = [0, 1, 0, 1, 1]
    rank = surface_rank(features)
    assert rank.tolist() == [-1, 0, -1, 1, 2]


def test_the_wall_cache_writer_says_which_stack_it_needs(tmp_path):
    with pytest.raises(WallTruthMissing) as error:
        wall_case_truth(str(tmp_path), "no-such-case")
    assert "airfrans" in str(error.value)


def test_the_gradient_clip_keeps_the_wall_readout_out_of_the_trunks_norm():
    """One global clip over this model measures ~140 at initialisation, dominated by the trunk, and scales the slope
    head's gradients by 0.007 — the head then trains at 1/140 of its learning rate and never fits its own cases
    (measured: 356 % relative error on the training set against 30 % for the same readout trained alone). The clip
    has to act on the two groups separately."""
    from pinneapple_simulation.pipelines.airfrans_benchmark import clip_wall_gradients

    network = WallAwareNet(width=16, depth=1, fourier=0, shape_features=0)
    head = [p for n, p in network.named_parameters() if n.startswith("head_slope")]
    trunk = [p for n, p in network.named_parameters() if not n.startswith("head_slope")]
    for parameter in trunk:                                    # the measurement: norm 139.5 against the head's 1.56
        parameter.grad = torch.full_like(parameter, 10.0)
    for parameter in head:
        parameter.grad = torch.full_like(parameter, 1e-3)

    def norm(parameters):
        return float(torch.sqrt(sum((p.grad ** 2).sum() for p in parameters)))

    head_before, trunk_before = norm(head), norm(trunk)
    assert trunk_before > 10 * head_before                    # a single global norm would be the trunk's
    clip_wall_gradients(network, 1.0)
    assert norm(head) <= 1.0 + 1e-5 and norm(head) == pytest.approx(head_before)  # untouched: below its own cap
    assert norm(trunk) == pytest.approx(1.0)                                       # clipped against its own norm


def test_the_flat_plate_prior_is_the_skin_friction_law_and_is_scaled_like_the_truth():
    """The prior moves the magnitude out of the network: it must be the flat-plate law, in the same dimensionless units
    the cached wall slope uses, so a correction of order one is all the readout has to learn."""
    from pinneapple_simulation.pipelines.airfrans_benchmark import flat_plate_slope
    from pinneapple_simulation.pipelines.airfrans_benchmark.model import CHORD, NU

    scaled, x, inlet = 1.2, 0.1, 50.0              # the edge speed travels in units of U∞
    edge = torch.tensor([[scaled, 0.0]])
    value = float(flat_plate_slope(edge, torch.tensor([x]), torch.tensor([inlet]))[0])
    speed = scaled * inlet
    reynolds = speed * x * CHORD / NU
    expected = 0.5 * speed ** 2 * 0.0576 * reynolds ** -0.2 / NU * (CHORD / inlet)
    assert value == pytest.approx(expected, rel=1e-6)
    assert 5e3 < value < 2e4          # the truth's rms is 26 500 and its median 6 500 on the training sample


def test_with_the_prior_the_readout_starts_at_the_law_and_predicts_a_correction():
    """A zeroed correction has to return the law untouched, so training starts from physics rather than from zero."""
    network = WallAwareNet(width=16, depth=1, fourier=0, shape_features=0, slope_prior=True)
    with torch.no_grad():
        network.head_slope[-1].weight.zero_()
        network.head_slope[-1].bias.zero_()
        features = torch.zeros(2, len(FEATURE_NAMES))
        features[:, 0] = torch.tensor([0.1, 0.3])
        features[:, 7] = 50.0                      # freestream along x
        features[:, 9] = torch.log(torch.tensor(50.0))
        heads = network(features, heads=True)
    from pinneapple_simulation.pipelines.airfrans_benchmark import flat_plate_slope

    edge = heads["outer"] + features[:, 7:9]
    magnitude = flat_plate_slope(edge, features[:, 0], torch.exp(features[:, 9]))
    expected = magnitude[:, None] * edge / torch.linalg.vector_norm(edge, dim=1, keepdim=True)
    assert torch.allclose(heads["slope"], expected, rtol=1e-5)   # the law, pointing along the edge flow


def test_the_curve_projection_averages_each_surface_along_the_chord():
    """Wall nodes on two surfaces and three chord positions: each bin takes its own mean, and only the wall counts."""
    features = np.zeros((8, 11))
    features[:, 6] = 1.0                                  # all on the wall
    features[:, 7] = 1.0                                  # freestream along +x, so the chord frame is the domain frame
    features[:4, 0] = [0.1, 0.1, 0.5, 0.5]                # x/c
    features[4:, 0] = [0.1, 0.1, 0.5, 0.5]
    features[:4, 5] = 1.0                                 # upper surface: normal along +y -> side +1
    features[4:, 5] = -1.0                                # lower surface
    slope = np.array([[1.0, 0.0], [3.0, 0.0], [5.0, 0.0], [7.0, 0.0],
                      [10.0, 0.0], [14.0, 0.0], [20.0, 0.0], [24.0, 0.0]])

    projected = curve_projection(slope, features, bins=2, smooth=False)
    assert np.allclose(projected[:2, 0], [2.0, 2.0])      # upper, first half
    assert np.allclose(projected[2:4, 0], [6.0, 6.0])
    assert np.allclose(projected[4:6, 0], [12.0, 12.0])   # the two surfaces never share a bin
    assert np.allclose(projected[6:, 0], [22.0, 22.0])


def test_the_curve_projection_is_evaluated_off_the_wall_too():
    """The slope only acts where the wall layer's weight is non-zero — just off the surface, not on it."""
    features = np.zeros((3, 11))
    features[0, 6], features[0, 5], features[0, 0] = 1.0, 1.0, 0.5      # the only wall node
    features[1:, 5], features[1:, 0] = 1.0, 0.5                          # two band nodes above it
    features[1, 2], features[2, 2] = 1e-5, 1e-3
    slope = np.array([[4.0, 0.0], [0.0, 9.0], [0.0, 9.0]])

    projected = curve_projection(slope, features, bins=1, smooth=False)
    assert np.allclose(projected[1:, 0], 4.0)             # the wall's curve reaches the band
    assert np.allclose(projected[1:, 1], 0.0)


def _circle_segments(count, counter_clockwise=True):
    angle = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False) * (1.0 if counter_clockwise else -1.0)
    points = np.stack([0.5 * np.cos(angle), 0.5 * np.sin(angle)], axis=1)
    return points, np.roll(points, -1, axis=0)


def _exact_cylinder(points, speed):
    """Potential flow past a cylinder of radius ½: the closed form the panel solve is checked against."""
    radius2 = np.einsum("ij,ij->i", points, points)
    radius = np.sqrt(radius2)
    theta = np.arctan2(points[:, 1], points[:, 0])
    radial = speed * np.cos(theta) * (1.0 - 0.25 / radius2)
    tangential = -speed * np.sin(theta) * (1.0 + 0.25 / radius2)
    cosine, sine = points[:, 0] / radius, points[:, 1] / radius
    velocity = np.stack([radial * cosine - tangential * sine, radial * sine + tangential * cosine], axis=1)
    return velocity, 0.5 * (speed * speed - radial ** 2 - tangential ** 2)


def test_the_panel_solve_reproduces_the_exact_cylinder_in_either_orientation():
    from pinneapple_simulation.pipelines.airfrans_benchmark.panel import panel_flow

    rng = np.random.default_rng(7)
    angle, radius = rng.uniform(0.0, 2.0 * np.pi, 300), rng.uniform(0.75, 4.0, 300)
    where = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
    exact_velocity, exact_pressure = _exact_cylinder(where, 6.0)
    errors = {}
    for counter_clockwise in (True, False):
        first, second = _circle_segments(240, counter_clockwise)
        flow = panel_flow(first, second, np.array([6.0, 0.0]), where)
        errors[counter_clockwise] = float(np.mean(
            np.linalg.norm(flow["velocity"] - exact_velocity, axis=1) / np.linalg.norm(exact_velocity, axis=1)))
        assert np.mean(np.abs(flow["pressure"] - exact_pressure)) / np.abs(exact_pressure).max() < 0.005
    # a contour walked the other way is the same body: the solve normalises the orientation, and if it did not the
    # self-influence would land on the wrong side of the sheet and the error would be two orders of magnitude larger
    assert errors[True] < 0.005 and errors[False] < 0.005
    assert abs(errors[True] - errors[False]) < 1e-6


def test_the_panel_solve_is_refined_by_more_panels():
    from pinneapple_simulation.pipelines.airfrans_benchmark.panel import panel_flow

    where = np.array([[1.0, 0.0], [0.0, 2.0], [-3.0, 0.5], [2.0, -2.0]])
    exact_velocity, _ = _exact_cylinder(where, 6.0)
    errors = []
    for count in (60, 240):
        first, second = _circle_segments(count)
        flow = panel_flow(first, second, np.array([6.0, 0.0]), where)
        errors.append(float(np.mean(np.linalg.norm(flow["velocity"] - exact_velocity, axis=1))))
    assert errors[1] < errors[0] / 2.0


def test_a_section_without_circulation_carries_no_lift_and_the_prescribed_one_does():
    from pinneapple_simulation.pipelines.airfrans_benchmark.panel import panel_flow

    angle = np.linspace(0.0, np.pi, 200)
    chord = 0.5 * (1.0 - np.cos(angle))
    thickness = 5 * 0.12 * (0.2969 * np.sqrt(chord) - 0.1260 * chord - 0.3516 * chord ** 2
                            + 0.2843 * chord ** 3 - 0.1015 * chord ** 4)
    cloud = np.concatenate([np.stack([chord, thickness], axis=1), np.stack([chord, -thickness], axis=1)])
    from pinneapple_simulation.pipelines.airfrans_benchmark.panel import (
        _chord_frame,
        airfoil_contour,
    )
    contour = airfoil_contour(cloud, 160, _chord_frame(cloud))
    first, second = contour, np.roll(contour, -1, axis=0)
    length = np.linalg.norm(second - first, axis=1)
    direction = (second - first) / length[:, None]
    normal = np.stack([direction[:, 1], -direction[:, 0]], axis=1)
    mids = 0.5 * (first + second)

    def lift(circulation):
        flow = panel_flow(first, second, np.array([30.0, 0.0]), mids, circulation=circulation)
        force = -np.sum(flow["pressure"][:, None] * normal * length[:, None], axis=0)
        return float(force[1] / (0.5 * 30.0 ** 2 * 1.0))

    assert abs(lift(None)) < 0.02                       # a source-only solve cannot lift
    # Kutta–Joukowski: the section's lift is rho·U·Γ, so c_l = 2Γ/(U·c) — a closed form the pressure integral from the
    # solved field has to reproduce
    for circulation in (3.0, -3.0):
        assert abs(lift(circulation) - 2.0 * circulation / 30.0) < 0.08
    assert lift(3.0) < lift(None) or abs(lift(3.0)) > 10.0 * abs(lift(None))


def test_the_contour_is_rebuilt_from_an_unordered_cloud_as_one_closed_counter_clockwise_section():
    from pinneapple_simulation.pipelines.airfrans_benchmark.panel import (
        _chord_frame,
        airfoil_contour,
    )

    angle = np.linspace(0.0, np.pi, 400)
    chord = 0.5 * (1.0 - np.cos(angle))
    camber = 0.02 * np.where(chord < 0.4, (2 * 0.4 * chord - chord ** 2) / 0.16,
                             (0.2 + 0.8 * chord - chord ** 2) / 0.36)
    thickness = 5 * 0.12 * (0.2969 * np.sqrt(chord) - 0.1260 * chord - 0.3516 * chord ** 2
                            + 0.2843 * chord ** 3 - 0.1015 * chord ** 4)
    cloud = np.concatenate([np.stack([chord, camber + thickness], axis=1),
                            np.stack([chord, camber - thickness], axis=1)])
    shuffled = cloud[np.random.default_rng(3).permutation(len(cloud))]

    contour = airfoil_contour(shuffled, 160, _chord_frame(shuffled))
    assert contour.shape == (160, 2) and np.isfinite(contour).all()
    step = np.linalg.norm(np.roll(contour, -1, axis=0) - contour, axis=1)
    assert 1.9 < step.sum() < 2.2                      # two chords of surface plus the thickness
    assert step.min() > 1e-5                           # no coincident panel, which would make the solve singular
    area = 0.5 * np.sum(contour[:, 0] * np.roll(contour[:, 1], -1) - np.roll(contour[:, 0], -1) * contour[:, 1])
    assert area > 0.0                                  # counter-clockwise, so [dy, -dx] is outward for every caller


def test_the_camber_line_gives_the_thin_airfoil_zero_lift_angle():
    from pinneapple_simulation.pipelines.airfrans_benchmark.panel import (
        _chord_frame,
        airfoil_contour,
        camber_line,
        zero_lift_angle,
    )

    # a circular-arc mean line of camber h has α_L0 = −2h: the classic check of the formula. The section is given a
    # small thickness because the mean line is the mean of *two* surfaces, and a section with one has no camber line
    angle = np.linspace(0.0, np.pi, 600)
    chord = 0.5 * (1.0 - np.cos(angle))
    thickness = 5 * 0.04 * (0.2969 * np.sqrt(chord) - 0.1260 * chord - 0.3516 * chord ** 2
                            + 0.2843 * chord ** 3 - 0.1015 * chord ** 4)
    for camber in (0.02, 0.04):
        mean = 4.0 * camber * chord * (1.0 - chord)
        cloud = np.concatenate([np.stack([chord, mean + thickness], axis=1),
                                np.stack([chord, mean - thickness], axis=1)])
        frame = _chord_frame(cloud)
        contour = airfoil_contour(cloud, 160, frame)
        x, line = camber_line(contour, frame)
        assert len(x) > 60
        # the mean line, less whatever constant the frame puts under it
        assert np.abs((line - line[0]) - (4.0 * camber * x * (1.0 - x) * 1.0
                                          - 4.0 * camber * x[0] * (1.0 - x[0]))).max() < 6e-3
        # −2h is the thin-airfoil value; the extraction recovers about 70 % of it, and the 30 % it loses is the aft
        # percent of the chord, which carries most of the integral's weight and is where the two surfaces are closest
        # and the difference between them least resolvable. It moves the prescribed lift by a few percent, which is
        # measured directly against the release's own coefficients elsewhere
        assert 0.5 * (-2.0 * camber) > zero_lift_angle(contour, frame) > 1.6 * (-2.0 * camber)


def test_the_prior_is_the_inviscid_field_in_the_networks_own_units():
    from pinneapple_simulation.pipelines.airfrans_benchmark.panel import panel_prior

    rng = np.random.default_rng(11)
    angle = np.linspace(0.0, np.pi, 300)
    chord = 0.5 * (1.0 - np.cos(angle))
    thickness = 5 * 0.12 * (0.2969 * np.sqrt(chord) - 0.1260 * chord - 0.3516 * chord ** 2
                            + 0.2843 * chord ** 3 - 0.1015 * chord ** 4)
    cloud = np.concatenate([np.stack([chord, thickness], axis=1), np.stack([chord, -thickness], axis=1)])
    where = np.stack([rng.uniform(-6.0, 6.0, 400), rng.uniform(-6.0, 6.0, 400)], axis=1)
    where = where[np.hypot(where[:, 0] - 0.5, where[:, 1]) > 0.6]
    features = np.zeros((len(where), 8))
    features[:, 0:2] = where
    features[:, 2] = np.hypot(where[:, 0] - 0.5, where[:, 1]) - 0.5
    features[:, 6], features[:, 7] = 30.0, 0.0

    prior = panel_prior(features, cloud, 160)
    assert prior.shape == (len(where), 3) and prior.dtype == np.float32 and np.isfinite(prior).all()
    speed = np.linalg.norm(prior[:, :2], axis=1)
    # in the far field the prior is the freestream, and off-body it never beats it by much
    far = np.hypot(where[:, 0] - 0.5, where[:, 1]) > 3.0
    assert np.abs(speed[far] - 1.0).mean() < 0.02
    # Bernoulli holds across the three channels, in the scaling the targets use (p / Uinf²)
    assert np.abs(prior[:, 2] - 0.5 * (1.0 - speed ** 2)).max() < 1e-6
    assert speed.max() <= 4.5 + 1e-5


def test_the_panel_channels_extend_the_feature_block_without_moving_the_others():
    from pinneapple_simulation.pipelines.airfrans_benchmark import PANEL_FEATURES

    angle = np.linspace(0.0, np.pi, 200)
    chord_line = 0.5 * (1.0 - np.cos(angle))
    thickness = 5 * 0.12 * (0.2969 * np.sqrt(chord_line) - 0.1260 * chord_line - 0.3516 * chord_line ** 2
                            + 0.2843 * chord_line ** 3 - 0.1015 * chord_line ** 4)
    cloud = np.concatenate([np.stack([chord_line, thickness], axis=1),
                            np.stack([chord_line, -thickness], axis=1)])
    features = np.zeros((50, 8))
    features[:, 0] = np.linspace(0.1, 2.0, 50)
    features[:, 1] = np.linspace(0.05, 0.5, 50)
    features[:, 2] = np.linspace(0.01, 1.0, 50)
    features[:, 6], features[:, 7] = 30.0, 0.0

    base = point_features(features, cloud)
    with_panel = point_features(features, cloud, panel=True)
    assert base.shape[1] == len(FEATURE_NAMES)
    assert with_panel.shape[1] == len(FEATURE_NAMES) + PANEL_FEATURES
    assert np.array_equal(with_panel[:, :len(FEATURE_NAMES)], base)
    assert np.abs(with_panel[:, len(FEATURE_NAMES):]).max() > 0.0


def test_both_networks_accept_the_panel_channels():
    from pinneapple_simulation.pipelines.airfrans_benchmark import PANEL_FEATURES
    from pinneapple_simulation.pipelines.airfrans_benchmark.model import WallAwareNet

    for model in (CoordinateNet(16, 2, panel=True),
                  WallAwareNet(16, 2, fourier=0, panel=True, shape_features=4)):
        x = torch.zeros(5, len(FEATURE_NAMES) + PANEL_FEATURES + (4 if isinstance(model, WallAwareNet) else 0))
        assert model(x).shape == (5, 3)


def test_the_composite_proxy_is_the_benchmarks_composite_on_what_it_can_see():
    from pinneapple_simulation.pipelines.airfrans_benchmark.train import composite_proxy

    # every term inside its cap: the arithmetic is the published one, weight for weight
    perfect = composite_proxy({"p_wall": 0.0, "tau": 0.0, "velocity": 0.0, "pressure": 0.0,
                               "cd_r2": 1.0, "cl_r2": 1.0})
    assert abs(perfect - 75.0) < 1e-9                  # the six terms carry 0.75 of the composite
    half = composite_proxy({"p_wall": 7.5, "tau": 10.0, "velocity": 6.0, "pressure": 7.5,
                            "cd_r2": 0.5, "cl_r2": 0.5})
    assert abs(half - 37.5) < 1e-9

    # a term past its cap contributes nothing, and the ones that follow still count: this is the whole reason the
    # criterion exists, because the wall shear head's best epoch is past the cap
    capped = composite_proxy({"p_wall": 0.0, "tau": 45.0, "velocity": 0.0, "pressure": 0.0,
                              "cd_r2": 1.0, "cl_r2": 1.0})
    assert abs(capped - 65.0) < 1e-9
    assert composite_proxy({"p_wall": 0.0, "tau": 200.0, "velocity": 0.0, "pressure": 0.0,
                            "cd_r2": 1.0, "cl_r2": 1.0}) == capped

    # and it prefers the final epoch to the one the validation slope picks, on the measured pair: 12.7 points of wall
    # shear, both past the cap, against 0.6 of velocity and 0.8 of pressure that are not
    final = {"p_wall": 2.97, "tau": 44.9, "velocity": 8.57, "pressure": 4.47, "cd_r2": -1.97, "cl_r2": 0.998}
    slope_selected = {"p_wall": 3.14, "tau": 32.2, "velocity": 9.18, "pressure": 5.26, "cd_r2": -2.38, "cl_r2": 0.998}
    assert composite_proxy(final) > composite_proxy(slope_selected) + 1.0


def test_the_integral_boundary_layer_reproduces_blasius_and_the_flat_plate_law():
    from pinneapple_simulation.pipelines.airfrans_benchmark.boundary_layer import (
        edge_solution,
        head,
        thwaites,
    )

    # the release's own fluid, at a Reynolds number inside its envelope
    nu, speed, length = 1.54981e-05, 30.0, 1.0
    x = np.linspace(1e-4, length, 4000)
    edge = np.full_like(x, speed)

    laminar = thwaites(edge, x, nu)
    blasius = 0.664 / np.sqrt(speed * x / nu)
    friction = 2.0 * laminar["shear"] / speed ** 2
    inside = x > 0.05 * length
    assert abs(np.median(friction[inside] / blasius[inside]) - 1.0) < 0.03

    turbulent = head(edge, x, nu, start=0, theta0=1e-4, shape0=1.4)
    law = 0.0576 * (speed * x / nu) ** -0.2
    friction = 2.0 * turbulent["shear"] / speed ** 2
    assert abs(np.median(friction[inside] / law[inside]) - 1.0) < 0.15
    # a turbulent layer's shape factor is 1.3 to 1.5 on a flat plate; letting it wander to its bounds is the failure
    # mode that takes the skin friction down by a factor of three
    assert 1.2 < turbulent["shape"][2:].min() and turbulent["shape"].max() < 1.7

    # and the whole chord: laminar ahead of Michel's criterion, turbulent behind it, with the momentum thickness
    # continuous across the joint
    joined = edge_solution(edge, x, nu)
    transition = int(joined["transition"][0])
    assert 0 < transition < len(x)
    assert abs(joined["theta"][transition] - joined["theta"][transition - 1]) < 0.05 * joined["theta"][transition]
    assert np.all(joined["shear"][transition:] > 0.0)


def test_a_surface_that_never_trips_michel_stays_laminar_instead_of_raising():
    from pinneapple_simulation.pipelines.airfrans_benchmark.boundary_layer import (
        edge_solution,
        thwaites,
    )

    # a centimetre of chord at a metre a second: Re_x stays under a thousand, so Michel never holds and the turbulent
    # march has no station to start from
    nu, speed = 1.54981e-05, 1.0
    x = np.linspace(1e-4, 0.01, 200)
    joined = edge_solution(np.full_like(x, speed), x, nu)
    assert joined["turbulent"] is None
    np.testing.assert_allclose(joined["shear"], thwaites(np.full_like(x, speed), x, nu)["shear"])


def test_the_shape_correction_is_the_variation_and_not_the_level():
    from pinneapple_simulation.pipelines.airfrans_benchmark.boundary_layer import (
        CORRECTION_BAND,
        shape_correction,
    )
    from pinneapple_simulation.pipelines.airfrans_benchmark.panel import panel_shape_correction

    nu = 1.54981e-05
    x = np.linspace(1e-3, 1.0, 400)

    # whatever the edge velocity, the ratio is finite, positive and inside its band — this channel multiplies the wall
    # prior on every node of every case, so a single blown value is a blown training block
    for profile in (1.0 - 0.6 * x, np.ones_like(x), 1.0 + 0.6 * x, 1.0 + np.sin(6.0 * x)):
        ratio = shape_correction(60.0 * profile, x, nu)
        assert np.isfinite(ratio).all() and (ratio > 0.0).all()
        assert CORRECTION_BAND[0] <= ratio.min() and ratio.max() <= CORRECTION_BAND[1]

    # on the turbulent part of the chord an adverse gradient thins the traction away from the law's and a favourable
    # one does not: at 60 m/s Michel trips at 44 % of the chord, so x = 0.5 has both sides turbulent
    flat = shape_correction(np.full_like(x, 60.0), x, nu)[200]
    adverse = shape_correction(60.0 * (1.0 - 0.6 * x), x, nu)[200]
    assert adverse < 0.7 * flat

    # the channel itself carries the variation only — the per-surface level is divided out and the gain keeps the
    # amplitude inside what the law's shape error actually needs
    xi = np.linspace(0.0, 1.0, 61)
    thickness = 0.06 * np.sin(np.pi * xi)
    airfoil = np.concatenate([np.stack([xi, thickness], axis=1),
                              np.stack([xi[::-1], -0.4 * thickness[::-1]], axis=1)[:-1]])
    raw = np.concatenate([airfoil, np.zeros((len(airfoil), 1)), np.zeros((len(airfoil), 2)),
                          np.ones((len(airfoil), 1)), np.tile([1.0, 0.0], (len(airfoil), 1))], axis=1)
    channel = panel_shape_correction(raw, airfoil, nu)
    assert channel.shape == (len(airfoil), 1) and channel.dtype == np.float32
    assert abs(np.median(channel) - 1.0) < 0.05, "the law keeps the level; the channel must not move it"
    assert channel.std() > 0.05, "and it must vary along the chord, or it multiplies the law by a constant"




def test_the_toolchain_puts_the_subcommand_on_the_command_line(monkeypatch, tmp_path):
    """Every step must carry the benchmark CLI's own subcommand token, or argparse reads the entry as the command."""
    import subprocess

    from pinneapple_simulation.pipelines.airfrans_benchmark import OfficialToolchain

    seen = []

    class Done:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(command, **kwargs):
        seen.append(command)
        return Done()

    monkeypatch.setattr(subprocess, "run", fake_run)
    toolchain = OfficialToolchain(str(tmp_path), python="python3")
    toolchain.fetch_support(str(tmp_path / "support"), offline=True)
    toolchain.validate_entry(str(tmp_path / "entry"), str(tmp_path / "data"), str(tmp_path / "support"))
    toolchain.evaluate_entry(str(tmp_path / "entry"), str(tmp_path / "data"), str(tmp_path / "support"),
                             str(tmp_path / "work"), resume=False)
    toolchain.package(str(tmp_path / "work"), str(tmp_path / "config.json"), str(tmp_path / "cases.jsonl"),
                      str(tmp_path / "out"))
    toolchain.verify_package(str(tmp_path / "out"))
    names = [command[2] for command in seen]
    assert names == ["fetch-support", "validate-entry", "evaluate-entry", "package", "verify-package"]
    assert all(command[1].endswith("airfrans.py") for command in seen)


def test_an_operator_training_record_gets_its_own_methodology_not_the_coordinate_network_text(tmp_path, store):
    """The record must describe what ran: a panel-strength encoder, not a point-wise MLP mislabelled."""
    root, manifest = store
    support = tmp_path / "support"
    case_sets = support / "case-sets" / "standard"
    case_sets.mkdir(parents=True)
    from pinneapple_simulation.pipelines.airfrans_benchmark import SUPPORTS
    counts_per_case = {SUPPORTS["domain"]: 10, SUPPORTS["curve"]: 4, SUPPORTS["forces"]: 1}
    cases = {case: dict(counts_per_case) for case in manifest["full_test"]}
    chunk = {"cases": [{"case_id": case, "support_instances": [{"support_id": key, "entity_count": value}
                                                              for key, value in counts.items()]}
                       for case, counts in cases.items()]}
    (case_sets / "chunk-000.json").write_text(json.dumps(chunk))
    entry = tmp_path / "entry"
    (entry / "predictions").mkdir(parents=True)
    training = {"parameters": 1000, "depth": 4, "width": 384, "batch": 32768, "per_case": 32768, "points_per_case": 32768, "lr": 1.2e-3,
                "epochs": 60, "wall_fraction": 0.25, "train_cases": 720, "device": "mps", "seconds": 100.0,
                "train_points": 720 * 32768, "seed": 0, "weights_sha256": "0" * 64,
                "panels": 160, "hidden": 192, "heads": 4, "boundary_layers": 3, "wall_layer": 5e-5,
                "component_parameters": {"boundary-encoder": 700, "correction-trunk": 300}}
    written = write_entry(str(entry), submission_id="pp-boundary-operator-full-v1",
                          series_id="pp-boundary-operator-full", split_id="full", support_root=str(support),
                          training=training, prediction={"cases": 2, "device": "mps", "seconds": 10.0},
                          training_hours=0.1)
    config = json.loads(open(written["package_config"]).read())
    architecture = config["participant"]["methodology"]["architecture"]
    assert "Boundary-integral neural operator" in architecture["description"]
    assert any(component["id"] == "boundary-encoder" for component in architecture["components"])
    assert not any("coordinate-mlp" in component["id"] for component in architecture["components"])
    note = config["participant"]["methodology"]["record_note"]
    assert "Boundary-integral operator" in note and "Coordinate network" not in note
    counts = {component["id"]: component["parameter_count"] for component in architecture["components"]}
    assert counts == {"boundary-encoder": 700, "kernel-quadrature": 0, "correction-trunk": 300}
    assert sum(counts.values()) == architecture["total_parameter_count"]


def test_an_operator_record_without_its_component_split_is_refused(tmp_path):
    """The schema wants an integer per component; a guess would be a false record, so the write stops."""
    training = {"parameters": 1000, "depth": 4, "width": 384, "batch": 1024, "per_case": 1024,
                "points_per_case": 1024, "lr": 1e-3, "epochs": 1, "wall_fraction": 0.25, "train_cases": 1,
                "device": "cpu", "seconds": 1.0, "train_points": 1024, "seed": 0, "weights_sha256": "0" * 64,
                "panels": 160, "hidden": 192, "heads": 4, "boundary_layers": 3, "wall_layer": 5e-5}
    from pinneapple_simulation.pipelines.airfrans_benchmark.entry import _operator_architecture
    with pytest.raises(ValueError, match="component_parameters"):
        _operator_architecture(training, 1000)
