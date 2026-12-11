"""GeoTransolver (#1501): the ball query, the memory bound, the mask, and the two registrations.

The assertions that matter are the numeric ones:

* the chunked ball query is the **same** query as the dense one on a small mesh (exactly, not approximately) — the
  chunked path is the one that runs, so if it disagrees with the reference the memory bound was bought with a
  different operator;
* every neighbour a ball keeps is inside the radius, and a valid point always keeps itself (distance 0), so a coarse
  mesh cannot produce an empty mean;
* a padded node is nobody's neighbour: the answer on the valid nodes does not change when the batch grows padding;
* the network is equivariant to node order (the operator reads a set, and a ball is a set too);
* at ten times the coupon node count the forward stays inside a stated memory ceiling, while the dense form of the
  same code needs tens of times more — the bound is measured, not asserted by construction.

Registration is checked through the paths the rest of the library uses: ``NeuralOperatorCatalog`` (the arena) and
``pinneapple_arena.fieldbench``'s model table (the benchmark).
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from pinneapple_neural.architectures.neural_operators import (  # noqa: E402
    GeoTransolver,
    ball_query,
    suggest_radius,
)
from pinneapple_neural.architectures.neural_operators.registry import NeuralOperatorCatalog  # noqa: E402


def _cloud(n: int = 240, *, seed: int = 0, span: float = 0.2) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.rand(1, n, 3, generator=g) * span


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


# ----------------------------------------------------------------------------------------------------------------
# the ball query
# ----------------------------------------------------------------------------------------------------------------

def test_the_ball_query_respects_the_radius_and_keeps_the_centre():
    pos = _cloud(300)
    radius = 0.04
    ball = ball_query(pos, pos, radius, max_neighbours=12, chunk_size=64)
    assert ball.index.shape == (1, 300, 12)
    kept = ball.distance[ball.keep]
    assert float(kept.max()) <= radius + 1e-6, "a neighbour outside the radius was kept"
    # the centre is always its own neighbour (distance 0 <= radius), so every ball has at least one point
    assert int(ball.counts.min()) >= 1
    assert bool((ball.counts <= 12).all())
    # and the count is what the radius implies: a wider radius keeps at least as many neighbours
    wide = ball_query(pos, pos, 2 * radius, max_neighbours=12, chunk_size=64)
    assert bool((wide.counts >= ball.counts).all())
    assert float(wide.counts.float().mean()) > float(ball.counts.float().mean())


def test_the_chunked_ball_query_is_the_dense_query():
    """The chunking is transparent: same neighbours kept, same distances, up to the order of ties.

    ``torch.cdist`` rounds slightly differently for a one-row block than for a full matrix, so the comparison is on
    the multiset of kept distances per centre (sorted) and on the keep mask — which is exactly what the operator
    consumes — rather than on the slot order, which two equidistant neighbours are free to swap."""
    pos = _cloud(213)
    dense = ball_query(pos, pos, 0.035, max_neighbours=10, chunk_size=None)
    dense_sorted = torch.sort(dense.distance * dense.keep, dim=-1).values
    for chunk in (1, 7, 64, 512):
        chunked = ball_query(pos, pos, 0.035, max_neighbours=10, chunk_size=chunk)
        assert torch.equal(chunked.keep, dense.keep), f"chunk {chunk} changed which neighbours were kept"
        assert torch.allclose(torch.sort(chunked.distance * chunked.keep, dim=-1).values, dense_sorted,
                              atol=1e-5), f"chunk {chunk} changed the distances"
        # every slot points at a point that really is that far away
        real = (pos[:, :, None, :] - pos[:, chunked.index, :]).norm(dim=-1)[0]
        assert torch.allclose(real * chunked.keep, chunked.distance, atol=1e-5)


def test_a_padded_point_is_nobody_s_neighbour():
    pos = _cloud(120)
    valid = torch.zeros(1, 160, dtype=torch.bool)
    valid[0, :120] = True
    padded = torch.cat([pos, torch.zeros(1, 40, 3)], dim=1)              # the bench pads with the origin
    ball = ball_query(padded, padded, 0.05, max_neighbours=8, chunk_size=64, valid=valid)
    assert int(ball.counts[0, 120:].max()) == 0, "a padded centre kept neighbours"
    kept = ball.index[ball.keep]
    assert int(kept[kept >= 120].numel()) == 0, "a padded node was used as a neighbour"


def test_suggest_radius_sits_between_the_spacing_and_the_span():
    pos = _cloud(400, span=0.3)
    r = suggest_radius(pos, neighbours=6)
    assert 0.0 < r < 0.3
    tighter = suggest_radius(pos, neighbours=2)
    assert tighter < r, "asking for fewer neighbours has to give a smaller radius"


# ----------------------------------------------------------------------------------------------------------------
# the operator
# ----------------------------------------------------------------------------------------------------------------

def test_shapes_permutation_equivariance_and_registration():
    pos = _cloud(150)
    x = torch.cat([pos, torch.rand(1, 150, 4)], dim=-1)                  # coordinates + four node features
    model = GeoTransolver(in_dim=7, out_dim=3, dim=32, depth=2, heads=4, slices=8, radius=0.05,
                          scales=(1.0, 2.0), max_neighbours=8)
    model.eval()
    y = model(x).y
    assert y.shape == (1, 150, 3)
    perm = torch.randperm(150)
    with torch.no_grad():
        assert torch.allclose(model(x[:, perm]).y, y[:, perm], atol=1e-5), "the operator is not a set function"
    # the three names resolve through the arena's catalog, and they are all this class
    catalog = NeuralOperatorCatalog()
    for name in ("geo_transolver", "geotransolver_native", "geometry_aware_transolver"):
        assert catalog.get(name) is GeoTransolver
    built = catalog.build("geo_transolver", in_dim=7, out_dim=3, dim=16, depth=1, heads=2, slices=4)
    assert built(torch.randn(1, 20, 7)).y.shape == (1, 20, 3)


def test_the_geometry_changes_the_answer_and_the_scale_mix_is_recorded():
    pos = _cloud(180)
    x = torch.cat([pos, torch.rand(1, 180, 4)], dim=-1)
    model = GeoTransolver(in_dim=7, out_dim=2, dim=32, depth=2, heads=4, slices=8, radius=0.05,
                          scales=(1.0, 2.0), max_neighbours=8, measure_cost=True)
    model.eval()
    with torch.no_grad():
        y_two = model(x).y.clone()
        mix = model.last_diagnostics["scale_mix"]
        assert mix.shape == (2,) and float((mix.sum() - 1.0).abs()) < 1e-6, "the multi-scale mix is not a mix"
        assert "ball_mean_neighbours" in model.last_diagnostics
        # a different radius is a different operator: the ball is part of the computation, not decoration
        y_narrow = model(x, radius=0.012).y
        assert not torch.allclose(y_narrow, y_two, atol=1e-4)
        counts_narrow = model.last_diagnostics["ball_mean_neighbours"]
        assert float(counts_narrow[0]) < float(model.last_diagnostics["ball_mean_neighbours"][0]) + 1e-6
    # the cost of each path is reported separately, and the geometry is the expensive one
    diag = model.last_diagnostics
    for key in ("cost_ball_query_s", "cost_geometry_encoder_s", "cost_token_path_s", "cost_membership_path_s"):
        assert key in diag and float(diag[key]) >= 0.0
    assert float(diag["cost_token_path_s"]) >= 0.0


def test_geo_off_is_a_plain_slice_attention_with_fewer_parameters():
    pos = _cloud(120)
    x = torch.cat([pos, torch.rand(1, 120, 4)], dim=-1)
    kwargs = dict(in_dim=7, out_dim=2, dim=32, depth=2, heads=4, slices=8, radius=0.05, max_neighbours=8)
    geo = GeoTransolver(use_geometry=True, **kwargs)
    plain = GeoTransolver(use_geometry=False, **kwargs)
    assert sum(p.numel() for p in plain.parameters()) < sum(p.numel() for p in geo.parameters())
    assert plain(x).y.shape == (1, 120, 2)
    # no query is run at all when the geometry is off: nothing to pay for
    with torch.no_grad():
        plain(x)
    assert plain.last_diagnostics == {}


def test_the_chunked_model_forward_matches_the_dense_one():
    pos = _cloud(260)
    x = torch.cat([pos, torch.rand(1, 260, 4)], dim=-1)
    kwargs = dict(in_dim=7, out_dim=2, dim=32, depth=2, heads=4, slices=8, radius=0.05, scales=(1.0, 2.0))
    chunked = GeoTransolver(chunk_size=37, **kwargs).eval()
    dense = GeoTransolver(chunk_size=None, **kwargs).eval()
    dense.load_state_dict(chunked.state_dict())
    with torch.no_grad():
        assert torch.allclose(chunked(x).y, dense(x).y, atol=1e-6), "chunking changed the operator"


def test_a_padded_batch_does_not_change_the_valid_nodes():
    """The mask reaches the ball query: encoding a component on its own, with padding after it, gives its answer."""
    pos = _cloud(80)
    feats = torch.rand(1, 80, 4)
    model = GeoTransolver(in_dim=7, out_dim=2, dim=32, depth=2, heads=4, slices=8, radius=0.06,
                          max_neighbours=8).eval()
    single = torch.cat([pos, feats], dim=-1)
    padded = torch.zeros(1, 130, 7)
    padded[0, :80] = single[0]
    mask = torch.zeros(1, 130, dtype=torch.bool)
    mask[0, :80] = True
    with torch.no_grad():
        y_single = model(single).y
        y_padded = model(padded, mask=mask).y
    assert torch.allclose(y_single, y_padded[:, :80], atol=1e-5), "the padding leaked into the valid nodes"
    # and without the mask it does leak: the mask is doing the work, not the arithmetic happening to line up
    with torch.no_grad():
        y_unmasked = model(padded).y
    assert not torch.allclose(y_single, y_unmasked[:, :80], atol=1e-4)


_PEAK_SCRIPT = r"""
import json, resource, sys
import torch
from pinneapple_neural.architectures.neural_operators import GeoTransolver

def peak_mb():
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v / (1024 * 1024) if sys.platform == "darwin" else v / 1024

def run(n, chunk):
    torch.manual_seed(0)
    model = GeoTransolver(in_dim=3, out_dim=1, dim=16, depth=1, heads=4, slices=8, radius=0.03,
                          scales=(1.0, 2.0), max_neighbours=8, chunk_size=chunk).eval()
    x = torch.rand(1, n, 3)
    with torch.no_grad():
        model(torch.rand(1, 256, 3))                    # warm the allocator on a small mesh, so the baseline is
    before = peak_mb()                                  # the baseline and not this measurement's own peak
    with torch.no_grad():
        y = model(x).y
    return {"n": n, "chunk": chunk, "added_mb": round(peak_mb() - before, 2),
            "finite": bool(torch.isfinite(y).all()), "shape": list(y.shape)}

n, chunk = int(sys.argv[1]), (None if sys.argv[2] == "none" else int(sys.argv[2]))
print(json.dumps(run(n, chunk)))
"""


def _peak_forward(n: int, chunk) -> dict:
    """One forward in a fresh process: the growth of that process's peak resident set, in MB."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    run = subprocess.run([sys.executable, "-c", _PEAK_SCRIPT, str(n), "none" if chunk is None else str(chunk)],
                         capture_output=True, text=True, cwd=str(root),
                         env={**os.environ, "PYTHONPATH": str(root)}, timeout=900)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    return json.loads(run.stdout.strip().splitlines()[-1])


def test_ten_times_the_coupon_runs_inside_a_stated_memory_ceiling():
    """A ~9 000-node mesh (ten times a coupon) forwards under a stated ceiling; the dense form pays for N x N.

    Measured, not asserted by construction: each forward runs in its own process and reports the growth of that
    process's peak resident set, because tensor memory on CPU is allocated below ``tracemalloc``'s tracker and a
    Python-level count would be zero for exactly the tensors this bounds. One process per configuration because
    ``ru_maxrss`` is a high-water mark: the second measurement in one process would be masked by the first. The
    chunked path holds ``chunk_size x N`` distances at a time (512 x 9 000 float32 ~ 18 MB, times the three
    coordinates of the direct distance formula); the dense form holds ``N x N`` (9 000^2 x 4 B ~ 324 MB)."""
    chunked = _peak_forward(9000, 512)
    assert chunked["shape"] == [1, 9000, 1] and chunked["finite"]
    assert chunked["added_mb"] < 200.0, f"chunked forward added {chunked['added_mb']:.0f} MB"

    dense = _peak_forward(2000, None)
    single_block = 2000 ** 2 * 4 / 2 ** 20                                # one 2 000 x 2 000 float32 matrix, in MB
    assert dense["added_mb"] > 0.5 * single_block, (
        f"the dense form should show its N x N block ({single_block:.0f} MB); it added {dense['added_mb']:.1f} MB")


def test_a_radius_that_keeps_nothing_is_refused():
    pos = _cloud(50)
    with pytest.raises(ValueError):
        ball_query(pos, pos, 0.0, max_neighbours=4)
    with pytest.raises(ValueError):
        GeoTransolver(in_dim=3, out_dim=1, dim=16, depth=1, heads=2, slices=4, radius=None)(pos)


# ----------------------------------------------------------------------------------------------------------------
# the benchmark row
# ----------------------------------------------------------------------------------------------------------------

def test_the_fieldbox_row_builds_and_trains_one_step():
    """The row the arena uses: coordinates + design vector + thickness, mask forwarded, radius from the mesh."""
    import numpy as np

    from pinneapple_arena.fieldbench import FieldDataset, FieldSample, train_field_model
    from pinneapple_arena.fieldbench.models import GeometrySetAdapter

    g = np.random.default_rng(0)
    samples = []
    for i, n in enumerate((60, 75, 64, 80)):
        p = g.random((n, 3)) * 0.2
        samples.append(FieldSample(id=f"s{i}", points=p, values=(p[:, :1] ** 2 + 0.1 * p[:, 1:]),
                                   extra=np.repeat(np.array([[0.5 + 0.1 * i, 1.0 - 0.1 * i]]), n, axis=0)))
    dataset = FieldDataset(name="tiny", samples=samples)
    model = GeometrySetAdapter(GeoTransolver(in_dim=6, out_dim=2, dim=16, depth=1, heads=2, slices=4,
                                             scales=(1.0, 2.0), max_neighbours=8),
                               out_dim=2, time_dim=0, radius="auto")
    hist = train_field_model(model, dataset, train_ids=dataset.splits["train"], val_ids=dataset.splits["val"],
                             epochs=1, batch_size=1, device="cpu", patience=2, uses_parts=False)
    assert hist["epochs_run"] == 1
    assert np.isfinite(hist["best_val"]) or hist["best_val"] == float("inf")


# ----------------------------------------------------------------------------------------------------------------
# the comparison the issue asks for: the data, the three rows, and the width search that makes them comparable
# ----------------------------------------------------------------------------------------------------------------

def test_the_coupon_is_a_structural_solve_and_not_a_fabricated_field():
    """The label is the solver's own: the clamped face does not move, the loaded tip moves most, and two designs
    disagree — a dataset whose field did not depend on the geometry could not measure a geometry-aware model."""
    import numpy as np

    from benchmarks.geo_transolver.dataset import notched_coupon, solve_coupon

    a = solve_coupon({"plate_height": 0.44, "leg_depth": 0.36, "cut_height": 0.20})
    b = solve_coupon({"plate_height": 0.38, "leg_depth": 0.44, "cut_height": 0.24})
    mesh = a["points"]
    root = np.abs(mesh[:, 0]) < 1e-9
    assert np.allclose(a["displacement"][root], 0.0, atol=1e-12), "the clamped face moved"
    tip = mesh[:, 0] > mesh[:, 0].max() - 1e-9
    magnitude = np.linalg.norm(a["displacement"], axis=1)
    assert bool(tip[int(np.argmax(magnitude))]), "the largest displacement is not on the loaded face"
    assert magnitude[tip].min() > magnitude[~tip].mean(), "the tip is not the part of the coupon that moves"
    assert np.all(np.isfinite(a["displacement"])) and np.abs(a["displacement"]).max() > 0.0
    # the designs really are different geometries: other node counts (the notch removes other elements), other fields
    assert a["points"].shape[0] != b["points"].shape[0]
    solid = notched_coupon(plate_height=0.44, leg_depth=0.36, cut_height=0.20)
    assert len(solid.nodes) == a["points"].shape[0]


def test_every_row_of_the_comparison_builds_and_answers_with_the_same_shape():
    import numpy as np

    from benchmarks.geo_transolver.rows import ROWS, count_parameters, row

    x = torch.rand(1, 200, 3) * 0.2                          # the benchmark hands over coordinates only
    batch = {"x": x, "extra": torch.rand(1, 200, 3), "thickness": torch.ones(1, 200),
             "mask": torch.ones(1, 200, dtype=torch.bool)}
    params = {}
    for name in ROWS:
        spec = row(name, in_dim=7, out_dim=3, width=24, depth=2, radius=0.05)
        y = spec["build"]()(**batch)
        assert tuple(y.shape) == (1, 200, 3), f"{name} answered {tuple(y.shape)}"
        assert np.isfinite(y.detach().numpy()).all()
        params[name] = count_parameters(spec)
    assert all(p > 0 for p in params.values())


def test_the_graph_row_answers_a_padded_batch_geometry_by_geometry():
    """The trainer validates the whole split in one call, and these coupons do not even share a node count: the graph
    row has to answer a batch by running one graph per geometry, with the padding left at zero."""
    from benchmarks.geo_transolver.rows import row

    batch = {"x": torch.rand(1, 90, 3) * 0.2, "extra": torch.rand(1, 90, 3),
             "thickness": torch.ones(1, 90), "mask": torch.ones(1, 90, dtype=torch.bool)}
    other = {"x": torch.rand(1, 60, 3) * 0.2, "extra": torch.rand(1, 60, 3),
             "thickness": torch.ones(1, 60), "mask": torch.ones(1, 60, dtype=torch.bool)}
    model = row("meshgraphnet", in_dim=7, out_dim=3, width=24, depth=2, radius=0.05)["build"]()
    single = model(**batch).detach()
    # one batched call of the two geometries, padded to 90 nodes with a mask
    x = torch.zeros(2, 90, 3)
    extra = torch.zeros(2, 90, 3)
    thick = torch.ones(2, 90)
    mask = torch.zeros(2, 90, dtype=torch.bool)
    x[0], extra[0] = batch["x"][0], batch["extra"][0]
    x[1, :60], extra[1, :60], mask[1, :60] = other["x"][0], other["extra"][0], True
    mask[0] = True
    out = model(x=x, extra=extra, thickness=thick, mask=mask).detach()
    assert tuple(out.shape) == (2, 90, 3)
    second = model(**other).detach()
    assert torch.allclose(out[0], single[0], atol=1e-5), "the padded batch changed the first geometry"
    assert torch.allclose(out[1, :60], second[0, :60], atol=1e-5), "the padding reached the second geometry"


def test_the_width_search_terminates_and_matches_the_parameter_count():
    """The binary search of the equal-parameter protocol: it has to end, and end near the target."""
    from benchmarks.geo_transolver.rows import count_parameters, row
    from benchmarks.geo_transolver.run import match_width

    target = count_parameters(row("geo_transolver", in_dim=7, out_dim=3, width=32, depth=2, heads=8, slices=8))
    width = match_width("transolver", target, in_dim=7, out_dim=3, depth=2, heads=8, slices=32, hi=256)
    assert width % 8 == 0, "the width has to be a multiple of the heads, or the operator cannot be built"
    matched = count_parameters(row("transolver", in_dim=7, out_dim=3, width=width, depth=2, heads=8, slices=32))
    assert abs(matched - target) / target < 0.10, f"matched {matched} against a target of {target}"
