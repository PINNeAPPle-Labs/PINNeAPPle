"""The vendored Point Transformer V3 rows: what can be checked without a GPU, and their contract with one."""
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from pinneapple_arena.fieldbench.library import catalog, resolve  # noqa: E402
from pinneapple_arena.fieldbench.ptv3 import (  # noqa: E402
    PTV3_WIDTHS,
    PointTransformerV3Row,
    SpconvUnavailable,
    _voxels,
    require_spconv,
)

ROOT = Path(__file__).resolve().parents[1]


def _why_not() -> str:
    try:
        require_spconv("ptv3")
        return ""
    except SpconvUnavailable as exc:
        return str(exc)


REASON = _why_not()
gpu = pytest.mark.skipif(bool(REASON), reason=REASON or "available")


def test_the_vendored_code_keeps_its_mit_licence_and_its_notice():
    folder = ROOT / "src/pinneapple_neural/architectures/_vendor/point_transformer_v3"
    assert (folder / "LICENSE").read_text(encoding="utf-8").startswith("MIT License")
    assert "3229e9b7de" in (folder / "model.py").read_text(encoding="utf-8")
    assert "_vendor/point_transformer_v3/" in (ROOT / "NOTICE").read_text(encoding="utf-8")


def test_the_rows_are_listed_with_their_source_whether_or_not_they_build():
    rows = {r["name"]: r for r in catalog()}
    for name in ("ptv3", "ptv3_light"):
        assert rows[name]["source"] == "pointcept"
        assert rows[name]["available"] == (not REASON)
    assert [s["name"] for s in resolve(["ptv3_light", "ptv3", "pointnet"])] == ["ptv3_light", "ptv3", "pointnet"]
    assert [s["name"] for s in resolve(["ptv3"], scale="paper")] == ["ptv3"]


def test_a_structured_mesh_gets_one_voxel_per_node():
    axis = torch.arange(6) * 0.006
    points = torch.cartesian_prod(axis, axis, axis)
    voxel, inverse = _voxels(points, None)
    assert len(voxel) == len(points) == len(inverse.unique())
    voxel, _ = _voxels(points * 1000, None)                                      # the unit does not matter
    assert len(voxel) == len(points)


def test_a_grid_too_fine_for_the_serialization_is_refused():
    with pytest.raises(ValueError, match="grid_size"):
        _voxels(torch.tensor([[0.0, 0, 0], [1.0, 0, 0]]), 1e-6)


def _batch():
    torch.manual_seed(3)
    x = torch.rand(2, 300, 3, device="cuda")
    extra = torch.randn(2, 300, 4, device="cuda")
    mask = torch.ones(2, 300, dtype=torch.bool, device="cuda")
    mask[1, 200:] = False
    return x, extra, mask, torch.linspace(0, 1, 3, device="cuda").repeat(2, 1)


@gpu
def test_padding_batch_mates_and_point_order_do_not_change_a_prediction():
    x, extra, mask, time = _batch()
    net = PointTransformerV3Row(out_dim=2, extra_dim=4, time_dim=8).cuda().eval()
    with torch.no_grad():
        y = net(x, extra=extra, mask=mask, time=time)
        assert y.shape == (2, 3, 300, 2) and torch.isfinite(y).all()
        assert (y[1][:, 200:] == 0).all()
        alone = net(x[1:, :200], extra=extra[1:, :200], time=time[1:])
        torch.testing.assert_close(y[1:, :, :200], alone, atol=1e-4, rtol=1e-3)
        order = torch.randperm(300, device="cuda")
        shuffled = net(x[:, order], extra=extra[:, order], mask=mask[:, order], time=time)
        torch.testing.assert_close(shuffled, y[:, :, order], atol=1e-4, rtol=1e-3)


@gpu
def test_every_parameter_learns_and_the_inputs_matter():
    x, extra, mask, time = _batch()
    net = PointTransformerV3Row(out_dim=2, extra_dim=4, time_dim=8, drop_path=0.0).cuda()
    net(x, extra=extra, mask=mask, time=time).square().mean().backward()
    dead = [n for n, p in net.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not dead
    net.eval()
    with torch.no_grad():
        y = net(x, extra=extra, mask=mask, time=time)
        assert not torch.allclose(y, net(x, extra=extra + 1, mask=mask, time=time))
        assert not torch.allclose(y[:, 0], y[:, 1])


@gpu
def test_a_static_field_and_the_contract_errors():
    x, extra, mask, time = _batch()
    net = PointTransformerV3Row(out_dim=6).cuda().eval()
    with torch.no_grad():
        assert net(x, mask=mask).shape == (2, 300, 6)
    with pytest.raises(ValueError, match="extra"):
        net(x, extra=extra)
    with pytest.raises(ValueError, match="time"):
        net(x, time=time)
    with pytest.raises(SpconvUnavailable, match="ptv3 .*CUDA"):
        net(x.cpu())


@gpu
def test_only_the_paper_width_keeps_the_batch_statistics():
    def batch_norms(scale):
        net = PointTransformerV3Row(**PTV3_WIDTHS[scale])
        return sum(isinstance(m, torch.nn.BatchNorm1d) for m in net.modules())

    assert batch_norms("small") == 0 and batch_norms("paper") > 0
    with pytest.raises(ValueError, match="norm"):
        PointTransformerV3Row(norm="none")


def _millions(net):
    return sum(p.numel() for p in net.parameters()) / 1e6


@gpu
def test_the_paper_width_has_the_size_of_the_published_backbone():
    # 46.2 M in the README of the authors' repository
    assert 46.0 < _millions(PointTransformerV3Row(**PTV3_WIDTHS["paper"]).backbone) < 46.4


@gpu
def test_the_light_width_is_the_small_model_at_the_size_of_transolver():
    small, light = (PointTransformerV3Row(out_dim=4, extra_dim=4, **PTV3_WIDTHS[w]) for w in ("small", "light"))
    assert [type(m) for m in light.backbone.modules()] == [type(m) for m in small.backbone.modules()]
    transolver = _millions(resolve(["transolver"], out_dim=4, extra_dim=4)[0]["build"]())
    assert 0.8 < _millions(light) / transolver < 1.25
