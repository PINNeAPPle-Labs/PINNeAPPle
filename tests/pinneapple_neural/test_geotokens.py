"""The geometry token operator: the four properties it claims, each asserted rather than described.

The claims are structural, so they are asserted structurally — a query point's prediction does not depend on the other
queries, the latent starts on the cloud instead of on a learnable vector, the decoder reads every intermediate token
set, and every parameter receives a gradient. Two of them (query independence, and the coarse scaffold covering the
shape) are exact statements that a test can decide; the rest of the module is about the contract this repository's
operators are held to (shapes, masks, the input width).
"""
from __future__ import annotations

import pytest
import torch

from pinneapple_neural.architectures.neural_operators.geotokens import (
    GeometryTokenOperator,
    ModulatedPositionalEncoding,
    voxel_scaffold,
)

SMALL = {"dim": 32, "blocks": 2, "heads": 2, "latent_tokens": 16, "sample_points": 64}


def _operator(**kwargs) -> GeometryTokenOperator:
    params = {**SMALL, **kwargs}
    torch.manual_seed(0)
    return GeometryTokenOperator(out_dim=2, **params)


def test_forward_shapes_and_contract():
    op = _operator()
    out = op(torch.rand(3, 150, 3))
    assert out.y.shape == (3, 150, 2)
    assert out.extras["latent_tokens"] == 16
    # a decoupled cloud is read for the latent and the queries are answered elsewhere, at a different size
    assert op(torch.rand(3, 97, 3), geometry=torch.rand(3, 400, 3)).y.shape == (3, 97, 2)


def test_every_parameter_receives_a_gradient():
    """A block whose output nobody reads leaves parameters that never move — silently, and for the whole run."""
    op = _operator()
    op(torch.rand(2, 120, 3)).y.sum().backward()
    dead = [name for name, p in op.named_parameters() if p.grad is None]
    assert dead == []


def test_queries_are_independent_of_each_other():
    """The property the architecture exists for: a prediction depends on its own point and the geometry, nothing else.

    It is checked exactly — with the geometry held fixed and the sampling seeded, a permutation of the query set must
    produce the same field, permuted. It is also checked for a *subset*: answering for 40 of the points must return
    what the full call returned for those 40, which is what makes arbitrary-resolution inference legitimate rather
    than approximately legitimate.
    """
    op = _operator(sample_points=4096, seed=0)                      # a fixed draw: no sampling variance between calls
    op.eval()
    coords = torch.rand(1, 60, 3)
    geometry = torch.rand(1, 200, 3)
    order = torch.randperm(60)
    with torch.no_grad():
        full = op(coords, geometry=geometry).y
        shuffled = op(coords[:, order], geometry=geometry).y
        chunk = op(coords[:, 10:50], geometry=geometry).y
    assert torch.allclose(shuffled, full[:, order], atol=1e-6)
    assert torch.allclose(chunk, full[:, 10:50], atol=1e-6)


def test_the_latent_starts_on_the_cloud():
    """The scaffold is a subset of the geometry, not a learnable token: the paper's largest ablation (Table 16)."""
    coords = torch.rand(2, 300, 3)
    indices = voxel_scaffold(coords, None, 64)
    assert indices.shape == (2, 64)
    assert int(indices.min()) >= 0 and int(indices.max()) < 300


def test_voxel_scaffold_covers_the_shape_more_evenly_than_a_random_draw():
    """The one claim about *our* choice of scaffold, measured: the even cover leaves fewer empty quadrants.

    A 2 000-point ring of a shape is sampled by both methods; the cloud is split into an 8x8 grid of cells and the
    number of occupied cells is compared. A random draw of the same size clusters and misses cells; the voxel cover is
    built to land one representative per cell, so it cannot do worse by construction — the test pins that it does not,
    on a cloud with a very uneven density, where "cannot do worse by construction" is worth checking.
    """
    torch.manual_seed(3)
    dense = torch.rand(1800, 3) * torch.tensor([1.0, 0.05, 0.05])      # a thin strip: most of the box is empty
    sparse = torch.rand(200, 3)
    coords = torch.cat([dense, sparse]).unsqueeze(0)
    k = 64

    def occupied(index_set):
        pts = coords[0, index_set]
        cells = torch.floor((pts - pts.min(0).values) / (pts.max(0).values - pts.min(0).values).clamp_min(1e-9) * 8)
        return int(torch.unique(cells.to(torch.long).sum(-1) * 0 + cells.to(torch.long)[:, 0] * 81
                                + cells.to(torch.long)[:, 1] * 9 + cells.to(torch.long)[:, 2]).numel())

    random_draw = torch.randperm(coords.shape[1])[:k]
    assert occupied(voxel_scaffold(coords, None, k)[0]) >= occupied(random_draw)


def test_masked_points_are_never_read():
    """Padding is not geometry: a padded cloud and the same cloud already trimmed to its valid points must agree."""
    op = _operator(sample_points=4096, seed=0)
    op.eval()
    valid = 90
    coords = torch.rand(1, 200, 3)
    mask = torch.zeros(1, 200, dtype=torch.bool)
    mask[0, :valid] = True
    with torch.no_grad():
        padded = op(coords, mask=mask, query_mask=mask).y
        trimmed = op(coords[:, :valid]).y
    assert torch.allclose(padded[:, :valid], trimmed, atol=1e-5)
    assert torch.count_nonzero(padded[:, valid:]) == 0


def test_the_query_mask_zeroes_the_padding():
    op = _operator()
    mask = torch.zeros(1, 100, dtype=torch.bool)
    mask[0, :70] = True
    out = op(torch.rand(1, 100, 3), query_mask=mask).y
    assert torch.count_nonzero(out[0, 70:]) == 0


def test_conditioning_changes_the_field_and_no_condition_is_allowed():
    """The design channels are the only path for the operating condition; without them the model still runs."""
    op = _operator(n_params=3, seed=0)
    coords = torch.rand(1, 80, 3)
    with torch.no_grad():
        first = op(coords, params=torch.tensor([[0.1, 0.2, 0.3]])).y
        second = op(coords, params=torch.tensor([[0.9, 0.2, 0.3]])).y
    assert not torch.allclose(first, second)
    assert _operator(seed=0)(coords).y.shape == (1, 80, 2)


def test_modulated_encoding_differs_from_the_plain_one_only_when_it_has_a_condition():
    encoding = ModulatedPositionalEncoding(dim=12, n_params=2)
    coords = torch.rand(1, 5, 3)
    with torch.no_grad():
        plain = ModulatedPositionalEncoding(dim=12, n_params=0)(coords)
        with_a = encoding(coords, torch.tensor([[0.0, 1.0]]))
        with_b = encoding(coords, torch.tensor([[1.0, -1.0]]))
    assert plain.shape == with_a.shape == (1, 5, 12)
    assert not torch.allclose(with_a, with_b)


def test_an_uneven_width_is_accepted():
    """The width is split over three axes, and it need not divide by three: a 64-wide row is a normal thing to ask for.

    The attention does keep the usual ``dim % heads == 0`` requirement — that is multi-head attention, not this
    module — so the odd widths are checked with a single head.
    """
    for dim, heads in ((6, 2), (7, 1), (31, 1), (64, 4), (96, 4)):
        operator = _operator(dim=dim, heads=heads)
        assert operator(torch.rand(1, 40, 3)).y.shape == (1, 40, 2)


def test_a_non_three_dimensional_input_is_refused_instead_of_dropped():
    with pytest.raises(ValueError, match="in_dim"):
        GeometryTokenOperator(in_dim=2, out_dim=1, **SMALL)
    with pytest.raises(ValueError, match=r"\(B, M, 3\)"):
        _operator()(torch.rand(1, 40, 2))


def test_the_scaffold_name_is_validated():
    with pytest.raises(ValueError, match="scaffold"):
        GeometryTokenOperator(out_dim=1, scaffold="learnable", **SMALL)


def test_encode_once_decode_many_matches_a_single_call():
    """The caching contract: the latent does not depend on the queries, so encoding once and decoding twice is exact."""
    op = _operator(sample_points=4096, seed=0)
    op.eval()
    geometry = torch.rand(1, 300, 3)
    first, second = torch.rand(1, 64, 3), torch.rand(1, 128, 3)
    with torch.no_grad():
        together = op.encode(geometry)
        cached = (op.decode(first, together), op.decode(second, together))
        direct = (op(first, geometry=geometry).y, op(second, geometry=geometry).y)
    for a, b in zip(cached, direct, strict=True):
        assert torch.allclose(a, b, atol=1e-6)
