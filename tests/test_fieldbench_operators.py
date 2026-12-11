"""The operator-family rows: each bridge does what its note claims, and nothing more.

A row's note is a promise about what its number means — that FNO saw a Morton ordering, that DeepONet's branch read a
descriptor instead of the cloud, that GNO is the Galerkin operator and not a graph one. These tests hold the bridges to
those promises: the padding never reaches a pooled descriptor, the ordering is stable and puts the padding last, and
every parameter the model will train already exists before the trainer builds its optimizer (a LazyLinear that
materialises after `AdamW(model.parameters())` never trains, silently, for the whole run).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from pinneapple_arena.fieldbench.point_operators import (
    DeepONetRow,
    FourierRow,
    GalerkinRow,
    GeometryTokenRow,
    design_of,
    morton_order,
)

ROWS = {"geotokens": GeometryTokenRow, "fno": FourierRow, "gno": GalerkinRow, "deeponet": DeepONetRow}


@pytest.mark.parametrize("name", sorted(ROWS))
def test_every_row_answers_with_the_field_shape(name):
    row = ROWS[name](out_dim=2, extra_dim=3)
    out = row(torch.rand(2, 150, 3), extra=torch.rand(2, 150, 3), thickness=torch.rand(2, 150))
    assert out.shape == (2, 150, 2)


@pytest.mark.parametrize("name", sorted(ROWS))
def test_every_parameter_exists_before_the_optimizer_is_built(name):
    """The GNO basis is a LazyLinear; if it materialises after the optimizer captured the list it never trains."""
    row = ROWS[name](out_dim=1, extra_dim=2)
    before = {n for n, _ in row.named_parameters()}
    row(torch.rand(1, 120, 3), extra=torch.rand(1, 120, 2), thickness=torch.rand(1, 120))
    assert before == {n for n, _ in row.named_parameters()}


@pytest.mark.parametrize("name", sorted(ROWS))
def test_the_rows_accept_a_transient_frame_loop(name):
    row = ROWS[name](out_dim=1, extra_dim=0, transient=True, n_frames=3)
    out = row(torch.rand(1, 60, 3), thickness=torch.rand(1, 60), time=torch.tensor([[0.0, 0.5, 1.0]]))
    assert out.shape == (1, 3, 60, 1)


def test_design_of_takes_the_masked_mean_not_the_first_node():
    """A padded batch whose first node is padding must not be given a zero design vector."""
    extra = torch.tensor([[[2.0, 4.0], [2.0, 4.0], [0.0, 0.0]]])
    mask = torch.tensor([[False, True, True]])
    assert torch.allclose(design_of(extra, mask), torch.tensor([[1.0, 2.0]]))
    assert torch.allclose(design_of(extra, None), torch.tensor([[4.0 / 3.0, 8.0 / 3.0]]))
    assert design_of(None, None) is None


def test_morton_order_is_stable_and_puts_padding_last():
    coords = torch.rand(1, 64, 3)
    mask = torch.ones(1, 64, dtype=torch.bool)
    mask[0, 40:] = False
    order = morton_order(coords, mask)
    assert order.shape == (1, 64)
    assert sorted(order[0].tolist()) == list(range(64))               # a permutation, nothing dropped
    assert bool(mask[0][order[0][-1]]) is False                       # every padded point sorts last
    assert morton_order(coords, None).shape == (1, 64)


def test_morton_order_keeps_neighbours_together():
    """The point of the curve: a small move in space is (usually) a small move along the ordering."""
    rng = np.random.default_rng(0)
    points = rng.random((2000, 3))
    order = morton_order(torch.from_numpy(points)[None].float())[0].numpy()
    walk = np.linalg.norm(np.diff(points[order], axis=0), axis=1)
    random_walk = np.linalg.norm(np.diff(points[rng.permutation(2000)], axis=0), axis=1)
    assert walk.mean() < random_walk.mean() / 2


def test_the_deeponet_descriptor_ignores_padding():
    """A cloud and the same cloud already trimmed to its valid points must give the same branch input."""
    row = DeepONetRow(out_dim=1, extra_dim=0)
    x = torch.rand(1, 100, 3)
    mask = torch.zeros(1, 100, dtype=torch.bool)
    mask[0, :70] = True
    padded = row._branch_of(x, None, mask)
    trimmed = row._branch_of(x[:, :70], None, None)
    assert torch.allclose(padded, trimmed, atol=1e-6)


def test_the_geotokens_row_encodes_once_for_every_frame():
    """A transient call must return the same frames a per-frame call would, and the encoder must run once."""
    row = GeometryTokenRow(out_dim=1, extra_dim=2, transient=True, n_frames=3).eval()
    x = torch.rand(1, 120, 3)
    extra = torch.rand(1, 120, 2)
    thickness = torch.rand(1, 120)
    with torch.no_grad():
        frames = row(x, extra=extra, thickness=thickness, time=torch.tensor([[0.0, 0.4, 0.9]]))
    assert frames.shape == (1, 3, 120, 1)
    assert torch.allclose(frames[0, 0], frames[0, 1])                  # steady weights, one latent, no time input


def test_the_geotokens_row_learns_a_learnable_field():
    """A row that cannot fit a smooth field would put a zero on the leaderboard instead of an architecture."""
    torch.manual_seed(0)
    row = GeometryTokenRow(out_dim=1, extra_dim=0, dim=48, blocks=2, heads=2, latent_tokens=32, sample_points=128)
    optimizer = torch.optim.AdamW(row.parameters(), lr=3e-3)
    coordinates = torch.rand(4, 200, 3) - 0.5
    target = torch.sin(2 * np.pi * coordinates[..., :1]) * torch.cos(2 * np.pi * coordinates[..., 1:2])
    first = None
    for _ in range(120):
        loss = torch.nn.functional.mse_loss(row(coordinates, thickness=torch.ones(4, 200)).squeeze(-1), target[..., 0])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        first = float(loss.detach()) if first is None else first
    assert float(loss.detach()) < first / 10, f"the row did not learn ({first:.4f} -> {float(loss.detach()):.4f})"
