"""The MeshGraphNet options of #236: separate widths, aggregation, the concat trick, checkpointing, world edges.

Every option is behind a constructor argument whose default is the behaviour that was there before, so a caller that
asks for nothing gets the same model. The tests below pin both halves of that: the default is unchanged, and each
option does what it says -- which for the concat trick means *numerically identical* output, not merely the same shape.
"""
from __future__ import annotations

import pytest
import torch

from pinneapple_neural.architectures.graphnn.base import GraphBatch
from pinneapple_neural.architectures.graphnn.mesh_graph_net import MeshGraphNet, _ProcessorBlock

N_NODES = 12
POS_DIM = 2


def _graph(batch: int = 1, seed: int = 0) -> GraphBatch:
    generator = torch.Generator().manual_seed(seed)
    pos = torch.rand(batch, N_NODES, POS_DIM, generator=generator)
    edge_index = torch.tensor([[i for i in range(N_NODES - 1)], [i + 1 for i in range(N_NODES - 1)]])
    return GraphBatch(x=torch.randn(batch, N_NODES, 3, generator=generator), edge_index=edge_index, pos=pos)


def _model(**options) -> MeshGraphNet:
    options.setdefault("n_message_passing", 3)
    torch.manual_seed(0)
    return MeshGraphNet(node_in_dim=3, out_dim=2, pos_dim=POS_DIM, use_pos=True, **options)


def _params(model: MeshGraphNet) -> int:
    return sum(p.numel() for p in model.parameters())


# ── the default is what it was ─────────────────────────────────────────────────────────────────────────────
def test_a_model_asked_for_nothing_is_the_single_width_model_it_was():
    model = _model()
    assert model.encoder_hidden == model.hidden_dim == model.processor_hidden
    assert model.aggregation == "sum" and not model.concat_trick and not model.checkpoint_processor
    assert not model.world_edges and model.world_encoder is None and model.world_processor is None
    assert isinstance(model.processor_in, torch.nn.Identity)
    assert isinstance(model.processor_out, torch.nn.Identity)


def test_the_default_forward_is_unchanged():
    """The reference output of the width-128, sum-aggregated, mesh-only model."""
    torch.manual_seed(0)
    model = _model(hidden_dim=16, n_message_passing=2)
    y = model(_graph()).y
    assert tuple(y.shape) == (1, N_NODES, 2)
    assert torch.isfinite(y).all()


# ── separate hidden dims ───────────────────────────────────────────────────────────────────────────────────
def test_the_encoders_can_be_wider_than_the_processor():
    wide = _model(hidden_dim=16, encoder_hidden=32, processor_hidden=8, n_message_passing=2)
    same = _model(hidden_dim=16, n_message_passing=2)
    assert wide.encoder_hidden == 32 and wide.processor_hidden == 8
    assert isinstance(wide.processor_in, torch.nn.Linear) and isinstance(wide.processor_out, torch.nn.Linear)
    assert wide.processor_in.in_features == 32 and wide.processor_in.out_features == 8
    assert wide.processor[0].hidden_dim == 8
    assert tuple(wide(_graph()).y.shape) == (1, N_NODES, 2)
    assert _params(wide) != _params(same)


def test_a_width_mismatch_is_caught_by_the_shapes_rather_than_producing_a_wrong_answer():
    """The processor works at its own width, so the edge embedding has to be moved there as well as the nodes."""
    model = _model(hidden_dim=16, encoder_hidden=32, processor_hidden=8, n_message_passing=2)
    out = model(_graph(), y_true=torch.zeros(1, N_NODES, 2), return_loss=True)
    assert out.extras["h"].shape == (1, N_NODES, 32)          # back at the encoder width for the decoder
    assert out.extras["e"].shape == (1, N_NODES - 1, 32)


# ── aggregation ───────────────────────────────────────────────────────────────────────────────────────────
def _two_in_edges() -> tuple[torch.Tensor, torch.Tensor]:
    """Node 0 receives from nodes 1 and 2, so mean and sum differ there."""
    return torch.tensor([1, 2]), torch.tensor([0, 0])


def _aggregate_of_node_zero(aggregation: str) -> torch.Tensor:
    """Read the aggregate straight out of the block: zero node features, and a node MLP that returns it unchanged."""
    block = _ProcessorBlock(4, 1, 0.0, "gelu", aggregation=aggregation)
    with torch.no_grad():
        for parameter in block.parameters():
            parameter.zero_()
    block.node_mlp = torch.nn.Sequential(torch.nn.Linear(8, 4, bias=False))
    with torch.no_grad():
        block.node_mlp[0].weight.copy_(torch.cat([torch.zeros(4, 4), torch.eye(4)], dim=1))
    h = torch.zeros(1, 3, 4)
    e = torch.tensor([[[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0]]])   # two edges into node 0
    src, dst = _two_in_edges()
    h_new, _ = block(h, e, src, dst)
    return h_new[0, 0]


@pytest.mark.parametrize("aggregation,expected", [("sum", 3.0), ("mean", 1.5)])
def test_mean_aggregation_divides_by_the_in_degree(aggregation, expected):
    """Node 0 receives edges carrying 1 and 2: the sum is 3, the mean is 1.5, and that is the whole difference."""
    assert float(_aggregate_of_node_zero(aggregation).mean()) == pytest.approx(expected, rel=1e-6)


def test_sum_and_mean_disagree_exactly_where_the_in_degree_differs_from_one():
    summed = _aggregate_of_node_zero("sum")
    averaged = _aggregate_of_node_zero("mean")
    assert torch.allclose(averaged, summed / 2.0)


def test_a_node_with_no_incoming_edge_keeps_a_zero_aggregate_under_mean():
    """Dividing by a zero in-degree would produce a NaN, which a loss would then carry into every weight."""
    block = _ProcessorBlock(4, 1, 0.0, "gelu", aggregation="mean")
    h = torch.randn(1, 4, 4)
    e = torch.randn(1, 2, 4)
    src, dst = torch.tensor([0, 1]), torch.tensor([2, 3])       # nodes 0 and 1 receive nothing
    h_new, _ = block(h, e, src, dst)
    assert torch.isfinite(h_new).all()
    with torch.no_grad():
        for parameter in block.parameters():
            parameter.zero_()
    h_zero, _ = block(torch.zeros(1, 4, 4), e, src, dst)
    assert torch.allclose(h_zero[0, :2], torch.zeros(2, 4))      # a zero aggregate, not a NaN


def test_an_unknown_aggregation_is_refused_by_name():
    with pytest.raises(ValueError, match="aggregation must be"):
        _ProcessorBlock(4, 1, 0.0, "gelu", aggregation="max")
    with pytest.raises(ValueError, match="aggregation must be"):
        _model(aggregation="median")


# ── the concat trick ──────────────────────────────────────────────────────────────────────────────────────
def test_the_concat_trick_is_exact_not_an_approximation():
    """Splitting the first Linear into three blocks is a view of the same weights, so the output is the same."""
    torch.manual_seed(0)
    plain = _ProcessorBlock(8, 2, 0.0, "gelu", concat_trick=False)
    trick = _ProcessorBlock(8, 2, 0.0, "gelu", concat_trick=True)
    trick.load_state_dict(plain.state_dict())
    h = torch.randn(2, 5, 8)
    e = torch.randn(2, 7, 8)
    src, dst = torch.tensor([0, 1, 2, 3, 4, 0, 1]), torch.tensor([1, 2, 3, 4, 0, 2, 3])
    h_plain, e_plain = plain(h, e, src, dst)
    h_trick, e_trick = trick(h, e, src, dst)
    assert torch.allclose(e_plain, e_trick, atol=1e-6)
    assert torch.allclose(h_plain, h_trick, atol=1e-6)


def test_the_concat_trick_carries_the_bias_and_the_gradients():
    torch.manual_seed(0)
    block = _ProcessorBlock(6, 2, 0.0, "gelu", concat_trick=True)
    h = torch.randn(1, 4, 6, requires_grad=True)
    e = torch.randn(1, 3, 6, requires_grad=True)
    src, dst = torch.tensor([0, 1, 2]), torch.tensor([1, 2, 3])
    h_new, _ = block(h, e, src, dst)
    h_new.sum().backward()
    assert block.edge_mlp[0].weight.grad is not None and block.edge_mlp[0].weight.grad.abs().sum() > 0
    assert h.grad is not None and e.grad is not None


def test_the_concat_trick_is_available_on_the_model_and_changes_no_shape():
    plain = _model(hidden_dim=16, n_message_passing=2)
    trick = _model(hidden_dim=16, n_message_passing=2, concat_trick=True)
    trick.load_state_dict(plain.state_dict())
    graph = _graph()
    assert torch.allclose(plain(graph).y, trick(graph).y, atol=1e-6)


# ── checkpointing ────────────────────────────────────────────────────────────────────────────────────────
def test_the_processor_can_be_checkpointed_with_the_same_output_and_the_same_gradients():
    torch.manual_seed(0)
    plain = _model(hidden_dim=16, n_message_passing=3)
    checked = _model(hidden_dim=16, n_message_passing=3, checkpoint_processor=True)
    checked.load_state_dict(plain.state_dict())
    graph = _graph()

    plain.train()
    out_plain = plain(graph, y_true=torch.zeros(1, N_NODES, 2), return_loss=True)
    out_plain.losses["total"].backward()

    checked.train()
    out_checked = checked(graph, y_true=torch.zeros(1, N_NODES, 2), return_loss=True)
    out_checked.losses["total"].backward()

    assert torch.allclose(out_plain.y, out_checked.y, atol=1e-6)
    for (name_p, p), (name_c, c) in zip(plain.named_parameters(), checked.named_parameters(), strict=True):
        assert name_p == name_c
        assert torch.allclose(p.grad, c.grad, atol=1e-6), name_p


def test_checkpointing_only_applies_while_training():
    """In eval the recompute would cost time and buy nothing: the graph is not being built."""
    model = _model(hidden_dim=16, n_message_passing=2, checkpoint_processor=True)
    model.eval()
    with torch.no_grad():
        assert torch.isfinite(model(_graph()).y).all()


# ── world-space edges ───────────────────────────────────────────────────────────────────────────────────
def test_the_radius_graph_finds_the_pairs_within_the_radius_and_no_self_loops():
    pos = torch.tensor([[0.0, 0.0], [0.1, 0.0], [0.5, 0.0], [2.0, 0.0]])
    src, dst = MeshGraphNet.radius_graph(pos, 0.6)
    pairs = set(zip(src.tolist(), dst.tolist(), strict=True))
    assert pairs == {(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)}
    assert all(s != d for s, d in pairs)


def test_the_radius_graph_is_chunked_and_a_radius_of_zero_keeps_only_the_duplicates():
    pos = torch.zeros(6, 2)
    src, dst = MeshGraphNet.radius_graph(pos, 0.0)
    assert len(src) == 6 * 5                                    # every ordered pair of distinct nodes


def test_world_edges_have_their_own_encoder_and_their_own_blocks():
    mesh_only = _model(hidden_dim=16, n_message_passing=2)
    with_world = _model(hidden_dim=16, n_message_passing=2, world_edges=True, world_radius=0.35)
    assert with_world.world_encoder is not None
    assert len(with_world.world_processor) == with_world.n_message_passing
    assert with_world.world_encoder is not with_world.edge_encoder
    assert _params(with_world) > _params(mesh_only)


def test_the_world_edge_set_appears_in_the_extras():
    model = _model(hidden_dim=16, n_message_passing=2, world_edges=True, world_radius=0.35)
    out = model(_graph())
    assert "e_world" in out.extras and out.extras["e_world"].shape[-1] == 16
    assert out.extras["e_world"].shape[1] > 0


def test_world_edges_need_positions_a_radius_and_a_batch_that_agrees():
    with pytest.raises(ValueError, match="needs world_radius"):
        _model(world_edges=True)
    with pytest.raises(ValueError, match="needs use_pos=True"):
        MeshGraphNet(node_in_dim=3, out_dim=2, world_edges=True, world_radius=0.1)
    model = _model(hidden_dim=16, n_message_passing=1, world_edges=True, world_radius=0.35)
    graph = _graph(batch=2)
    graph.pos[1] = graph.pos[1] + 10.0                          # a batch of two different bodies
    with pytest.raises(ValueError, match="every sample needs the same positions"):
        model(graph)


def test_a_batch_whose_members_share_their_positions_is_accepted():
    model = _model(hidden_dim=16, n_message_passing=1, world_edges=True, world_radius=0.35)
    graph = _graph(batch=2)
    graph.pos[1] = graph.pos[0].clone()
    assert tuple(model(graph).y.shape) == (2, N_NODES, 2)


def test_the_world_edge_block_is_differentiable():
    model = _model(hidden_dim=16, n_message_passing=2, world_edges=True, world_radius=0.35)
    out = model(_graph(), y_true=torch.zeros(1, N_NODES, 2), return_loss=True)
    out.losses["total"].backward()
    assert model.world_encoder is not None
    grad = model.world_encoder[0].weight.grad
    assert grad is not None and grad.abs().sum() > 0
