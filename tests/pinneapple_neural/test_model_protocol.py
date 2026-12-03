"""E4 -- one model protocol: the eleven families share a base, an inference door and a declared signature.

Before this, three partial protocols covered different subsets: ``BaseModel`` (17 of 103 classes), the
``ModelSpec``/adapter dispatch, and ``PhysicsModel`` (5 of 11 families). The tests here hold the line where it now
is: every family base inherits ``BaseModel``, so every model in it has ``predict``, ``save_checkpoint`` and
``input_signature`` -- and a family that loses one fails here instead of at the call site.
"""
from __future__ import annotations

import pytest
import torch

import pinneapple_neural.architectures  # noqa: F401  (registers the families)
from pinneapple_neural.architectures.base import BaseModel, ModelOutput, as_tensor, load_checkpoint
from pinneapple_neural.architectures.convolutions.base import ConvModelBase
from pinneapple_neural.architectures.convolutions.unet import UNet2d
from pinneapple_neural.architectures.graphnn.base import GraphModelBase
from pinneapple_neural.architectures.neural_operators.base import NeuralOperatorBase
from pinneapple_neural.architectures.pinns.base import PINNBase
from pinneapple_neural.architectures.registry import ModelRegistry
from pinneapple_neural.architectures.rom.base import ROMBase
from pinneapple_neural.architectures.transformers.base import TimeSeriesModelBase

#: One registered model per family, with the smallest constructor arguments that build it. The arguments are part of
#: the contract: a family whose constructor changes shape should break this table, not a campaign.
FAMILIES = [
    ("vanilla_pinn", {"in_dim": 2, "out_dim": 1}, "pointwise_coords"),
    ("deeponet", {"branch_dim": 2, "trunk_dim": 2, "out_dim": 1}, "operator_branch_trunk"),
    ("gno", {"in_dim": 2, "out_dim": 1}, "operator_branch_trunk"),
    ("fno", {"in_channels": 2, "out_channels": 1}, "grid_1d"),
    ("gnn", {"node_dim": 2, "out_dim": 1}, "graph"),
    ("mesh_graph_net", {"node_in_dim": 2, "out_dim": 1}, "graph"),
    ("transformer", {"in_dim": 2, "out_dim": 1}, "sequence"),
    ("pod", {}, "autoencoder"),
    ("conv2d", {"in_channels": 2, "out_channels": 1}, "grid_2d"),
    ("unet", {}, "grid_2d"),
]


# ── 1. the base is the root ─────────────────────────────────────────────────────────────────────────────────
def test_every_family_base_is_a_BaseModel():
    for base in (PINNBase, NeuralOperatorBase, GraphModelBase, ROMBase, ConvModelBase, TimeSeriesModelBase):
        assert issubclass(base, BaseModel), f"{base.__name__} does not inherit the protocol"
        for method in ("predict", "save_checkpoint", "input_signature", "forward_batch"):
            assert hasattr(base, method), f"{base.__name__} has no {method}"


# ── 2. every registered family builds and declares itself ───────────────────────────────────────────────────
@pytest.mark.parametrize("name,kwargs,kind", FAMILIES, ids=[f[0] for f in FAMILIES])
def test_a_family_builds_and_declares_its_signature(name, kwargs, kind):
    model = ModelRegistry.build(name, **kwargs)
    signature = model.input_signature()
    assert signature["registered_as"], f"{name} is not registered, so it has no declared signature"
    assert signature["kind"] != "undeclared"
    if kind is not None:
        assert signature["kind"].startswith(kind), signature


# ── 3. a checkpoint round-trips for every family, without knowing its constructor ───────────────────────────
@pytest.mark.parametrize("name,kwargs,kind", FAMILIES, ids=[f[0] for f in FAMILIES])
def test_every_family_can_be_checkpointed_and_rebuilt_by_name_alone(name, kwargs, kind, tmp_path):
    model = ModelRegistry.build(name, **kwargs)
    path = tmp_path / f"{name}.pt"
    model.save_checkpoint(str(path))
    rebuilt = load_checkpoint(str(path))                 # no constructor arguments: they travel in the checkpoint
    assert type(rebuilt) is type(model)
    for key, tensor in model.state_dict().items():
        if isinstance(tensor, torch.nn.parameter.UninitializedParameter):
            continue                                     # a lazy layer has no values until its first batch
        assert torch.equal(rebuilt.state_dict()[key], tensor), f"{name}: '{key}' changed through the checkpoint"


def test_a_model_knows_the_name_it_was_registered_under():
    model = ModelRegistry.build("unet")
    assert model.input_signature()["registered_as"] == "unet"
    assert type(model).spec() is not None


# ── 4. one inference door ───────────────────────────────────────────────────────────────────────────────────
def test_predict_is_gradient_and_mode_transparent():
    model = UNet2d(in_channels=1, out_channels=1, base_channels=4, depth=2)
    model.train()
    x = torch.zeros(2, 1, 12, 10, requires_grad=True)
    y = model.predict(x)
    assert isinstance(y, torch.Tensor) and y.shape == (2, 1, 12, 10)
    assert model.training is True, "predict must not move the model out of training mode behind the caller's back"
    y.sum().backward()
    assert x.grad is not None, ("predict is used inside a PINN's own loss (the XPINN interface term); a door that "
                                "severs the graph would turn a training bug into a silent zero gradient")
    with torch.no_grad():
        assert isinstance(model.predict(torch.zeros(1, 1, 8, 8)), torch.Tensor)


def test_the_pinn_predict_and_the_shared_door_are_the_same_door():
    model = ModelRegistry.build("vanilla_pinn", in_dim=2, out_dim=1)
    x = torch.rand(5, 2)
    assert torch.allclose(model.predict(x), as_tensor(model.forward(x)))


def test_as_tensor_unwraps_every_family_output():
    y = torch.zeros(3, 1)
    assert as_tensor(y) is y
    assert as_tensor(ModelOutput(y=y)) is y
    assert as_tensor((y, "losses")) is y

    class _Named:
        def __init__(self, value):
            self.y = value

    assert as_tensor(_Named(y)) is y
    with pytest.raises(TypeError, match="cannot read a prediction"):
        as_tensor(42)


# ── 5. the U-Net that did not exist ────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("size", [(16, 16), (63, 97), (31, 32), (7, 5)])
def test_the_unet_returns_the_shape_it_was_given(size):
    model = UNet2d(in_channels=1, out_channels=1, base_channels=4, depth=2)
    y = model.predict(torch.zeros(1, 1, *size))
    assert y.shape == (1, 1, *size), "a field model that changes the grid is measuring a different case"


def test_the_unet_is_deterministic_in_eval_mode():
    model = UNet2d(in_channels=1, out_channels=1, base_channels=4, depth=2).eval()
    x = torch.rand(1, 1, 20, 20)
    with torch.no_grad():
        assert torch.equal(model.forward(x).y, model.forward(x).y)


def test_the_unet_is_buildable_by_name_and_registered_under_its_aliases():
    from pinneapple_neural.architectures.convolutions.registry import _REGISTRY as conv_models
    for alias in ("unet", "u_net", "unet2d"):
        assert conv_models[alias] is UNet2d, "the family registry resolves the alias"
    assert type(ModelRegistry.build("unet")) is UNet2d, "and the global registry has the canonical name"
    assert ModelRegistry.build("unet").input_signature()["kind"] == "grid_2d"


def test_a_unet_without_downsampling_is_refused():
    with pytest.raises(ValueError, match="at least 1"):
        UNet2d(depth=0)


# ── 6. GINO: the refusal is the decision, and it is still declared ─────────────────────────────────────────
def test_gino_is_still_declared_as_not_implemented_and_says_why():
    from pinneapple_analysis.surrogate.geometry import FAMILIES

    gino = FAMILIES["gino"]
    assert gino.implemented is False, ("GINO is a dependency decision (torch-scatter or a regridding of our own), not "
                                       "a missing file: if it starts 'working' without that, it is lying")
    assert gino.note, "the refusal must carry its reason, not just a flag"
