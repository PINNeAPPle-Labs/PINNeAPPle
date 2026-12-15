"""pinneapple_models — compatibility shim.

Re-exports from pinneapple_neural.architectures so that legacy code importing
``from pinneapple_models.*`` continues to work.

All new code should import directly from ``pinneapple_neural.architectures``.
"""
from pinneapple_neural.architectures import (
    BaseModel,
    ModelCatalog,
    ModelRegistry,
)
from pinneapple_neural.architectures import capabilities as _capabilities
from pinneapple_neural.architectures.graphnn.base import GraphBatch, GraphOutput
from pinneapple_neural.architectures.graphnn.mesh_graph_net import MeshGraphNet
from pinneapple_neural.architectures.modified_mlp import ModifiedMLP
from pinneapple_neural.architectures.neural_operators.deeponet import DeepONet
from pinneapple_neural.architectures.neural_operators.fno import FNO2d, FourierNeuralOperator

# Top-level convenience re-exports
from pinneapple_neural.architectures.pinns.vanilla import VanillaPINN
from pinneapple_neural.architectures.siren import SIREN


# Sub-namespace aliases used by legacy examples
class _PINNsNamespace:
    VanillaPINN = VanillaPINN
    SIREN       = SIREN
    ModifiedMLP = ModifiedMLP
    try:
        from pinneapple_neural.architectures.pinns.xtfc import XTFC
    except Exception:
        XTFC = None

class _NeuralOperatorsNamespace:
    FourierNeuralOperator = FourierNeuralOperator
    FNO2d     = FNO2d
    DeepONet  = DeepONet

class _GraphNNNamespace:
    MeshGraphNet = MeshGraphNet
    GraphBatch   = GraphBatch

pinns            = _PINNsNamespace()
neural_operators = _NeuralOperatorsNamespace()
graphnn          = _GraphNNNamespace()

try:
    from pinneapple_neural.architectures._catalog import register_all
except Exception:
    def register_all(): pass  # type: ignore

def registry():
    return ModelRegistry


def capabilities():
    """Every registered architecture with the dimension and geometry it accepts (see the module)."""
    return _capabilities.capabilities()


def find(**constraints):
    """Registered models satisfying every constraint; no constraint is relaxed."""
    return _capabilities.find(**constraints)


def explain(**constraints):
    """What matched, or which constraint removed everything."""
    return _capabilities.explain(**constraints)


def cost(name):
    """Parameters, memory and time for one architecture, measured on the instance the probe builds."""
    from pinneapple_neural.architectures.costs import measure

    return measure(name)


def costs():
    """Every registered architecture with its measured cost, sorted by parameter count."""
    from pinneapple_neural.architectures.costs import table

    return table()


def cost_summary():
    """How many architectures have a measured cost, and the span of the ones that do."""
    from pinneapple_neural.architectures.costs import summary

    return summary()

catalog = ModelCatalog

__all__ = [
    "BaseModel", "ModelRegistry", "ModelCatalog",
    "VanillaPINN", "SIREN", "ModifiedMLP",
    "FourierNeuralOperator", "FNO2d", "DeepONet",
    "MeshGraphNet", "GraphBatch", "GraphOutput",
    "pinns", "neural_operators", "graphnn",
    "register_all", "registry", "catalog",
    "capabilities", "find", "explain",
    "cost", "costs", "cost_summary",
]
