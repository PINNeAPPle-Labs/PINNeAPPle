from __future__ import annotations
"""Registry and catalog for PINN model family."""

from dataclasses import dataclass

from .base import PINNBase
from .vanilla import VanillaPINN
from .inverse import InversePINN
from .pielm import PIELM
from .pinn_lstm import PINNLSTM
from .pinnsformer import PINNsFormer
from .pinnsformer_paper import PINNsFormerPaper
from .vpinn import VPINN
from .xpinn import XPINN
from .xtfc import XTFC


_REGISTRY: dict[str, type[PINNBase]] = {
    "vanilla_pinn": VanillaPINN,
    "pinn": VanillaPINN,
    "vanilla": VanillaPINN,

    "inverse_pinn": InversePINN,
    "inv_pinn": InversePINN,

    "pielm": PIELM,
    "pi_elm": PIELM,

    "pinn_lstm": PINNLSTM,

    "pinnsformer": PINNsFormer,
    "pinn_former": PINNsFormer,
    "pinnsformer_paper": PINNsFormerPaper,
    "pinnsformer_zhao": PINNsFormerPaper,

    "vpinn": VPINN,
    "variational_pinn": VPINN,

    "xpinn": XPINN,

    # The canonical key for the TFC-constrained architecture. It is *not* the X-TFC this repository measured against
    # closed forms and published tables: that one is the solver in ``pinneapple_simulation.numerical_solvers``
    # (``xtfc_pde`` / ``xtfc_ivp`` / ``xtfc_subdomain`` / ``xtfc_general``, catalog S8, status validated). This class
    # is a ``PINNBase`` whose free function is trained here, and nothing but its own contract tests covers it. The
    # bare ``xtfc`` key stays as the old spelling so existing flows keep resolving.
    "xtfc_pinn": XTFC,
    "xtfc": XTFC,
    "extreme_tfc": XTFC,
}

def register_into_global() -> None:
    from pinneapple_neural.architectures._registry_bridge import register_family_registry

    def capabilities(name: str, cls) -> dict:
        # PINNLSTM.forward(*inputs) requires exactly in_dim separate 1-column
        # tensors and internally reshapes to (B, seq_len, in_dim) — a real
        # sequence model wearing a PINN name, unlike every other class here
        # (VanillaPINN/InversePINN/PIELM/PINNsFormerPaper/VPINN/XTFC all accept a
        # single (N, in_dim) tensor via forward(x, ...) or forward(*inputs)
        # with inputs=(x,)).
        if cls is PINNLSTM:
            return {"input_kind": "sequence", "expects": ["x_past"], "predicts": ["u"]}
        # PINNsFormer splits a flat (N, in_dim) batch into chunks of seq_len points and attends across each chunk,
        # so u at a point depends on the other points of its chunk: not pointwise. The paper's model, where the
        # sequence is one point and its time-shifted copies, is PINNsFormerPaper (pointwise).
        if cls is PINNsFormer:
            return {"input_kind": "sequence", "expects": ["x"], "predicts": ["u"]}
        return {"input_kind": "pointwise_coords", "expects": ["x"], "predicts": ["u"]}

    register_family_registry(_REGISTRY, family="pinns", capabilities_getter=capabilities)

@dataclass
class PINNCatalog:
    registry: dict[str, type[PINNBase]] = None

    def __post_init__(self):
        self.registry = dict(_REGISTRY)

    def list(self):
        return sorted(self.registry.keys())

    def get(self, name: str) -> type[PINNBase]:
        key = name.lower().strip()
        if key not in self.registry:
            raise KeyError(f"Unknown pinn model '{name}'. Available: {self.list()[:20]} ...")
        return self.registry[key]

    def build(self, name: str, **kwargs) -> PINNBase:
        cls = self.get(name)
        return cls(**kwargs)
