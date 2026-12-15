"""Registry and catalog for neural operator model family."""
from __future__ import annotations

from dataclasses import dataclass

from .base import NeuralOperatorBase
from .chebyshev import (
    ChebyshevBranchOperator,
    ChebyshevPolynomialNeuralOperator,
    HadamardDeepONet,
)
from .deeponet import DeepONet
from .fno import FNO2d, FNO3d, FourierNeuralOperator
from .geo_transolver import GeoTransolver
from .geotokens import GeometryTokenOperator
from .gno import GalerkinNeuralOperator
from .ms_deeponet import MultiScaleDeepONet
from .pino import PhysicsInformedNeuralOperator
from .transolver import Transolver, TransolverLite
from .uno import UniversalUNO

_REGISTRY: dict[str, type[NeuralOperatorBase]] = {
    "deeponet": DeepONet,
    "multiscale_deeponet": MultiScaleDeepONet,

    "fno": FourierNeuralOperator,
    "fourier_neural_operator": FourierNeuralOperator,
    "fno2d": FNO2d,
    "fno3d": FNO3d,

    "gno": GalerkinNeuralOperator,
    "galerkin_neural_operator": GalerkinNeuralOperator,

    "pino": PhysicsInformedNeuralOperator,
    "physics_informed_neural_operator": PhysicsInformedNeuralOperator,

    "uno": UniversalUNO,
    "universal_operator_network": UniversalUNO,

    # native (pure PyTorch) Transolver; "transolver" itself stays reserved for the the imported operator framework bridge
    "transolver_native": Transolver,
    "physics_attention_transolver": Transolver,
    "transolver_lite": TransolverLite,

    # mesh-free geometry-token operator (this repository's implementation of the principles published for
    # a commercial physics-AI platform-SMART; see the module docstring for what is derived and what is ours)
    "geotokens": GeometryTokenOperator,
    "geometry_token_operator": GeometryTokenOperator,

    # Geometry-aware Transolver (clean-room, this repository). The bare name "geotransolver" belongs to the
    # the reference operator framework bridge row of the field benchmark, so ours carries the native suffix and the descriptive alias.
    "geo_transolver": GeoTransolver,
    "geotransolver_native": GeoTransolver,
    "geometry_aware_transolver": GeoTransolver,

    # Chebyshev-basis operators (arXiv:2602.01737) and the Hadamard branch/trunk
    # variant used for multiphase flow (arXiv:2511.02962).
    "cpno": ChebyshevPolynomialNeuralOperator,
    "chebyshev_polynomial_neural_operator": ChebyshevPolynomialNeuralOperator,
    "chebyshev_branch_trunk": ChebyshevBranchOperator,
    "hadamard_deeponet": HadamardDeepONet,
}

# the imported operator framework (an external vendor) models — registered lazily so emmiai-noether is optional
try:
    from .noether_bridge import NOETHER_REGISTRY
    _REGISTRY.update(NOETHER_REGISTRY)
except Exception:
    pass

_NOETHER_KEYS = {
    "upt", "abupt", "anchored_branched_upt", "transformer", "transolver",
    "aero_upt", "aero_abupt", "aero_transformer", "aero_transolver",
}


def register_into_global() -> None:
    from pinneapple_neural.architectures._registry_bridge import register_family_registry

    def capabilities(name: str, cls) -> dict:
        key = name.lower().strip()
        caps = {"predicts": ["u"], "supports_physics_loss": (key in ("pino", "physics_informed_neural_operator"))}

        if key in ("deeponet", "multiscale_deeponet"):
            caps.update({"input_kind": "operator_branch_trunk", "expects": ["u_branch", "coords"]})
            return caps

        if key in ("fno", "fourier_neural_operator"):
            caps.update({"input_kind": "grid_1d", "expects": ["u_grid_1d"]})
            return caps

        if key == "fno2d":
            caps.update({"input_kind": "grid_2d", "expects": ["u_grid_2d"]})
            return caps

        if key == "fno3d":
            caps.update({"input_kind": "grid_3d", "expects": ["u_grid_3d"]})
            return caps

        if key in ("gno", "galerkin_neural_operator"):
            caps.update({"input_kind": "operator_branch_trunk", "expects": ["u_points", "coords_points"]})
            return caps

        if key in ("uno", "universal_operator_network"):
            caps.update({"input_kind": "grid", "expects": ["u_grid"]})
            return caps

        if key in ("pino", "physics_informed_neural_operator"):
            caps.update({"input_kind": "operator_branch_trunk", "expects": ["u", "physics_fn", "physics_data"]})
            return caps

        if key in ("transolver_native", "physics_attention_transolver", "transolver_lite"):
            caps.update({"input_kind": "point_cloud", "expects": ["point_features"]})
            return caps

        if key in ("geo_transolver", "geotransolver_native", "geometry_aware_transolver"):
            # coordinates first (the ball query runs on them), then the node features; no connectivity is needed
            # because the neighbourhood is the radius graph over the coordinates, and a padded batch is read
            # through the mask instead of through the padding's coordinates
            caps.update({"input_kind": "point_cloud_geometry",
                         "expects": ["point_features", "coordinates_first", "mask_optional"]})
            return caps

        if key in ("cpno", "chebyshev_polynomial_neural_operator"):
            caps.update({"input_kind": "point_operator", "expects": ["coords", "theta"]})
            return caps

        if key == "chebyshev_branch_trunk":
            caps.update({"input_kind": "grid_2d_temporal", "expects": ["field_coords", "theta", "times"]})
            return caps

        if key == "hadamard_deeponet":
            caps.update({"input_kind": "grid_2d_temporal", "expects": ["branch_fields", "times"]})
            return caps

        if key.startswith("noether") or key in _NOETHER_KEYS:
            # Mesh/point-cloud transformers (UPT/AB-UPT/Transolver) — closer to
            # graph/mesh models than plain coords; also need the optional
            # emmiai-noether dependency (see noether_bridge.py's _import_noether()).
            caps.update({"input_kind": "graph", "expects": ["graph"]})
            return caps

        caps.update({"input_kind": "grid", "expects": ["u"]})
        return caps

    register_family_registry(_REGISTRY, family="neural_operators", capabilities_getter=capabilities)

@dataclass
class NeuralOperatorCatalog:
    registry: dict[str, type[NeuralOperatorBase]] = None

    def __post_init__(self):
        self.registry = dict(_REGISTRY)

    def list(self):
        return sorted(self.registry.keys())

    def get(self, name: str) -> type[NeuralOperatorBase]:
        key = name.lower().strip()
        if key not in self.registry:
            raise KeyError(f"Unknown neural operator '{name}'. Available: {self.list()}")
        return self.registry[key]

    def build(self, name: str, **kwargs) -> NeuralOperatorBase:
        return self.get(name)(**kwargs)
