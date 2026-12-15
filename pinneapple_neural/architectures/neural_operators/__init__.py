from .base import NeuralOperatorBase, OperatorOutput
from .chebyshev import (
    ChebyshevBranchOperator,
    ChebyshevPolynomialNeuralOperator,
    HadamardDeepONet,
    ModulatedPolynomialLayer,
    chebyshev_basis,
    chebyshev_features,
)
from .fno import FNO2d, FourierNeuralOperator, MLPFNOSurrogate
from .geo_transolver import GeometricSliceAttention, GeoTransolver, ball_query, suggest_radius
from .geotokens import GeometryTokenOperator, ModulatedPositionalEncoding
from .registry import NeuralOperatorCatalog
from .transolver import PhysicsAttention, Transolver, TransolverLite

# the imported operator framework (an external vendor) — optional; None if emmiai-noether is not installed
try:
    from .noether_bridge import (
        NoetherABUPT,
        NoetherAeroABUPT,
        NoetherAeroTransformer,
        NoetherAeroTransolver,
        NoetherAeroUPT,
        NoetherModelConfig,
        NoetherTransformer,
        NoetherTransolver,
        NoetherUPT,
    )
except Exception:
    NoetherUPT = None                # type: ignore
    NoetherABUPT = None              # type: ignore
    NoetherTransformer = None        # type: ignore
    NoetherTransolver = None         # type: ignore
    NoetherAeroUPT = None            # type: ignore
    NoetherAeroABUPT = None          # type: ignore
    NoetherAeroTransformer = None    # type: ignore
    NoetherAeroTransolver = None     # type: ignore
    NoetherModelConfig = None        # type: ignore

__all__ = [
    "NeuralOperatorBase",
    "OperatorOutput",
    "NeuralOperatorCatalog",
    "FourierNeuralOperator",
    "FNO2d",
    "MLPFNOSurrogate",
    "Transolver",
    "TransolverLite",
    "PhysicsAttention",
    "GeometryTokenOperator",
    "ModulatedPositionalEncoding",
    "GeoTransolver",
    "GeometricSliceAttention",
    "ball_query",
    "suggest_radius",
    "ChebyshevPolynomialNeuralOperator",
    "ChebyshevBranchOperator",
    "HadamardDeepONet",
    "ModulatedPolynomialLayer",
    "chebyshev_basis",
    "chebyshev_features",
    # the imported operator framework
    "NoetherUPT",
    "NoetherABUPT",
    "NoetherTransformer",
    "NoetherTransolver",
    "NoetherAeroUPT",
    "NoetherAeroABUPT",
    "NoetherAeroTransformer",
    "NoetherAeroTransolver",
    "NoetherModelConfig",
]
