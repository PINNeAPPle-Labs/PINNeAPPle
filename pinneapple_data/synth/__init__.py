from .base import SynthConfig, SynthGenerator, SynthOutput
from .curvefit import CurveFitSynthGenerator
from .distributions import DistributionSynthGenerator
from .geometry import GeometrySynthGenerator
from .geometry_cadquery import ParametricCadQuerySynthGenerator, STLTemplateSynthGenerator
from .images import ImageReconstructionSynthGenerator
from .pde import PDESynthGenerator
from .pde_symbolic import SymbolicFDSynthGenerator, make_fd_residual_fn
from .registry import SynthCatalog
from .sample_adapter import (
    PhysicalSampleLike,
    has_pinnego_physical_sample,
    to_physical_sample,
)

__all__ = [
    "SynthGenerator",
    "SynthOutput",
    "SynthConfig",
    "SynthCatalog",
    "PDESynthGenerator",
    "DistributionSynthGenerator",
    "CurveFitSynthGenerator",
    "ImageReconstructionSynthGenerator",
    "GeometrySynthGenerator",
    "has_pinnego_physical_sample",
    "to_physical_sample",
    "PhysicalSampleLike",
    "SymbolicFDSynthGenerator",
    "make_fd_residual_fn",
    "ParametricCadQuerySynthGenerator",
    "STLTemplateSynthGenerator",
]
