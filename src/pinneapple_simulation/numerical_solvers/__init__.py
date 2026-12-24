from .base import SolverBase, SolverOutput
from .bekker_wong import BekkerWongSolver
from .cfd_pipeline import CADToCFDPipeline, CFDMesh, NSFlowSolver
from .crash_cases import DESIGN_BOUNDS as CRASH_DESIGN_BOUNDS
from .crash_cases import Assembly as CrashAssembly
from .crash_cases import bumper_beam_assembly, pole_impact
from .crash_cases import sample_design as sample_crash_design
from .crash_fem import CrashResult, CrashSolver, Material, RigidPole, RigidWall, qoi_from_history
from .elasticity2d import PlaneStressResult, RectMesh2D, solve_plane_stress
from .fdm3d import (
    ChannelFlowConfig3D,
    ChannelFlowSolver3D,
    ElasticWave3D,
    ElasticWaveConfig3D,
    FDM3DSolver,
    HeatConduction3D,
    HeatConfig3D,
    LidDrivenCavityConfig3D,
    LidDrivenCavitySolver3D,
    NavierStokes3D,
    NavierStokesConfig3D,
    SolverOutput3D,
)
from .pic_flip import PICFLIP2D, PICFLIPConfig, project_mac
from .problem_runner import generate_pinn_dataset
from .registry import SolverCatalog, SolverRegistry, SolverSpec, register_all

# Optional bridges (graceful import — not installed in all environments)
try:
    from .openfoam_bridge import (
        OpenFOAMBridge,
        extract_fields,
        generate_case,
        openfoam_to_dataset,
        run_openfoam,
    )
    _OPENFOAM_AVAILABLE = True
except Exception:
    _OPENFOAM_AVAILABLE = False

try:
    from .fenics_bridge import FEnicsBridge
    _FENICS_AVAILABLE = True
except Exception:
    _FENICS_AVAILABLE = False


def openfoam_available() -> bool:
    """Return True if the OpenFOAM bridge is importable."""
    return _OPENFOAM_AVAILABLE


def fenics_available() -> bool:
    """Return True if the FEniCS bridge is importable."""
    return _FENICS_AVAILABLE


__all__ = [
    "SolverBase",
    "SolverOutput",
    "SolverRegistry",
    "SolverSpec",
    "register_all",
    "SolverCatalog",
    "generate_pinn_dataset",
    "PICFLIP2D", "PICFLIPConfig", "project_mac",
    "openfoam_available",
    "fenics_available",
    "BekkerWongSolver",
    # explicit crash dynamics and the pole-impact coupon
    "CrashSolver", "CrashResult", "Material", "RigidPole", "RigidWall", "qoi_from_history",
    "CrashAssembly", "bumper_beam_assembly", "pole_impact", "sample_crash_design", "CRASH_DESIGN_BOUNDS",
    # plane stress on a structured Q4 mesh
    "RectMesh2D", "PlaneStressResult", "solve_plane_stress",
    # CAD-to-CFD pipeline (Feature 20)
    "CFDMesh",
    "NSFlowSolver",
    "CADToCFDPipeline",
    # 3D FDM
    "FDM3DSolver",
    "SolverOutput3D",
    "HeatConfig3D",
    "HeatConduction3D",
    "NavierStokesConfig3D",
    "NavierStokes3D",
    "ElasticWaveConfig3D",
    "ElasticWave3D",
    "LidDrivenCavityConfig3D",
    "LidDrivenCavitySolver3D",
    "ChannelFlowConfig3D",
    "ChannelFlowSolver3D",
]

if _OPENFOAM_AVAILABLE:
    __all__ += ["OpenFOAMBridge", "generate_case", "run_openfoam", "extract_fields", "openfoam_to_dataset"]

if _FENICS_AVAILABLE:
    __all__ += ["FEnicsBridge"]
