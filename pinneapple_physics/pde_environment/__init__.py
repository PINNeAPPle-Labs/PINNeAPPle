from .builder import ProblemBuilder
from .conditions import (
    ConditionSpec,
    DataConstraint,
    DirichletBC,
    InitialCondition,
    NeumannBC,
    RobinBC,
)
from .consistency import Finding, InconsistentProblem, check, require_consistent
from .identifiability import (
    Component,
    Identifiability,
    UnderDetermined,
    analyse,
    require_identifiable,
)
from .presets.academics import burgers_1d_default, laplace_2d_default, poisson_2d_default
from .presets.cfd import (
    channel_flow_3d,
    lid_driven_cavity_3d,
    ns_incompressible_2d_default,
    ns_incompressible_3d_default,
    pipe_flow_3d,
)
from .presets.industry import (
    darcy_pressure_only_3d_default,
    helmholtz_acoustics_3d_default,
    linear_elasticity_3d_default,
    reaction_diffusion_2d_default,
    steady_heat_conduction_3d_default,
    transient_heat_3d_default,
    wave_ultrasound_3d_default,
)
from .presets.registry import get_preset, list_presets, register_preset
from .scales import ScaleSpec
from .spec import PDETermSpec, ProblemSpec

try:
    from .presets.structural import (
        drill_pipe_torsion_default,
        linear_elasticity_3d,
        plane_strain_2d_default,
        plane_stress_2d_default,
        thermoelasticity_2d_default,
        von_mises_2d_default,
    )
except ImportError:
    pass

from .capabilities import (
    PDEFamily,
    get_pde_family,
    identify_pde,
    list_pde_families,
    suggest_problem_spec,
)
from .turbulence_presets import (
    SST_CONSTS,
    DynamicSmagorinskyResiduals,
    KOmegaSSTResiduals,
    SmagorinskyResiduals,
    SpalartAllmarasResiduals,
    WALEResiduals,
    apply_stencil,
    filter_stencil,
    get_rans_preset,
    van_driest,
)

__all__ = [
    "Component",
    "Identifiability",
    "UnderDetermined",
    "analyse",
    "require_identifiable",
    "PDETermSpec",
    "ProblemSpec",
    "ScaleSpec",
    "ConditionSpec",
    "DirichletBC",
    "NeumannBC",
    "RobinBC",
    "InitialCondition",
    "DataConstraint",
    "burgers_1d_default",
    "laplace_2d_default",
    "poisson_2d_default",
    "ns_incompressible_2d_default",
    "ns_incompressible_3d_default",
    "lid_driven_cavity_3d",
    "channel_flow_3d",
    "pipe_flow_3d",
    "steady_heat_conduction_3d_default",
    "transient_heat_3d_default",
    "linear_elasticity_3d_default",
    "darcy_pressure_only_3d_default",
    "helmholtz_acoustics_3d_default",
    "wave_ultrasound_3d_default",
    "reaction_diffusion_2d_default",
    "ProblemBuilder",
    "check",
    "require_consistent",
    "Finding",
    "InconsistentProblem",
    "get_preset",
    "list_presets",
    "register_preset",
    "plane_stress_2d_default",
    "plane_strain_2d_default",
    "von_mises_2d_default",
    "linear_elasticity_3d",
    "drill_pipe_torsion_default",
    "thermoelasticity_2d_default",
    # RANS/LES turbulence presets (Feature 10)
    "SST_CONSTS",
    "KOmegaSSTResiduals",
    "SpalartAllmarasResiduals",
    "WALEResiduals",
    "SmagorinskyResiduals",
    "DynamicSmagorinskyResiduals",
    "van_driest",
    "filter_stencil",
    "apply_stencil",
    "get_rans_preset",
    # PDE family knowledge base
    "PDEFamily",
    "list_pde_families",
    "get_pde_family",
    "identify_pde",
    "suggest_problem_spec",
]