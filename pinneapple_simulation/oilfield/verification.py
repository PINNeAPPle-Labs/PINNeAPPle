"""Real VeriPhysics case integration; internal checks are not independent validation."""
from dataclasses import asdict

import numpy as np

from pinneapple_veriphysics.usecase import ValidationProfile
from pinneapple_veriphysics.validation_case import (
    CheckVerdict,
    ModelVersion,
    ProblemRef,
    ValidationCase,
)


def reservoir_case(result):
    water,oil=result.balance_errors()
    mass=float(max(np.max(np.abs(water)),np.max(np.abs(oil))))
    s=result.saturation
    p=result.pressure_pa
    finite=bool(np.isfinite(s).all() and np.isfinite(p).all() and np.isfinite(mass))
    checks=[
        CheckVerdict("phase_balance","physics",finite and mass <= 1e-8,mass if finite else None,1e-8,critical=True),
        CheckVerdict("saturation_bounds","physics",finite and bool(s.min() >= -1e-10 and s.max() <= 1+1e-10),critical=True),
        CheckVerdict("pressure_gradient","physics",finite and bool((np.diff(p,axis=1)<=0).all() and (p>=result.config.outlet_pressure_pa).all()),critical=True),
    ]
    profile=ValidationProfile("Oil-water displacement","industrial","saturation relative L2",5.,
        reference_evidence=("numerical reference",),required_checks=tuple(c.check_id for c in checks),
        critical_quantities=("saturation","pressure"),decision="screen reservoir scenarios")
    case=ValidationCase.open(profile=profile,model=ModelVersion("oilfield-darcy-1d","0.1",
        configuration=tuple(sorted(asdict(result.config).items()))),
        problem=ProblemRef("Incompressible oil-water displacement",pde="Darcy + phase conservation",
        geometry="1-D homogeneous slab"),requested_use="scenario screening",actor="oilfield")
    return case.with_checks(checks,actor="oilfield")
