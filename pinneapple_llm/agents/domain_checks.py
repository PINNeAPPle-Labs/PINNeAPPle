"""Required domain evidence, including currently unavailable producers."""
DOMAIN_REQUIREMENTS = {
    "formulation": [
        "formulation.units",
        "formulation.well_posed"
    ],
    "cfd": [
        "field.residual",
        "field.conservation",
        "field.reference",
        "cfd.mesh_convergence"
    ],
    "structural": [
        "structural.equilibrium",
        "field.boundary",
        "structural.mesh_convergence"
    ],
    "thermal": [
        "field.conservation",
        "field.reference"
    ],
    "em": [
        "em.maxwell_residual",
        "field.reference"
    ],
    "surrogates": [
        "surrogate.heldout",
        "surrogate.baseline",
        "surrogate.inference_cost"
    ],
    "pinn": [
        "field.residual",
        "field.boundary",
        "pinn.initial_condition"
    ],
    "verification": [
        "field.reference",
        "field.residual"
    ],
    "inverse": [
        "inverse.identifiability",
        "inverse.intervals"
    ],
    "discovery": [
        "discovery.coefficient_stability",
        "discovery.rollout"
    ],
    "optimization": [
        "optimization.feasibility",
        "optimization.kkt",
        "optimization.refined_reference"
    ],
    "rom": [
        "pod_galerkin.interpolation",
        "pod_galerkin.stability",
        "pod_galerkin.speedup"
    ],
    "multiphysics": [
        "coupling.convergence",
        "coupling.monolithic",
        "closed_form",
        "coupling.interface_balance"
    ],
    "twin": [
        "twin.innovation",
        "twin.drift",
        "twin.calibration"
    ],
    "data": [
        "data.units",
        "data.missingness",
        "data.leakage",
        "data.provenance"
    ],
    "report": [
        "report.evidence_lineage"
    ]
}

def capability_gaps(spec, contracts):
    available = set().union(*(contracts[name].checks for name in spec.tools))
    return sorted(set(DOMAIN_REQUIREMENTS.get(spec.domain, ())) - available)
