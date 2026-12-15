"""Studio workflow role declarations, not executable adapters."""
STUDIO_AGENTS = {
    "twin-builder": ("twin", ("data", "model", "verification")),
    "twin-monitor": ("twin", ("observations", "drift", "calibration")),
    "surrogate-factory": ("surrogate", ("dataset", "training", "benchmark")),
    "architecture-selector": ("surrogate", ("problem", "benchmark")),
    "training-optimizer": ("surrogate", ("training", "holdout")),
    "active-learning-agent": ("surrogate", ("uncertainty", "simulation")),
    "solver-orchestrator": ("solver", ("problem", "solver", "verification")),
    "cad-engineer": ("geometry", ("geometry", "parameters")),
    "mesh-engineer": ("geometry", ("mesh", "convergence")),
    "experiment-designer": ("experiments", ("design", "budget")),
    "pipeline-builder": ("pipelines", ("graph", "contracts")),
    "model-registry-agent": ("registry", ("model", "version", "evidence")),
    "dashboard-builder": ("dashboard", ("dataset", "visualization")),
    "deployment-agent": ("deployment", ("model", "approval")),
    "veriphysics-controller": ("verification", ("policy", "evidence")),
    "project-orchestrator": ("projects", ("plan", "dependencies")),
}

def studio_cards():
    return {name: {"name": name, "module": module, "required_artifacts": artifacts,
                   "execution_status": "declared",
                   "requires_host_approval": True,
                   "verification": "workspace GradePolicy"}
            for name, (module, artifacts) in STUDIO_AGENTS.items()}
