"""External skill discovery manifest; no automatic download or execution.

Upstream: https://github.com/BaratiLab/mechanical-engineering-skills
License: MIT (upstream README); retain notices when importing code.
Citation: Chandrasekhar et al., Mechanical Engineering Skills (2026).
"""
GROUPS = {
    "cad": [
        "cadsmith-text-to-cad",
        "query2cad-freecad",
        "parametric-part-cad",
        "sketch-to-cad",
        "drawing-gdt-review",
        "linkage-synthesis",
        "llm-mechanical-designer",
        "machine-element-sizing"
    ],
    "analysis": [
        "cfd-simulation-setup",
        "stress-field-surrogate",
        "lattice-inverse-design",
        "equation-discovery",
        "quick-fea",
        "tolerance-stackup",
        "thermal-fluids-calc",
        "material-selection",
        "design-review-package",
        "engineering-calc-report"
    ],
    "manufacturing": [
        "agentscad-fdm-dfam",
        "dfm-review",
        "mechanical-teardown",
        "image2gcode",
        "lpbf-defect-prediction",
        "am-alloy-screening",
        "sls-process-optimization",
        "meltpool-geometry",
        "llm-3d-print-monitor",
        "thermal-porosity",
        "lpbf-superres",
        "am-literature-rag"
    ],
    "education": [
        "worked-problem-generator",
        "mechanics-visuals"
    ]
}
UPSTREAM = "https://github.com/BaratiLab/mechanical-engineering-skills"
AGENTS = {
    "cad": ("cad-engineer", "design-optimizer"),
    "analysis": ("cfd-engineer", "structural-engineer", "thermal-engineer", "surrogate-factory", "equation-discoverer"),
    "manufacturing": ("project-orchestrator", "twin-monitor", "experiment-designer"),
    "education": ("report-writer", "knowledge-curator"),
}
def skill_manifest():
    return {name: {"source": UPSTREAM, "path": f"skills/{name}/SKILL.md",
                   "category": group, "candidate_agents": AGENTS[group],
                   "status": "pending_review", "execution_enabled": False,
                   "requires_pinned_revision": True, "requires_verification": True}
            for group, names in GROUPS.items() for name in names}
