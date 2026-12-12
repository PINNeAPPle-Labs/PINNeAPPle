"""Built-in specialist catalog; conservative Workbench tool bindings."""
from .spec import AgentSpec, ToolContract, validate_agent

_ROWS = [
  [
    "problem-formulator",
    "formulation",
    "Formulate equations, boundary and initial conditions, assumptions and units.",
    "Formular equações e condições de contorno",
    "Check dimensional consistency and well-posedness.",
    "Hadamard, Lectures on Cauchy's Problem"
  ],
  [
    "cfd-engineer",
    "cfd",
    "Set up CFD and assess mesh and time convergence.",
    "Simular escoamentos",
    "Check conservation, residuals, mesh convergence and reference error.",
    "Celik et al., 2008, Procedure for Estimation and Reporting of Uncertainty Due to Discretization in CFD Applications"
  ],
  [
    "structural-engineer",
    "structural",
    "Set up FEM and structural checks.",
    "Analisar estruturas",
    "Check equilibrium, mesh convergence and boundary conditions.",
    "Bathe, Finite Element Procedures"
  ],
  [
    "thermal-engineer",
    "thermal",
    "Analyze heat transfer and thermal systems.",
    "Analisar transferência de calor",
    "Check energy balance and temperature references.",
    "Incropera et al., Fundamentals of Heat and Mass Transfer"
  ],
  [
    "em-engineer",
    "em",
    "Analyze electromagnetic fields.",
    "Analisar campos eletromagnéticos",
    "Check Maxwell residuals and analytical references.",
    "Jackson, Classical Electrodynamics"
  ],
  [
    "surrogate-scientist",
    "surrogates",
    "Select, train and evaluate surrogate models.",
    "Treinar modelos substitutos",
    "Use held-out cases, baseline error and measured inference cost.",
    "Kovachki et al., Neural Operator, JMLR 2023"
  ],
  [
    "pinn-specialist",
    "pinn",
    "Design physics-informed training.",
    "Treinar PINNs",
    "Check PDE, boundary and initial residuals on independent points.",
    "Raissi et al., JCP 2019, Physics-informed neural networks"
  ],
  [
    "verification-auditor",
    "verification",
    "Audit recorded physical evidence.",
    "Auditar evidências físicas",
    "Apply workspace policy; distinguish missing checks from passes.",
    "ASME V&V 20"
  ],
  [
    "inverse-analyst",
    "inverse",
    "Assess identifiability and calibrate parameters.",
    "Calibrar parâmetros",
    "Check identifiability and uncertainty intervals.",
    "Tarantola, Inverse Problem Theory"
  ],
  [
    "equation-discoverer",
    "discovery",
    "Discover governing equations from data.",
    "Descobrir equações",
    "Check coefficient stability and independent rollout.",
    "Rudy et al., Science Advances 2017, Data-driven discovery of PDEs"
  ],
  [
    "design-optimizer",
    "optimization",
    "Optimize constrained engineering designs.",
    "Otimizar projetos",
    "Check feasibility, KKT and refined reference.",
    "Nocedal and Wright, Numerical Optimization"
  ],
  [
    "rom-specialist",
    "rom",
    "Construct reduced-order models.",
    "Reduzir ordem de modelos",
    "Check stability, held-out error and measured speedup.",
    "Benner et al., SIAM Review 2015, Survey of projection-based model reduction"
  ],
  [
    "multiphysics-coupler",
    "multiphysics",
    "Design coupled physics workflows.",
    "Acoplar modelos físicos",
    "Check interface conservation and coupling convergence.",
    "Felippa et al., 2001, Partitioned analysis of coupled mechanical systems"
  ],
  [
    "digital-twin-operator",
    "twin",
    "Assess state estimation and drift.",
    "Operar gêmeos digitais",
    "Check innovation, drift and calibration; no actuation.",
    "Kalman, 1960, A New Approach to Linear Filtering and Prediction Problems"
  ],
  [
    "data-engineer",
    "data",
    "Prepare traceable engineering datasets.",
    "Preparar dados de engenharia",
    "Check units, missingness, leakage and provenance.",
    "Gebru et al., Datasheets for Datasets, 2021"
  ],
  [
    "report-writer",
    "report",
    "Summarize recorded engineering evidence.",
    "Gerar relatórios técnicos",
    "Cite recorded runs; keep missing checks visible.",
    "ASME V&V 20"
  ]
]

# Only existing Workbench tools. reason_check returns a computed passed flag;
# domain-specific solver checks require typed adapters before they can be enforced.
TOOL_CONTRACTS = {
    "read_file": ToolContract(frozenset({"read"}), frozenset()),
    "reason_library": ToolContract(frozenset({"read"}), frozenset()),
    "reason_check": ToolContract(frozenset({"run"}), frozenset({"reason.passed"})),
}

from .adapters import OPERATIONS
from .evidence import NATIVE_CHECKS
from .domain_checks import DOMAIN_REQUIREMENTS, capability_gaps

for name in OPERATIONS:
    TOOL_CONTRACTS[name] = ToolContract(frozenset({"read"} if name in {"engineering_methods", "engineering_presets", "engineering_job"} else {"run"}), NATIVE_CHECKS.get(name, frozenset()))

_DOMAIN_TOOLS = {
    "formulation": ("engineering_presets", "engineering_methods"),
    "cfd": ("engineering_solve", "engineering_job", "engineering_verify"),
    "structural": ("engineering_solve", "engineering_job", "engineering_verify"),
    "thermal": ("engineering_solve", "engineering_job", "engineering_verify"),
    "em": ("engineering_solve", "engineering_job", "engineering_verify"),
    "surrogates": ("engineering_benchmark", "engineering_job", "engineering_verify"),
    "pinn": ("engineering_solve", "engineering_benchmark", "engineering_job", "engineering_verify"),
    "verification": ("engineering_verify",),
    "inverse": ("engineering_methods", "engineering_inverse"),
    "discovery": ("engineering_methods", "engineering_discovery"),
    "optimization": ("engineering_optimize", "engineering_verify"),
    "rom": ("engineering_rom", "engineering_benchmark", "engineering_job"),
    "multiphysics": ("engineering_couple", "engineering_verify"),
    "twin": ("engineering_twin", "engineering_verify"),
    "data": ("engineering_dataset",),
    "report": ("engineering_report",),
}

_FIELD_REQUIREMENTS = {
    "cfd": ("field.finite", "field.residual", "field.boundary", "field.conservation", "field.reference"),
    "structural": ("field.finite", "field.residual", "field.boundary", "field.reference"),
    "thermal": ("field.finite", "field.residual", "field.boundary", "field.conservation", "field.reference"),
    "em": ("field.finite", "field.residual", "field.boundary", "field.reference"),
    "surrogates": ("field.finite", "field.reference", "field.ood"),
    "pinn": ("field.finite", "field.residual", "field.boundary", "field.reference"),
    "verification": ("field.finite", "field.residual", "field.reference"),
}

def builtin_agents():
    result = {}
    for name, domain, desc, pt, checks, reference in _ROWS:
        spec = AgentSpec(
            name=name, title=name.replace("-", " ").title(), description=desc,
            domain=domain, when_to_use={"pt": pt, "en": desc},
            tools=("read_file", "reason_library", "reason_check", "engineering_diagnostic") + _DOMAIN_TOOLS[domain], permissions=frozenset({"read", "run"}),
            checks_required=tuple(sorted(NATIVE_CHECKS["engineering_couple"])) if domain == "multiphysics" else tuple(sorted(NATIVE_CHECKS["engineering_rom"])) if domain == "rom" else _FIELD_REQUIREMENTS.get(domain, ("reason.passed",)), references=(reference,),
            prompt=desc + " " + checks + " Use only recorded evidence. If a required domain check is unavailable, report NOT VERIFIED; never invent results.",
            evals="tests/test_engineering_agent_catalog.py",
            inputs={"type": "object", "properties": {"task": {"type": "string"}}, "required": ["task"]},
            outputs={"type": "object", "properties": {"report": {"type": "string"}}, "required": ["report"]},
            model_hints={"tool_calling": True},
        )
        validate_agent(spec, TOOL_CONTRACTS)
        result[name] = spec
    return result

def agent_card(spec):
    gaps = capability_gaps(spec, TOOL_CONTRACTS)
    return "\n".join((f"# {spec.title}", spec.description, f"Domain: {spec.domain}",
                      f"Tools: {', '.join(spec.tools)}", f"Required checks: {', '.join(spec.checks_required)}",
                      f"Domain requirements: {', '.join(DOMAIN_REQUIREMENTS.get(spec.domain, ())) }",
                      f"Unavailable evidence producers: {', '.join(gaps) or 'none'}",
                      f"References: {', '.join(spec.references)}", spec.prompt))
