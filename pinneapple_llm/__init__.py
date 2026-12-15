"""LLM-assisted physics-AI pipeline drafting, gated by a physics-grounded
verification layer.

See ``draft.py``, ``geometry_draft.py``, ``twin_draft.py``,
``research.py`` and ``guardrail.py`` module docstrings for the design
rationale: the LLM only ever *selects and parametrises* one of
PINNeAPPle's own already-implemented presets/generators/config schemas
(never invents new physics/CAD/twin machinery), and ``PhysicsGuardrail``
is the mechanical, re-computed check every result should pass before
being reported as trustworthy -- whether or not an LLM was involved in
producing it.

``local_llm.py`` and ``conversation_store.py`` add a fully local path
(Ollama + a SQLite conversation log, no hosted API, no data leaving your
machine); ``finetune.py`` fine-tunes a local model on that logged data.
"""
# Quality-assurance pipeline (spec -> static/sandbox/scientific validation ->
# reference comparison -> bounded repair -> Q0-Q4). Additive: nothing above
# changed, and importing it costs numpy, which is a core dependency.
from . import qa
from ._dispatch import call_llm
from .agent_loop import AgentLoopResult, AgentStep, run_agent_loop
from .assist import (
    LLMAssist,
    Proposal,
    ProposalSchema,
    SchemaField,
    as_assist,
    parse_json_object,
    propose_and_check,
)
from .cad_draft import (
    CadRecipeResult,
    build_recipe,
    draft_cadquery_template,
    draft_mesh_recipe,
    draft_part,
    export_recipe,
    measure_part,
)
from .catalog_match import ResolveResult, resolve_problem
from .code_training import CodeDatasetConfig, finetune_code_dataset, generate_code_dataset
from .coherence import CoherenceVerdict, check_preset_coherence
from .conversation_store import ConversationRecord, ConversationStore
from .draft import (
    DraftRejected,
    DraftResult,
    check_kwargs_in_bounds,
    draft_preset_kwargs,
    draft_problem,
)
from .geometry_draft import GeometryDraftResult, draft_geometry
from .guardrail import CheckResult, GuardrailReport, PhysicsGuardrail
from .org_knowledge import OrgAnswer, answer_with_context
from .report_summary import Summary, summarise
from .research import ResearchReport, search_literature
from .solver_setup import (
    SolverSetup,
    known_materials,
    setup_calculix,
    setup_from_brief,
    setup_openfoam,
)
from .twin_draft import TwinDraftResult, build_3d_live_twin, draft_digital_twin

try:
    from . import local_llm
except Exception:
    local_llm = None  # type: ignore

try:
    from .finetune import FinetuneConfig, finetune_lora, prepare_dataset
except Exception:
    FinetuneConfig = prepare_dataset = finetune_lora = None  # type: ignore

__all__ = [
    "check_preset_coherence", "CoherenceVerdict",
    "draft_problem", "DraftResult", "DraftRejected", "check_kwargs_in_bounds", "draft_preset_kwargs",
    "resolve_problem", "ResolveResult",
    "draft_geometry", "GeometryDraftResult",
    "draft_mesh_recipe", "draft_cadquery_template", "build_recipe", "export_recipe", "CadRecipeResult", "draft_part", "measure_part",
    "draft_digital_twin", "build_3d_live_twin", "TwinDraftResult",
    "search_literature", "ResearchReport",
    "answer_with_context", "OrgAnswer",
    "PhysicsGuardrail", "GuardrailReport", "CheckResult",
    "ConversationStore", "ConversationRecord",
    "LLMAssist", "as_assist", "Proposal", "ProposalSchema", "SchemaField", "propose_and_check", "parse_json_object",
    "Summary", "summarise",
    "SolverSetup", "setup_from_brief", "setup_calculix", "setup_openfoam", "known_materials",
    "call_llm", "local_llm",
    "AgentStep", "AgentLoopResult", "run_agent_loop",
    "CodeDatasetConfig", "generate_code_dataset", "finetune_code_dataset",
    "FinetuneConfig", "prepare_dataset", "finetune_lora",
    "qa",
]
