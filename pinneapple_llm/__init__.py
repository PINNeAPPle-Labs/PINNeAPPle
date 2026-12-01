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
from .draft import draft_problem, DraftResult, DraftRejected, check_kwargs_in_bounds, draft_preset_kwargs
from .catalog_match import resolve_problem, ResolveResult
from .geometry_draft import draft_geometry, GeometryDraftResult
from .cad_draft import (
    draft_mesh_recipe, draft_cadquery_template, build_recipe, export_recipe, CadRecipeResult, draft_part, measure_part,
)
from .twin_draft import draft_digital_twin, build_3d_live_twin, TwinDraftResult
from .research import search_literature, ResearchReport
from .org_knowledge import answer_with_context, OrgAnswer
from .guardrail import PhysicsGuardrail, GuardrailReport, CheckResult
from .coherence import CoherenceVerdict, check_preset_coherence
from .conversation_store import ConversationStore, ConversationRecord
from .assist import (
    LLMAssist, as_assist, Proposal, ProposalSchema, SchemaField, propose_and_check, parse_json_object,
)
from .solver_setup import (
    SolverSetup, setup_from_brief, setup_calculix, setup_openfoam, known_materials,
)
from ._dispatch import call_llm
from .report_summary import Summary, summarise
from .agent_loop import AgentStep, AgentLoopResult, run_agent_loop
from .code_training import CodeDatasetConfig, generate_code_dataset, finetune_code_dataset

# Quality-assurance pipeline (spec -> static/sandbox/scientific validation ->
# reference comparison -> bounded repair -> Q0-Q4). Additive: nothing above
# changed, and importing it costs numpy, which is a core dependency.
from . import qa

try:
    from . import local_llm
except Exception:
    local_llm = None  # type: ignore

try:
    from .finetune import FinetuneConfig, prepare_dataset, finetune_lora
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
