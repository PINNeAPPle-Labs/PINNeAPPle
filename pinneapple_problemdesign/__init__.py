from .agent import DesignAgent
from .autonomy import (
    ApprovalDecision,
    ApprovalGate,
    ApprovalRequest,
    AutonomyLevel,
    ConsequentialActionClassifier,
)
from .codegen import build_pinneapple_spec
from .protocol import GeminiProvider, LLMMessage, LLMProvider, LLMResponse
from .schema import DesignReport, Gap, PinneappleSpec, Plan, PlanStep, ProblemSpec
from .state import DesignState

__all__ = [
    # Agent
    "DesignAgent",
    # Schema
    "ProblemSpec",
    "Gap",
    "Plan",
    "PlanStep",
    "DesignReport",
    # Pinneapple API output
    "PinneappleSpec",
    "build_pinneapple_spec",
    # State
    "DesignState",
    # LLM protocol
    "LLMProvider",
    "LLMMessage",
    "LLMResponse",
    "GeminiProvider",
    # Autonomy safety-boundary gate
    "AutonomyLevel",
    "ConsequentialActionClassifier",
    "ApprovalRequest",
    "ApprovalDecision",
    "ApprovalGate",
]

# UnifiedPhysicsAgent composes DesignAgent with pinneapple_worldmodel's
# PhysicsOrchestrator (see unified_agent.py's module docstring for the full
# design rationale). pinneapple_worldmodel is treated the same way
# knowledge/mapping.py already treats it -- as an optional dependency of
# pinneapple_problemdesign -- so importing this package must not hard-fail
# for anyone missing it or its (heavier) transitive deps.
try:
    from .unified_agent import UnifiedAgentResult, UnifiedPhysicsAgent
    __all__ += ["UnifiedPhysicsAgent", "UnifiedAgentResult"]
except ImportError:
    pass

# AutonomousResearchAgent composes UnifiedPhysicsAgent + ApprovalGate +
# (optionally) pinneapple_registry's ExperimentMemory -- same
# optional-dependency treatment: it must not hard-fail this package's import
# for anyone missing pinneapple_worldmodel or pinneapple_registry.
try:
    from .research_loop import AutonomousResearchAgent, IterationRecord, ResearchLoopResult
    __all__ += ["AutonomousResearchAgent", "IterationRecord", "ResearchLoopResult"]
except ImportError:
    pass
