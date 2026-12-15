"""Versioned engineering agent contracts."""
from collections.abc import Mapping
from dataclasses import dataclass

TIERS = frozenset({"read", "run", "write", "network"})

@dataclass(frozen=True)
class AgentSpec:
    name: str
    title: str
    description: str
    domain: str
    when_to_use: Mapping[str, str]
    tools: tuple[str, ...]
    permissions: frozenset[str]
    checks_required: tuple[str, ...]
    references: tuple[str, ...]
    prompt: str
    evals: str
    inputs: Mapping
    outputs: Mapping
    model_hints: Mapping
    verification_policy: str = "workspace"
    spec_version: int = 1
    version: str = "1.0.0"

@dataclass(frozen=True)
class ToolContract:
    permissions: frozenset[str]
    checks: frozenset[str]

def validate_agent(spec: AgentSpec, tools: Mapping[str, ToolContract]) -> None:
    """Fail closed against trusted runtime tool metadata."""
    if spec.spec_version != 1:
        raise ValueError("spec_version")
    for field in ("name", "title", "description", "domain", "prompt", "evals", "version", "verification_policy"):
        if not isinstance(getattr(spec, field), str) or not getattr(spec, field).strip():
            raise ValueError(field)
    if any(not spec.when_to_use.get(lang) for lang in ("pt", "en")):
        raise ValueError("when_to_use")
    if not spec.permissions <= TIERS:
        raise ValueError("permissions")
    if not spec.tools or len(set(spec.tools)) != len(spec.tools):
        raise ValueError("tools")
    checks = set()
    for name in spec.tools:
        if name not in tools:
            raise ValueError(f"tools: unknown {name}")
        tool = tools[name]
        if not tool.permissions <= spec.permissions:
            raise ValueError(f"permissions: {name}")
        checks.update(tool.checks)
    if not spec.checks_required or not set(spec.checks_required) <= checks:
        raise ValueError("checks_required")
    if not spec.references:
        raise ValueError("references")
    for field in ("inputs", "outputs"):
        if getattr(spec, field).get("type") != "object":
            raise ValueError(field)
