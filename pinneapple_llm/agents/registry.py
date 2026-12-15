"""Registry bridge for engineering specialists and the legacy Workbench."""
from importlib.metadata import entry_points

from .catalog import TOOL_CONTRACTS, builtin_agents
from .spec import AgentSpec, validate_agent


def load_catalog():
    specs = builtin_agents()
    for ep in entry_points(group="pinneapple.agents"):
        value = ep.load()
        spec = value() if callable(value) else value
        if not isinstance(spec, AgentSpec):
            raise ValueError(f"{ep.name}: expected AgentSpec")
        validate_agent(spec, TOOL_CONTRACTS)
        specs[spec.name] = spec
    return specs

def workbench_agents():
    from pinneapple_llm.workbench.agents import Agent
    return {
        name: Agent(name=name, title=spec.title, description=spec.description,
                    tools=list(spec.tools), prompt=spec.prompt,
                    source="engineering-catalog", extra={"spec": spec})
        for name, spec in load_catalog().items()
    }
