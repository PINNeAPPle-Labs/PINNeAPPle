"""Catalog regression tests; no external model or solver required."""
import pytest
from pinneapple_llm.agents.catalog import builtin_agents, agent_card, TOOL_CONTRACTS
from pinneapple_llm.agents.spec import validate_agent
from pinneapple_llm.agents.registry import workbench_agents
from dataclasses import replace

@pytest.mark.parametrize("name", sorted(builtin_agents()))
def test_specialist_contract(name):
    spec = builtin_agents()[name]
    validate_agent(spec, TOOL_CONTRACTS)
    assert spec.title in agent_card(spec)
    assert spec.prompt in agent_card(spec)
    assert workbench_agents()[name].tools == list(spec.tools)

def test_unknown_tool_refused():
    spec = next(iter(builtin_agents().values()))
    with pytest.raises(ValueError, match="tools"):
        validate_agent(replace(spec, tools=("unknown",)), TOOL_CONTRACTS)

def test_missing_permission_refused():
    spec = next(iter(builtin_agents().values()))
    with pytest.raises(ValueError, match="permissions"):
        validate_agent(replace(spec, permissions=frozenset({"read"})), TOOL_CONTRACTS)
