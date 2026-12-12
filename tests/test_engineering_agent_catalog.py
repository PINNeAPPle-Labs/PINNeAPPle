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


@pytest.mark.parametrize("name", sorted(builtin_agents()))
def test_mocked_specialist_session(name, tmp_path):
    from pinneapple_llm.workbench.backend import ScriptedBackend, Reply, ToolCall
    from pinneapple_llm.workbench.runtime import Session
    from pinneapple_llm.workbench.agents import Agent
    agents = workbench_agents()
    agents["lead"] = Agent("lead", "Lead", "Lead", ["delegate"], "Delegate.")
    backend = ScriptedBackend([
        Reply(tool_calls=[ToolCall(name="delegate", arguments={"agent": name, "task": "Review synthetic case"})]),
        Reply(tool_calls=[ToolCall(name="read_file", arguments={"path": "case.txt"})]),
        Reply(content="NOT VERIFIED: no independent domain evidence."),
        Reply(content="NOT VERIFIED: no independent domain evidence."),
    ])
    (tmp_path / "case.txt").write_text("Synthetic example only.")
    events = []
    session = Session(backend, str(tmp_path), agents=agents, common="", on_event=events.append, web=False)
    try:
        assert "NOT VERIFIED" in session.send("Review synthetic case")
        assert any(e.get("type") == "delegate_end" and e.get("agent") == name for e in events)
        assert any(e.get("type") == "tool_result" and e.get("ok") for e in events)
    finally:
        session.close()
