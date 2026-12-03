"""The bounded PhysicalProblem registry, including an agent-style stdio call."""
import asyncio
import json
import os
import sys

import pytest

from pinneapple_mcp.study import BurgersStudy, list_study_tools, run_study


def test_complete_study_returns_reproducible_evidence():
    info = list_study_tools()
    r = run_study()
    stages = r["stages"]
    assert set(stages) == {x["name"] for x in info["tools"]}
    assert r["experimental"] and r["passed"]
    assert stages["simulate"]["problem_fingerprint"]
    ev = stages["evaluate"]
    assert not set(ev["train_viscosities"]).intersection(ev["held_out_viscosities"])
    assert ev["max_relative_l2"] < 0.002
    assert stages["inverse"]["recovered_nu"] == pytest.approx(0.055, abs=1e-5)
    scores = stages["optimize"]
    assert scores["best_tested"]["mean_u_squared"] == min(r["mean_u_squared"] for r in scores["tested"])
    assert len(stages["visualize"]["x"]) == len(stages["visualize"]["y"]) == 41
    assert stages["query"]["x"] == 0.25
    assert json.loads(json.dumps(r, allow_nan=False)) == r


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 0, 0.11])
def test_reference_parameters_are_bounded(value):
    with pytest.raises(ValueError, match="viscosity"):
        run_study(value)


def test_query_rejects_extrapolation():
    study = BurgersStudy()
    with pytest.raises(ValueError, match="outside"):
        study.query(study.simulate(0.055), 2)


def test_agent_mcp_client_receives_study_evidence(tmp_path):
    mcp = pytest.importorskip("mcp")
    from mcp.client.stdio import stdio_client

    async def round_trip():
        params = mcp.StdioServerParameters(
            command=sys.executable, args=["-m", "pinneapple_mcp", "--workdir", str(tmp_path)],
            env=dict(os.environ),
        )
        async with stdio_client(params) as (read, write):
            async with mcp.ClientSession(read, write) as session:
                await session.initialize()
                listed = await session.list_tools()
                assert {"physical_study_tools", "physical_study"} <= {t.name for t in listed.tools}
                message = await session.call_tool("physical_study", {"nu": 0.055})
                assert not getattr(message, 'is_error', getattr(message, 'isError', False))
                data = (getattr(message, 'structured_content', None) or
                        getattr(message, 'structuredContent', None) or json.loads(message.content[0].text))
                assert data["passed"] and data["stages"]["inverse"]["passed"]

    asyncio.run(asyncio.wait_for(round_trip(), 90))
