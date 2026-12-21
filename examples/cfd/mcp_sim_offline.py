"""Offline KAIST MCP-SIM integration exercise. Put the trusted checkout on PYTHONPATH.

Run from a temporary directory because the upstream agents log to their working directory.
No generated Python is executed. A controlled solver maps plans to mesh resolutions.
"""
import logging
import sys
from types import ModuleType
from unittest.mock import patch

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from pinneapple_tools.physics_workflows.bridges import mcp_sim


def run():
    # Some snapshots import a top-level utils.setup_logger without shipping utils.py.
    helper = ModuleType("utils")
    helper.setup_logger = lambda name, path: logging.getLogger(name)
    responses = ["steady heat", '{"field":"temperature"}', "coarse",
                 '{"fix_type":"code","after_code":"fine"}', "accepted"]
    fake = FakeListChatModel(responses=responses)
    with patch.dict(sys.modules, {"utils": helper}), patch("langchain_openai.ChatOpenAI", return_value=fake):
        from code_builder_agent import CodeBuilderAgent
        from error_diagnosis_agent import ErrorDiagnosisAgent
        from input_clarifier_agent import InputClarifierAgent
        from mechanical_insight_agent import MechanicalInsightAgent
        from parsing_agent import ParsingAgent

        def execute(plan):
            # Linear interpolation at the first cell midpoint for T(x)=x(1-x).
            h = 1 / {"coarse": 2, "fine": 16}[plan]
            return (h, h * (1 - h) / 2), "linear interpolation"

        def validate(prompt, spec, result):
            h, temperature = result
            error = abs(temperature - (h / 2) * (1 - h / 2))
            return ["refine"] if error > 0.002 else []

        return mcp_sim("steady heat", clarifier=InputClarifierAgent("offline"),
                       parser=ParsingAgent("offline"), builder=CodeBuilderAgent("offline"),
                       diagnosis=ErrorDiagnosisAgent("offline"), insight=MechanicalInsightAgent("offline"),
                       execute=execute, validate=validate)


if __name__ == "__main__":
    result = run()
    if not result["accepted"] or len(result["history"]) != 2 or result["report"] != "accepted":
        raise RuntimeError(result)
    print(result)
