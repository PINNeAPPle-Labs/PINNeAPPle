"""Static preview applicability tests with inert stages, no adapters or execution."""
import json
import traceback

import pytest

from pinneapple_pipeline.cli import main
from pinneapple_pipeline.configs import (
    ConfigError,
    DataConfig,
    ExecutionConfig,
    ProblemConfig,
    SurrogateConfig,
)
from pinneapple_pipeline.pipeline import SurrogatePipeline
from pinneapple_pipeline.stages import PipelineStage


class InertStage(PipelineStage):
    def __init__(self, name, reason=""):
        self.name = name
        self.reason = reason

    def skip_reason(self, state):
        if isinstance(self.reason, Exception):
            raise self.reason
        return self.reason

    def validate(self, state):
        pytest.fail("static preview must not validate through stage callbacks")

    def execute(self, state):
        pytest.fail("static preview must not execute a stage")


def pipeline_for(tmp_path, *stages):
    output = tmp_path / "must-not-be-created"
    cfg = SurrogateConfig(
        name="opaque-preview",
        problem=ProblemConfig(source="spec", problem=object()),
        data=DataConfig(source="file", path="opaque-metadata-only"),
        execution=ExecutionConfig(out_dir=str(output)),
    )
    pipeline = SurrogatePipeline(cfg, stages=list(stages))
    assert pipeline.validate_config() == []
    return pipeline, output


def assert_no_execution(pipeline, output):
    assert pipeline.state is None
    assert pipeline.result is None
    assert not output.exists()


def test_runnable_and_skipped_previews_are_unchanged(tmp_path):
    pipeline, output = pipeline_for(
        tmp_path, InertStage("preprocess"), InertStage("export", "optional stage disabled"),
    )
    plan = pipeline.plan()
    assert plan == pipeline.plan()
    assert json.loads(json.dumps(plan)) == plan
    assert [(s["stage"], s["runs"], s["skipped_because"]) for s in plan["steps"]] == [
        ("preprocess", True, ""), ("export", False, "optional stage disabled"),
    ]
    assert_no_execution(pipeline, output)


def test_failed_applicability_is_not_presented_as_runnable(tmp_path):
    pipeline, output = pipeline_for(
        tmp_path, InertStage("preprocess", RuntimeError("dummy-secret-value")),
    )
    with pytest.raises(ConfigError, match="preprocess.*applicability") as captured:
        pipeline.plan()
    assert "dummy-secret-value" not in str(captured.value)
    formatted = "".join(traceback.format_exception(captured.value))
    assert "dummy-secret-value" not in formatted
    assert_no_execution(pipeline, output)


@pytest.mark.parametrize("json_flag", [[], ["--json"]])
def test_cli_plan_reports_sanitized_configuration_failure(tmp_path, monkeypatch, capsys, json_flag):
    pipeline, output = pipeline_for(
        tmp_path, InertStage("preprocess", RuntimeError("dummy-secret-value")),
    )
    monkeypatch.setattr(SurrogatePipeline, "from_yaml", classmethod(lambda cls, *a, **kw: pipeline))
    assert main(["plan", "opaque.yaml", *json_flag]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "configuration error" in captured.err
    assert "preprocess" in captured.err and "applicability" in captured.err
    assert "dummy-secret-value" not in captured.err
    assert_no_execution(pipeline, output)

@pytest.mark.parametrize("json_flag", [[], ["--json"]])
def test_cli_plan_preserves_valid_preview(tmp_path, monkeypatch, capsys, json_flag):
    pipeline, output = pipeline_for(
        tmp_path, InertStage("preprocess"), InertStage("export", "optional stage disabled"),
    )
    monkeypatch.setattr(SurrogatePipeline, "from_yaml", classmethod(lambda cls, *a, **kw: pipeline))
    assert main(["plan", "opaque.yaml", *json_flag]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    if json_flag:
        assert json.loads(captured.out) == pipeline.plan()
    else:
        assert "preprocess" in captured.out and "runs" in captured.out
        assert "export" in captured.out and "skipped (optional stage disabled)" in captured.out
    assert_no_execution(pipeline, output)
