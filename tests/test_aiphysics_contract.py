"""The aiphysics.org contract as this repository holds it, and the archive check built on it.

The registry is checked against itself (every id the platform accepts is here, no id here is invented) and against the
two published pages that disagree; the archive check is checked by breaking one rule at a time; and the scaffold is
checked by running the plugin it generates against a stand-in for the platform's ``aiphysics_eval`` package, so the
generated code is exercised rather than merely parsed.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tarfile
import types
from pathlib import Path

import numpy as np
import pytest

from pinneapple_arena.aiphysics import (
    ARCHITECTURES,
    ARCHIVE_LIMIT_BYTES,
    BENCHMARKS,
    REJECTED,
    TEMPLATE_MARKER,
    accepted_ids,
    check_archive,
    get,
    name_conflicts,
    pack_directory,
    problem_ids,
    write_scaffold,
)
from pinneapple_arena.aiphysics.problems import SOURCE_INSTRUCTION

#: The ids the instruction file lists, transcribed once here so the registry cannot drift unnoticed.
PUBLISHED_IDS = (
    "nafems-d1", "nafems-d2", "nafems-d3", "nafems-d4", "nafems-d5", "nafems-d6",
    "airfrans-scarce", "airfrans-aoa", "airfrans-reynolds",
    "vki-ls59-labeled", "vki-ls59-train-8", "vki-ls59-train-16", "vki-ls59-train-32", "vki-ls59-train-64",
    "vki-ls59-train-125", "vki-ls59-train-250", "vki-ls59-train-500",
    "rotor37-physicsnemo", "rotor37-train-8", "rotor37-train-16", "rotor37-train-32", "rotor37-train-64",
    "rotor37-train-125", "rotor37-train-250", "rotor37-train-500",
    "drivaerml", "openradioss-car", "openradioss-car-neon-full", "hiliftaeroml",
    "ahmedml-scarce", "ahmedml-super-scarce", "windsorml-scarce", "windsorml-super-scarce",
    "blendednet-geometry-holdout", "blendednet-super-scarce", "mixingtank-scenario-holdout",
)


def test_registry_is_exactly_the_published_ids():
    assert set(BENCHMARKS) == set(PUBLISHED_IDS)
    assert accepted_ids() == tuple(PUBLISHED_IDS)
    assert len(problem_ids()) == 11


def test_every_benchmark_states_what_it_scores_and_where_that_came_from():
    for benchmark_id, benchmark in BENCHMARKS.items():
        assert benchmark.fields or benchmark.globals, f"{benchmark_id} scores nothing"
        assert benchmark.metric, f"{benchmark_id} has no metric"
        assert benchmark.sources, f"{benchmark_id} does not say which page it was read from"
        assert SOURCE_INSTRUCTION in benchmark.sources
        for entry in benchmark.inputs:
            assert entry.name and " " not in entry.name, f"{benchmark_id}: parameter {entry.name!r} is not a name"
        for name in benchmark.fields + benchmark.globals:
            assert " " not in name, f"{benchmark_id}: output {name!r} is not a name"


def test_rejected_slugs_are_refused_with_their_reason():
    for rejected in REJECTED:
        assert rejected not in BENCHMARKS
        with pytest.raises(KeyError, match="not an accepted benchmarkId"):
            get(rejected)
    with pytest.raises(KeyError, match="unknown benchmarkId"):
        get("airfrans")  # the family name, which is not an id


def test_the_two_pages_that_disagree_are_kept_apart_not_averaged():
    assert name_conflicts("airfrans-scarce") == ()  # pressure / pressure_pred is the same variable
    conflicts = name_conflicts("vki-ls59-labeled")
    assert conflicts, "the instruction file and the guide spell the VKI scalars differently"
    page, names = conflicts[0]
    assert page == "instruction file"
    assert "eth_is" in names and set(names).isdisjoint(BENCHMARKS["vki-ls59-labeled"].globals)


def _scaffold(tmp_path: Path, benchmark_id: str = "airfrans-scarce", **kwargs) -> Path:
    build = {"display_name": "mgn-v1", "architecture": "MeshGraphNet", **kwargs}
    scaffold = write_scaffold(tmp_path / "submission", benchmark_id, **build)
    return scaffold.root


def test_scaffold_writes_the_declared_layout(tmp_path):
    root = _scaffold(tmp_path, training_time_seconds=3600.0, hardware_summary="1x RTX 4090",
                     hyperparameters={"lr": 1e-3, "epochs": 50})
    assert (root / "plugin" / "__init__.py").is_file()
    assert (root / "requirements.txt").is_file()
    submission = json.loads((root / "submission.json").read_text())
    assert submission == {
        "schemaVersion": 1, "benchmarkId": "airfrans-scarce", "modelType": "byom", "pluginDir": "plugin",
        "displayName": "mgn-v1", "architecture": "MeshGraphNet", "trainingTimeSeconds": 3600.0,
        "trainingHardwareSummary": "1x RTX 4090", "hyperparameters": {"lr": 1e-3, "epochs": 50},
    }
    source = (root / "plugin" / "__init__.py").read_text()
    compile(source, "plugin/__init__.py", "exec")
    assert "AirfransScarceModel" in source and "requires_mesh = True" in source
    for name in ("pressure", "Ux", "Uy", "nu_t", "Cl", "Cd", "AoA", "Re"):
        assert name in source, f"the scaffold does not carry {name}"


def test_scaffold_refuses_a_parameter_the_benchmark_does_not_score(tmp_path):
    with pytest.raises(ValueError, match="does not score the parameter"):
        _scaffold(tmp_path, parameters={"Mach": 0.3})
    with pytest.raises(ValueError, match="display_name is empty"):
        write_scaffold(tmp_path / "x", "airfrans-scarce", display_name="  ", architecture="MeshGraphNet")
    _scaffold(tmp_path)
    with pytest.raises(FileExistsError, match="already exists"):
        _scaffold(tmp_path)


def test_per_timestep_layout_is_scaffolded_for_the_crash_pack(tmp_path):
    root = _scaffold(tmp_path, "openradioss-car")
    source = (root / "plugin" / "__init__.py").read_text()
    compile(source, "plugin/__init__.py", "exec")
    assert 'if name.endswith("_pred")' in source, "displacement_<time> must be written under the model's own key"


def _stub_aiphysics_eval() -> None:
    """The platform preinstalls ``aiphysics_eval``; the scaffold is run here against a stand-in with the same names."""
    module = types.ModuleType("aiphysics_eval.byom_contract")

    class AIPhysicsModel:
        def __init__(self, artifacts_dir: Path) -> None:
            self.artifacts_dir = Path(artifacts_dir)

    class ParameterSpec:
        def __init__(self, name: str, default: float | None = None) -> None:
            self.name, self.default = name, default

    class OutputSpec:
        def __init__(self, point_fields: list[str], global_outputs: list[str]) -> None:
            self.point_fields, self.global_outputs = point_fields, global_outputs

    class CustomInferenceResult:
        def __init__(self, mesh, global_outputs=None) -> None:
            self.mesh, self.global_outputs = mesh, global_outputs or {}

    module.AIPhysicsModel = AIPhysicsModel
    module.ParameterSpec = ParameterSpec
    module.OutputSpec = OutputSpec
    module.CustomInferenceResult = CustomInferenceResult
    package = types.ModuleType("aiphysics_eval")
    package.byom_contract = module
    sys.modules["aiphysics_eval"] = package
    sys.modules["aiphysics_eval.byom_contract"] = module


class _Mesh:
    """The minimum the contract's mesh needs here: node coordinates, and item assignment for ``<field>_pred``."""

    def __init__(self, nodes: int) -> None:
        self.points = np.zeros((nodes, 2))
        self.fields: dict[str, np.ndarray] = {}

    def __setitem__(self, key: str, value: np.ndarray) -> None:
        self.fields[key] = value


def _load_plugin(root: Path, name: str = "byom_plugin"):
    spec = importlib.util.spec_from_file_location(name, root / "plugin" / "__init__.py",
                                                  submodule_search_locations=[str(root / "plugin")])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_generated_plugin_runs_and_writes_the_names_the_benchmark_scores(tmp_path):
    _stub_aiphysics_eval()
    root = _scaffold(tmp_path)
    template = _load_plugin(root, "byom_plugin_template")
    with pytest.raises(NotImplementedError, match="replace pinneapple_arena.aiphysics scaffold"):
        template.AirfransScarceModel(root / "plugin")

    (root / "plugin" / "model_loader.py").write_text(
        "from __future__ import annotations\n"
        "import numpy as np\n"
        "class Model:\n"
        "    def predict(self, mesh, parameters):\n"
        "        nodes = len(np.asarray(mesh.points))\n"
        "        fields = {name: np.full(nodes, parameters['AoA']) for name in ('pressure', 'Ux', 'Uy', 'nu_t')}\n"
        "        return fields, {'Cl': 0.5, 'Cd': 0.02}\n"
        "def load(artifacts_dir):\n"
        "    return Model()\n")
    plugin = _load_plugin(root, "byom_plugin_ready")
    model = plugin.AirfransScarceModel(root / "plugin")
    assert [p.name for p in model.describe_parameters()] == ["AoA", "Re"]
    outputs = model.describe_outputs()
    assert outputs.point_fields == ["pressure", "Ux", "Uy", "nu_t"]
    assert outputs.global_outputs == ["Cl", "Cd"]

    mesh = _Mesh(nodes=8)
    result = model.run_inference(mesh, {"AoA": 4.0, "Re": 3e6})
    assert set(mesh.fields) == {"pressure_pred", "Ux_pred", "Uy_pred", "nu_t_pred"}
    assert mesh.fields["pressure_pred"].shape == (8,)
    assert result.global_outputs == {"Cl": 0.5, "Cd": 0.02}


def test_generated_plugin_refuses_a_field_with_the_wrong_node_count(tmp_path):
    _stub_aiphysics_eval()
    root = _scaffold(tmp_path)
    (root / "plugin" / "model_loader.py").write_text(
        "from __future__ import annotations\n"
        "import numpy as np\n"
        "class Model:\n"
        "    def predict(self, mesh, parameters):\n"
        "        return {name: np.zeros(3) for name in ('pressure', 'Ux', 'Uy', 'nu_t')}, {'Cl': 1.0, 'Cd': 1.0}\n"
        "def load(artifacts_dir):\n"
        "    return Model()\n")
    model = _load_plugin(root, "byom_plugin_short").AirfransScarceModel(root / "plugin")
    with pytest.raises(ValueError, match="holdout mesh has 8 nodes"):
        model.run_inference(_Mesh(nodes=8), {"AoA": 0.0, "Re": 1.0})


def test_pack_then_check_accepts_a_complete_byom_archive_and_is_deterministic(tmp_path):
    root = _scaffold(tmp_path)
    first, report = pack_directory(root, tmp_path / "one.tar.gz")
    second, again = pack_directory(root, tmp_path / "two.tar.gz")
    assert report.ok and again.ok
    assert report.layout == "byom" and report.benchmark_id == "airfrans-scarce"
    assert report.digest == again.digest, "the same tree must pack to the same bytes"
    codes = {issue.code for issue in report.warnings}
    assert "byom-loader-template" in codes, "the placeholder loader is reported, not hidden"
    assert "byom-loader-template" in {i.code for i in again.warnings}
    assert len(again.issues) == len(report.issues), "a member must be read once, not once per recursion"
    written = report.write(tmp_path / "report.json")
    assert json.loads(written.read_text())["schema"] == "pinneapple-aiphysics-archive-check/v1"


def test_check_refuses_the_mistakes_the_platform_would_refuse(tmp_path):
    root = _scaffold(tmp_path)
    submission = json.loads((root / "submission.json").read_text())

    def packed(name: str, **changes) -> Path:
        build = {**submission, **changes}
        (root / "submission.json").write_text(json.dumps(build))
        path, _ = pack_directory(root, tmp_path / name)
        return path

    report = check_archive(packed("bad-id.tar.gz", benchmarkId="airfrans-full"))
    assert not report.ok and {i.code for i in report.errors} == {"submission-benchmark-id-rejected"}

    report = check_archive(packed("unknown-id.tar.gz", benchmarkId="airfrans"))
    assert {i.code for i in report.errors} == {"submission-benchmark-id-unknown"}

    report = check_archive(packed("mismatch.tar.gz"), benchmark_id="airfrans-aoa")
    assert "submission-benchmark-id-mismatch" in {i.code for i in report.errors}

    report = check_archive(packed("no-architecture.tar.gz", architecture=""))
    assert "submission-architecture" in {i.code for i in report.errors}

    report = check_archive(packed("bad-schema.tar.gz", schemaVersion=2))
    assert "submission-schema" in {i.code for i in report.errors}

    (root / "plugin" / "__init__.py").write_text("from aiphysics_eval.byom_contract import AIPhysicsModel\n"
                                                 "class A(AIPhysicsModel):\n"
                                                 "    def describe_parameters(self):\n        return []\n"
                                                 "    def describe_outputs(self):\n        return None\n")
    report = check_archive(packed("two-classes.tar.gz"))
    assert "byom-method" in {i.code for i in report.errors}
    assert "byom-one-class" not in {i.code for i in report.errors}

    (root / "plugin" / "__init__.py").write_text(
        "from aiphysics_eval.byom_contract import AIPhysicsModel\n"
        "class A(AIPhysicsModel):\n"
        "    requires_mesh = True\n"
        "    def describe_parameters(self):\n        return []\n"
        "    def describe_outputs(self):\n        return None\n"
        "    def run_inference(self, mesh, parameters):\n        return None\n"
        "class B(AIPhysicsModel):\n"
        "    def describe_parameters(self):\n        return []\n")
    report = check_archive(packed("two-classes.tar.gz"))
    assert {i.code for i in report.errors} == {"byom-one-class"}

    (root / "plugin" / "__init__.py").unlink()
    report = check_archive(packed("no-plugin.tar.gz"))
    assert "byom-plugin-missing" in {i.code for i in report.errors}

    (root / "logs").mkdir()
    (root / "logs" / "train.log").write_text("epoch 1\n")
    report = check_archive(packed("with-logs.tar.gz"))
    assert "excluded-directory" in {i.code for i in report.errors}


def test_check_reports_a_missing_manifest_a_bad_format_and_an_oversized_archive(tmp_path):
    (tmp_path / "empty").mkdir()
    path, _ = pack_directory(tmp_path / "empty", tmp_path / "empty.tar.gz")
    report = check_archive(path)
    assert "submission-missing" in {i.code for i in report.errors}
    assert report.layout == "unknown"

    other = tmp_path / "notes.txt"
    other.write_text("not an archive")
    with pytest.raises(ValueError, match="is not one of"):
        check_archive(other)

    root = _scaffold(tmp_path / "big", "mixingtank-scenario-holdout")
    path, _ = pack_directory(root, tmp_path / "big.tar.gz")
    report = check_archive(path, limit=10)
    assert {i.code for i in report.errors} == {"archive-too-large"}
    assert report.size_bytes <= ARCHIVE_LIMIT_BYTES


def test_exported_job_layout_is_checked_against_the_architecture_list(tmp_path):
    root = tmp_path / "export"
    version = root / "airfrans-v1" / "versions" / "0"
    (version / "params").mkdir(parents=True)
    (version / "statistics").mkdir()
    (version / "models" / "checkpoints").mkdir(parents=True)
    (root / "airfrans-v1" / "modelMetadata.yaml").write_text("name: airfrans-v1\n")
    (version / "params" / "config.yaml").write_text("batch_size: 4\n")
    (version / "statistics" / "stats.json").write_text("{}\n")
    (version / "models" / "checkpoints" / "model.pt").write_bytes(b"\x00")
    (root / "submission.json").write_text(json.dumps({
        "schemaVersion": 1, "benchmarkId": "airfrans-aoa", "displayName": "exported", "architecture": "Transolver"}))
    (version / "versionMetadata.yaml").write_text(
        "trainingConfig:\n  architecture:\n    name: Transolver\n")
    path, report = pack_directory(root, tmp_path / "export.tar.gz")
    assert report.layout == "job-export"
    assert report.ok, [str(i) for i in report.errors]

    (version / "versionMetadata.yaml").write_text("trainingConfig:\n  architecture:\n    name: CustomGNN\n")
    _, report = pack_directory(root, tmp_path / "export-bad.tar.gz")
    assert "export-architecture" in {i.code for i in report.errors}
    assert report.ok is False


def test_a_template_loader_and_a_mesh_are_reported_as_warnings_not_errors(tmp_path):
    root = _scaffold(tmp_path, "rotor37-train-8")
    (root / "plugin" / "model").mkdir()
    (root / "plugin" / "model" / "case_data.vtp").write_text("mesh\n")
    _, report = pack_directory(root, tmp_path / "with-mesh.tar.gz")
    codes = {i.code for i in report.warnings}
    assert {"mesh-inside-archive", "byom-loader-template"} <= codes
    assert report.ok
    assert TEMPLATE_MARKER in (root / "plugin" / "model_loader.py").read_text()


def test_bytecode_caches_are_never_packed_and_are_flagged_when_shipped(tmp_path):
    root = _scaffold(tmp_path)
    cache = root / "plugin" / "__pycache__"
    cache.mkdir()
    (cache / "model_loader.cpython-311.pyc").write_bytes(b"\x00")
    (root / "plugin" / "model_loader.pyc").write_bytes(b"\x00")
    path, report = pack_directory(root, tmp_path / "clean.tar.gz")
    with tarfile.open(path) as archive:
        names = archive.getnames()
    assert not [n for n in names if "__pycache__" in n or n.endswith(".pyc")], names
    assert report.ok and not [i for i in report.issues if i.code == "cache-inside-archive"]

    dirty = tmp_path / "dirty.tar.gz"
    with tarfile.open(dirty, "w:gz") as archive:
        archive.add(root / "submission.json", arcname="submission.json")
        archive.add(root / "plugin")
        archive.add(root / "requirements.txt", arcname="requirements.txt")
    flagged = check_archive(dirty)
    assert "cache-inside-archive" in {i.code for i in flagged.warnings}


def test_architectures_are_the_ones_the_export_layout_accepts():
    assert ARCHITECTURES == ("TwoStreamTransformer", "DoMINO", "MeshGraphNet", "Transolver", "GeoTransolver")


def test_cli_lists_and_checks(tmp_path, capsys):
    from pinneapple_arena.aiphysics.__main__ import main

    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "36 accepted ids across 11 problems" in out
    assert main(["show", "mixingtank-scenario-holdout"]) == 0
    assert "density" in capsys.readouterr().out

    root = _scaffold(tmp_path)
    path, _ = pack_directory(root, tmp_path / "cli.tar.gz")
    assert main(["check", str(path)]) == 0
    assert main(["check", str(path), "--benchmark-id", "airfrans-aoa"]) == 1
    assert main(["show", "airfrans-full"]) == 2


def test_the_registry_carries_the_case_counts_the_training_data_page_publishes():
    assert BENCHMARKS["airfrans-scarce"].cases == 200
    assert BENCHMARKS["vki-ls59-train-500"].cases == 500
    assert BENCHMARKS["drivaerml"].mesh_nodes == 8_000_000
    assert BENCHMARKS["blendednet-geometry-holdout"].train_archive == "17 GB"
    assert BENCHMARKS["mixingtank-scenario-holdout"].cases == 225
    assert BENCHMARKS["openradioss-car"].mesh_nodes == 50_000
