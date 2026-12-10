"""The surrogate factory: the fluent stages, the failures that stop a study early, and one real run end to end."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pinneapple_arena.factory import (  # noqa: E402
    FactoryError,
    FieldPredictor,
    StudyResult,
    SurrogateFactory,
    catalog,
)


def _corpus(folder: Path, *, cases: int = 6, points: int = 24) -> Path:
    """A tiny open dataset: one folder, a dataset.json, the npz files and one DXF per geometry."""
    (folder / "cases").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    entries = []
    for i in range(cases):
        xy = rng.uniform(0, 1, (points, 2))
        q = 0.005 + 0.004 * (i % 3)
        rpm = 1450.0 + 800 * (i // 3)
        np.savez(folder / "cases" / f"c{i}.npz", xy=xy,
                 p=(q * 1e4) * np.exp(-((xy[:, 0] - 0.5) ** 2 + (xy[:, 1] - 0.5) ** 2)) + rpm / 100.0,
                 u=np.sin(2 * np.pi * xy[:, 0]) * q, v=np.cos(2 * np.pi * xy[:, 1]) * q)
        entries.append({"id": f"c{i}", "geometry_id": f"g{i % 3}", "path": f"cases/c{i}.npz",
                        "design": {"flow_rate_m3s": q, "rpm": rpm}})
    angles = 2 * np.pi * np.arange(16) / 16
    for g in range(3):
        body = "0\nSECTION\n2\nENTITIES\n0\nLWPOLYLINE\n8\n0\n90\n16\n70\n1\n"
        body += "".join(f"10\n{0.5 + (0.4 + 0.05 * g) * np.cos(a):.6f}\n20\n{0.5 + 0.4 * np.sin(a):.6f}\n"
                        for a in angles)
        (folder / "geom").mkdir(exist_ok=True)
        (folder / "geom" / f"g{g}.dxf").write_text(body + "0\nENDSEC\n0\nEOF\n", encoding="utf-8")
    doc = {"schema": "pinneapple-open-dataset-v1", "name": "factory-toy", "format": "npz", "coordinates": "xy",
           "fields": {"pressure": "p", "velocity_x": "u", "velocity_y": "v"},
           "design": ["flow_rate_m3s", "rpm"],
           "units": {"coordinates": "m", "pressure": "Pa", "velocity_x": "m/s", "velocity_y": "m/s"},
           "geometry": {"dxf": "geom/{geometry_id}.dxf"},
           "cases": entries, "splits": {"fractions": [0.34, 0.33, 0.33], "by": "geometry", "seed": 0}}
    (folder / "dataset.json").write_text(json.dumps(doc), encoding="utf-8")
    return folder                                      # the folder, which is what `.data()` takes


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> Path:
    return _corpus(tmp_path_factory.mktemp("factory-data"))


# -- the stages, and the failures that stop a study before it trains ------------------------------------------


def test_the_table_is_reachable_from_the_package_itself():
    import pinneapple as pp

    assert pp.surrogates.SurrogateFactory is SurrogateFactory
    rows = {row["name"]: row for row in pp.surrogates.catalog()}
    assert rows["transolver"]["source"] == "pinneapple" and "available" in rows["transolver"]
    assert catalog() == pp.surrogates.catalog()


def test_a_study_without_data_or_architecture_is_not_ready_and_says_why():
    plan = SurrogateFactory("empty").plan()
    assert plan["ready"] is False
    assert any("no data" in b for b in plan["blockers"])
    assert any("no architecture" in b for b in plan["blockers"])
    with pytest.raises(FactoryError, match="cannot run yet"):
        SurrogateFactory("empty").run()


def test_the_data_stage_reads_and_checks_the_description_now(corpus, tmp_path):
    study = SurrogateFactory("toy").data(corpus)
    stage = study.plan()["stages"][0]
    assert stage["stage"] == "data" and stage["status"] == "ready" and "factory-toy" in stage["detail"]

    (tmp_path / "dataset.json").write_text(json.dumps({"schema": "pinneapple-open-dataset-v1"}), encoding="utf-8")
    with pytest.raises(FactoryError, match="name is required"):
        SurrogateFactory("broken").data(tmp_path)
    with pytest.raises(FactoryError, match="does not exist"):
        SurrogateFactory("missing").data(tmp_path / "nowhere")


def test_an_unknown_architecture_names_the_ones_that_exist(corpus):
    with pytest.raises(FactoryError, match="Available"):
        SurrogateFactory("toy").data(corpus).architectures("transolvr")
    with pytest.raises(FactoryError, match="distinct"):
        SurrogateFactory("toy").data(corpus).architectures("transolver", "transolver")
    with pytest.raises(FactoryError, match="at least one"):
        SurrogateFactory("toy").architectures()


def test_a_training_option_that_does_not_exist_is_an_error(corpus):
    with pytest.raises(FactoryError, match="unknown training option"):
        SurrogateFactory("toy").data(corpus).training(epoch=10)          # `epochs`
    study = SurrogateFactory("toy").training(epochs=3, seeds=0, budget_seconds=5)
    assert study.plan()["stages"][2]["detail"]["seeds"] == (0,)


def test_the_residual_gate_needs_the_physics_declared(corpus):
    study = SurrogateFactory("toy").data(corpus)
    with pytest.raises(FactoryError, match="residual gate needs the physics"):
        study.verification(gates=("accuracy", "residual"))
    with pytest.raises(FactoryError, match="tolerance"):
        study.verification(tolerance=0)
    study.physics(pde="steady 2-D RANS", bcs={"inlet": "velocity", "outlet": "pressure"})
    assert study.verification(gates=("accuracy", "residual"))._verification["gates"] == ("accuracy", "residual")
    with pytest.raises(FactoryError, match="declare at least the PDE"):
        SurrogateFactory("toy").physics()


def test_the_simulation_stage_names_what_it_would_need_instead_of_pretending(corpus):
    with pytest.raises(FactoryError, match="needs a geometry"):
        SurrogateFactory("toy").simulate(solver="openfoam")
    study = SurrogateFactory("toy").simulate(geometry="rotor.dxf", solver="openfoam",
                                            parameters={"rpm": [1000, 2000]})
    plan = study.plan()
    assert plan["ready"] is False
    assert plan["stages"][0]["stage"] == "simulate"
    assert any("pp.pipeline" in b for b in plan["blockers"])
    with pytest.raises(FactoryError, match="cannot run yet"):
        study.run()
    with pytest.raises(FactoryError, match="give the data or the simulation, not both"):
        study.data(corpus)


# -- one run, end to end --------------------------------------------------------------------------------------


def test_a_study_trains_files_the_gates_and_returns_the_model(corpus, tmp_path):
    study = (SurrogateFactory("toy-pump").data(corpus).architectures("transolver_lite")
             .training(epochs=6, seeds=(0,), budget_seconds=20, n_boot=50, max_nodes=128)
             .verification(tolerance=0.99))
    result = study.run(out_dir=tmp_path / "run")

    assert isinstance(result, StudyResult)
    assert [row["architecture"] for row in result.rows] == ["transolver_lite"]
    assert set(result.summary()[0]) >= {"rel_l2_mean", "pred_spread", "stalled", "seeds_completed"}
    assert Path(result.paths["leaderboard"]).is_file() and Path(result.paths["predictions"]).is_file()

    # the verdict is derived from the gates, never from the score
    gate_failed = any(g["passed"] is False for g in result.verification["gates"])
    assert result.verdict == ("FAILED" if gate_failed else "APPROVED")
    assert {g["field"] for g in result.verification["gates"]} == {"pressure", "velocity_x", "velocity_y"}
    assert result.verification["gates_requested"] == ["accuracy"]

    report = result.report()
    for section in ("## What was asked", "## The leaderboard", "## The gates", "## What stays on disk"):
        assert section in report
    assert "Verdict:" in report and "factory-toy" in report
    written = result.write(tmp_path / "report")
    assert Path(written["report"]).read_text().startswith("# Surrogate study — toy-pump")
    assert json.loads(Path(written["study"]).read_text())["verification"]["verdict"] == result.verdict

    # the model comes back with the run, and it answers on a case, on new points and on a new outline
    predictor = result.model()
    assert isinstance(predictor, FieldPredictor)
    assert predictor.predict_case("c0").shape == (24, 3)
    points = np.random.default_rng(1).uniform(0.1, 0.9, (10, 2))
    assert predictor.predict_points(points, case="c0").shape == (10, 3)
    outline = corpus / "geom" / "g1.dxf"
    assert predictor.predict_geometry(outline, {"flow_rate_m3s": 0.006, "rpm": 1450.0}, points).shape == (10, 3)
    with pytest.raises(FactoryError, match="unknown case"):
        predictor.predict_case("nope")
    with pytest.raises(FactoryError, match="design is missing"):
        predictor.predict_geometry(outline, {"rpm": 1450.0}, points)


def test_a_run_that_keeps_no_model_says_so_when_asked_for_one(corpus, tmp_path):
    result = (SurrogateFactory("no-model").data(corpus).architectures("transolver_lite")
              .training(epochs=2, seeds=(0,), budget_seconds=10, n_boot=20, max_nodes=64)
              .verification(tolerance=0.99)).run(out_dir=tmp_path / "run", keep_models=False)
    assert result.models == {}
    with pytest.raises(FactoryError, match="no model kept|kept no model"):
        result.model("transolver_lite")


def test_the_physics_declaration_is_recorded_with_the_run(corpus, tmp_path):
    result = (SurrogateFactory("with-physics").data(corpus).architectures("transolver_lite")
              .training(epochs=2, seeds=(0,), budget_seconds=10, n_boot=20, max_nodes=64)
              .physics(pde="steady 2-D RANS", bcs={"wall": "no-slip"})
              .verification(tolerance=0.99)).run(out_dir=tmp_path / "run")
    assert result.physics["summary"] == "steady 2-D RANS with 1 boundary condition(s)"
    assert "steady 2-D RANS" in result.report()
