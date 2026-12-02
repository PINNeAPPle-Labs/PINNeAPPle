"""The report reads a campaign and writes one PDF: no number invented, and a missing one says so."""
from __future__ import annotations

import json
import os

from benchmarks import lpm_report

# o render fotorrealista dos corpos 3-D tem o seu próprio teste (benchmarks/lpm_report._render_geometry); um
# PDF de teste não paga vinte ciclos de Cycles para conferir que o documento abre
os.environ.setdefault("PINNEAPPLE_LPM_RENDER", "0")


def _card(out, family: str, *, held: float | None, baseline: float | None = 0.9, tolerance: float = 0.05,
          refined: list[int] | None = None) -> None:
    directory = out / family / "model"
    directory.mkdir(parents=True, exist_ok=True)
    card = {"schema": "pinneapple.lpm.family_card/1", "family": {"name": family, "title": f"{family} title"},
            "dataset": {"n_designs": 40, "n_geometries": 10, "refined_geometries": refined or []},
            "split": {"policy": "random by geometry", "n_train_designs": 30, "n_holdout_designs": 10}}
    if held is not None:
        card["held_out"] = {"relative_l2": held, "constant_field_baseline_relative_l2": baseline,
                            "relative_l2_p90": held * 1.2, "n_designs": 10, "n_points": 960,
                            "tolerance": tolerance, "within_tolerance": held <= tolerance}
    (directory / "card.json").write_text(json.dumps(card), encoding="utf-8")


def test_every_family_gets_a_row_with_its_own_verdict(tmp_path):
    _card(tmp_path, "pp_wing3d", held=0.08, tolerance=0.10)
    _card(tmp_path, "pp_nozzle", held=0.30)
    document = lpm_report.collect(tmp_path)
    rows = {row["family"]: row for row in document["rows"]}
    assert rows["pp_wing3d"]["verdict"] == "inside tolerance"
    assert rows["pp_nozzle"]["verdict"] == "over tolerance"
    assert rows["pp_nozzle"]["beats_baseline"] is True
    assert document["commit"]                            # a number without a commit cannot be placed


def test_a_family_without_a_measured_held_out_says_so_rather_than_zero(tmp_path):
    _card(tmp_path, "pp_novo", held=None)
    row = lpm_report.collect(tmp_path)["rows"][0]
    assert row["held_out"] is None and row["verdict"] == "not fitted yet"


def test_the_snapshot_is_what_the_refinement_is_compared_against(tmp_path):
    stamp = tmp_path / "report" / "snapshots" / "20260101T000000Z"
    stamp.mkdir(parents=True)
    (tmp_path / "report" / "snapshots" / "latest").write_text("20260101T000000Z", encoding="utf-8")
    (stamp / "pp_wing3d.card.json").write_text(json.dumps({"held_out": {"relative_l2": 0.361}}), encoding="utf-8")
    _card(tmp_path, "pp_wing3d", held=0.25, refined=[10, 11])
    (tmp_path / "pp_wing3d" / "model" / "refinement.json").write_text(
        json.dumps({"round": 1, "proposed": 2, "added": 2, "held_out_relative_l2": 0.25}), encoding="utf-8")
    document = lpm_report.collect(tmp_path)
    assert document["before"]["pp_wing3d"] == 0.361
    assert document["rows"][0]["refined"] == [10, 11]


def test_the_control_round_is_read_from_its_own_record_and_not_from_the_refinement(tmp_path):
    """O grupo de controle escreve em ``refinement-control.json``: dois arquivos, dois números, uma comparação."""
    _card(tmp_path, "pp_billet", held=0.20, refined=[90, 91])
    (tmp_path / "pp_billet" / "model" / "refinement.json").write_text(
        json.dumps({"round": 1, "proposed": 2, "added": 2, "held_out_relative_l2": 0.20}), encoding="utf-8")
    # o controle roda numa cópia do run: o registro dele mora no diretório `-control`, não ao lado do guiado
    control = tmp_path / "pp_billet-control" / "model"
    control.mkdir(parents=True)
    (control / "refinement-control.json").write_text(
        json.dumps({"round": 1, "proposed": 2, "added": 2, "held_out_relative_l2": 0.22,
                    "policy": "random control"}), encoding="utf-8")
    (control / "card.json").write_text(json.dumps({"held_out": {"relative_l2": 0.22}}), encoding="utf-8")
    document = lpm_report.collect(tmp_path)
    row = document["rows"][0]
    assert row["control"]["held_out_relative_l2"] == 0.22
    # a cópia do controle não é uma família: ela tem cartão e não pode aparecer na tabela como se fosse uma
    assert [r["family"] for r in document["rows"] if not r.get("planned")] == ["pp_billet"]
    assert row["refinement"]["held_out_relative_l2"] == 0.20      # o controle não sobrescreve a rodada guiada


def test_the_pdf_is_written_and_carries_the_comparison_it_was_given(tmp_path):
    _card(tmp_path, "pp_wing3d", held=0.36)
    (tmp_path / "report").mkdir(exist_ok=True)
    (tmp_path / "report" / "comparison-wing3d-shift.json").write_text(json.dumps({
        "corpus": "WING — an outside corpus, 1 case(s), cc-by-nc-4.0, validation-only only",
        "rows": [{"model": "lpm", "relative_l2": 5.631, "p90": 5.6, "worst": 5.6, "baseline": 0.952,
                  "gates": {"accuracy": "FAILED", "baseline": "FAILED"}}],
        "not_compared": [{"model": "DoMINO", "reason": "its inputs are a grid, not a point cloud"}]}), encoding="utf-8")
    document = lpm_report.collect(tmp_path)
    assert document["comparisons"][0]["rows"][0]["relative_l2"] == 5.631
    pdf = lpm_report.build_pdf(document, tmp_path / "out" / "relatorio.pdf")
    assert pdf.is_file() and pdf.stat().st_size > 5000
    assert pdf.read_bytes()[:5] == b"%PDF-"


def test_an_empty_campaign_is_refused_by_the_command_line_rather_than_producing_a_blank_page(tmp_path):
    assert lpm_report.main(["--out", str(tmp_path), "--pdf", str(tmp_path / "x.pdf")]) == 2
    assert not (tmp_path / "x.pdf").exists()


# ------------------------------------------------------------------ the experiments and the pipeline
def _queue(out, *jobs) -> None:
    (out / "queue").mkdir(parents=True, exist_ok=True)
    (out / "queue" / "queue.json").write_text(json.dumps({"schema": "pinneapple.lpm.queue/1", "jobs": list(jobs)}),
                                              encoding="utf-8")


def test_every_experiment_is_described_even_when_it_has_not_run(tmp_path):
    """The reason the section exists: a question that has not run yet is still a question, and it says so."""
    _card(tmp_path, "pp_wing3d", held=0.36)
    _queue(tmp_path, {"id": "wing3d-shift", "title": "pp_wing3d x corpus externo SHIFT", "status": "pending"})
    experiments = {item["id"]: item for item in lpm_report.collect(tmp_path)["experiments"]}
    assert set(experiments) == {spec["id"] for spec in lpm_report.EXPERIMENTS}
    for item in experiments.values():
        assert item["state"] and item["question"] and item["measure"] and item["answer"]
    assert experiments["E1"]["state"].startswith("1 de ")           # one measured, and the catalogue counted after it
    assert "na fila" in experiments["E3"]["state"]                   # what was only queued
    assert experiments["E3"]["reading"] == "—"                       # and no number is invented for it
    assert "não rodou" in experiments["E4"]["state"]                 # not even queued


def test_a_refinement_in_flight_is_read_from_the_dataset_manifest(tmp_path):
    """The card is written at the end of a fit, so a round that is running exists only in the manifest and in the
    progress file — which is exactly the state a reader is looking at while it runs."""
    _card(tmp_path, "pp_wing3d", held=0.36)
    (tmp_path / "pp_wing3d" / "dataset").mkdir()
    (tmp_path / "pp_wing3d" / "dataset" / "manifest.json").write_text(json.dumps({
        "refined_geometries": [400, 401, 402],
        "refinement": [{"round": 1, "proposed": 3, "threshold": 0.5}]}), encoding="utf-8")
    (tmp_path / "pp_wing3d" / "model" / "progress.json").write_text(json.dumps({
        "kind": "fit", "done": 120, "total": 600, "finished": False}), encoding="utf-8")
    experiment = next(item for item in lpm_report.collect(tmp_path)["experiments"] if item["id"] == "E2")
    assert "em andamento" in experiment["state"]
    assert "pp_wing3d" in experiment["state"] and "120/600" in experiment["state"]
    assert "3 corpos novos" in experiment["state"] and "0.5" in experiment["state"]
    assert "fila" not in experiment["state"]                        # nothing was queued in this campaign


def test_the_pipeline_is_described_stage_by_stage_and_reaches_the_document(tmp_path):
    _card(tmp_path, "pp_novo", held=0.2)
    document = lpm_report.collect(tmp_path)
    assert [stage["stage"] for stage in document["pipeline"]] == [str(number) for number in range(9)]
    for stage in document["pipeline"]:
        assert stage["name"] and stage["what"] and stage["gives"] and stage["where"]
    pdf = lpm_report.build_pdf(document, tmp_path / "out" / "relatorio.pdf")
    assert pdf.is_file() and pdf.read_bytes()[:5] == b"%PDF-"


def test_each_family_carries_what_it_tests_and_which_reference_defines_it(tmp_path):
    """A row of the E1 table is not only a number: it is a physics, a reference and a parameter set."""
    _card(tmp_path, "pp_wing3d", held=0.36)
    path = tmp_path / "pp_wing3d" / "model" / "card.json"
    card = json.loads(path.read_text(encoding="utf-8"))
    card["family"] |= {"domain": "aerodynamics / 3-D wing", "dim": 3, "field_names": ["cp"], "field_units": ["-"],
                       "geometry_params": {"aspect_ratio": [4.0, 10.0], "sweep_le_deg": [0.0, 35.0]},
                       "operating_params": {"alpha_deg": [-2.0, 8.0], "mach": [0.2, 0.82]},
                       "reference": {"name": "3-D vortex lattice"}}
    path.write_text(json.dumps(card), encoding="utf-8")
    row = lpm_report.collect(tmp_path)["rows"][0]
    assert row["domain"] == "aerodynamics / 3-D wing" and row["reference"] == "3-D vortex lattice"
    assert list(row["geometry_params"]) == ["aspect_ratio", "sweep_le_deg"]
    assert list(row["operating_params"]) == ["alpha_deg", "mach"]
    assert row["field"] == "cp"



# ------------------------------------------------------------------- a física, a geometria e o campo, no documento
def test_every_row_carries_the_equation_its_reference_solves(tmp_path):
    """Um número sem a grandeza que ele mede não diz nada: a equação vem da família, não de uma tabela paralela."""
    _card(tmp_path, "pp_wing3d", held=0.36)
    _card(tmp_path, "pp_plate", held=None)
    rows = {row["family"]: row for row in lpm_report.collect(tmp_path)["rows"]}
    assert rows["pp_wing3d"]["equations"] and r"\Gamma" in rows["pp_wing3d"]["equations"][0]
    assert rows["pp_plate"]["equations"] and r"\sigma_{\theta\theta}" in rows["pp_plate"]["equations"][0]
    planned = [row for row in rows.values() if row.get("planned")]
    assert planned and all(row["equations"] for row in planned)     # inclusive o que ainda não rodou


def test_the_geometry_of_a_family_is_drawn_from_the_family_itself(tmp_path):
    """A figura da geometria é o que a família desenha: o teste falha se o desenho deixar de ser o que o dataset tem."""
    from benchmarks import lpm_report

    families = lpm_report._families()
    assert families, "o registro não importou"
    pages = lpm_report._chart_geometries(families, ["pp_wing3d", "pp_plate", "pp_pipeflow"], tmp_path / "g")
    assert len(pages) == 1 and pages[0].name.startswith("geometrias-2d")   # só as 2-D passam pelo desenho
    assert pages[0].stat().st_size > 5000
    wing = lpm_report._shape(families["pp_wing3d"])
    assert wing["dim"] == 3 and wing["points"].shape[1] == 3      # as três coordenadas, não uma projeção
    plate = lpm_report._shape(families["pp_plate"])
    assert plate["dim"] == 2 and plate["x"].size == plate["y"].size > 3


def test_an_elongated_family_keeps_its_shape_readable(tmp_path):
    """O pp_eddycurrent é uma faixa de 380:1: com aspecto igual ela vira uma linha de um pixel, e a miniatura deixa de
    mostrar que aquilo é uma geometria. O aspecto fica livre, e o rótulo diz que ficou."""
    from benchmarks import lpm_report

    families = lpm_report._families()
    pages = lpm_report._chart_geometries(families, ["pp_eddycurrent", "pp_plate"], tmp_path / "g")
    assert len(pages) == 1 and pages[0].stat().st_size > 5000
    assert families["pp_eddycurrent"].n_points == 80


def test_the_three_panels_are_drawn_from_the_view_the_fit_left_behind(tmp_path):
    """Referência, previsão e erro saem do view.json: o painel não pode discordar do número do cartão."""
    directory = tmp_path / "pp_wing3d" / "model"
    directory.mkdir(parents=True)
    points = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    (directory / "view.json").write_text(json.dumps({
        "family": "pp_wing3d", "fields": ["cp"], "units": ["-"],
        "samples": [{"label": "held-out 7", "held_out": True, "relative_l2": 0.2, "points": points,
                     "target": {"cp": [-1.0, 0.0, 0.5, 1.0]}, "pred": {"cp": [-0.9, 0.1, 0.4, 0.8]}}]}),
        encoding="utf-8")
    (directory / "card.json").write_text(json.dumps({"family": {"name": "pp_wing3d"}}), encoding="utf-8")
    views = lpm_report._views(tmp_path, [{"family": "pp_wing3d", "title": "asa"}])
    assert len(views) == 1 and views[0]["sample"]["relative_l2"] == 0.2
    image = lpm_report._chart_field(views[0], tmp_path / "campos" / "pp_wing3d.png")
    assert image and image.stat().st_size > 5000


def test_the_two_catalogues_are_explained_where_a_reader_looks_for_them(tmp_path):
    """O critério de cada catálogo vai para o PDF com o nome de quem o adota — não fica só no JSON da fila."""
    _card(tmp_path, "pp_wing3d", held=0.3447, tolerance=0.10, baseline=0.953)
    _queue(tmp_path, {"id": "pp_car-rigor", "status": "skipped", "title": "car — catálogo rigor",
                      "detail": "pp_wing3d is at 0.345 against a tolerance of 0.100"},
             {"id": "pp_car-baseline", "status": "pending", "title": "car — catálogo baseline"})
    document = json.loads((tmp_path / "queue" / "queue.json").read_text(encoding="utf-8"))
    document["catalogues"] = {"rigor": {"title": "Catálogo rigor", "criterion": "tolerance",
                                        "means": "a alegação forte", "admits": "as 45", "today": "não admitido"},
                              "baseline": {"title": "Catálogo baseline", "criterion": "baseline",
                                           "means": "a alegação honesta", "admits": "as 45", "today": "admitido"}}
    (tmp_path / "queue" / "queue.json").write_text(json.dumps(document), encoding="utf-8")
    collected = lpm_report.collect(tmp_path)
    assert set(collected["queue"]["catalogues"]) == {"rigor", "baseline"}
    pdf = lpm_report.build_pdf(collected, tmp_path / "out" / "relatorio.pdf")
    assert pdf.is_file() and pdf.read_bytes()[:5] == b"%PDF-"


def test_the_depth_study_reaches_the_document_with_both_scales_and_the_exponent(tmp_path):
    """O estudo de profundidade é um número medido, não uma opinião: as duas escalas e o expoente vão para o PDF."""
    _card(tmp_path, "pp_cht", held=0.1217, tolerance=0.05)
    (tmp_path / "report").mkdir(exist_ok=True)
    (tmp_path / "report" / "depth.json").write_text(json.dumps({
        "schema": "pinneapple.lpm.depth/1", "median_exponent": 0.62,
        "rows": [{"family": "pp_cht",
                  "shallow": {"relative_l2": 0.1217, "n_geometries": 120, "tolerance": 0.05},
                  "deep": {"relative_l2": 0.0451, "n_geometries": 480, "tolerance": 0.05},
                  "exponent": 0.62, "within_tolerance": True}]}), encoding="utf-8")
    document = lpm_report.collect(tmp_path)
    assert document["depth"]["rows"][0]["deep"]["n_geometries"] == 480
    pdf = lpm_report.build_pdf(document, tmp_path / "out" / "relatorio.pdf")
    assert pdf.is_file() and pdf.read_bytes()[:5] == b"%PDF-"
