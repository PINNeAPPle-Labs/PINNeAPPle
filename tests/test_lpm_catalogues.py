"""Os dois catálogos: o mesmo conjunto sob dois critérios, e exatamente um treino por família.

O teste que importa é o de baixo, com a fila de verdade e um portão de verdade: com o pp_wing3d acima da tolerância, o
catálogo rigor não roda e o baseline roda; com o pp_wing3d dentro da tolerância, é o contrário. Nos dois casos a família
treina uma vez, e o registro diz por qual critério — que é a única coisa que um leitor do relatório precisa saber.
"""
from __future__ import annotations

import json
import sys

from benchmarks import lpm_catalogues, lpm_queue


def _job(out, family: str, *, ident: str, depends: list[str] | None = None) -> dict:
    """Um trabalho de mentira que faz o que um treino faz de verdade: deixa o cartão no fim e uma linha no trace."""
    script = (
        "import pathlib, sys\n"
        "root, tag = pathlib.Path(sys.argv[1]), sys.argv[2]\n"
        "model = root / tag / 'model'\n"
        "model.mkdir(parents=True, exist_ok=True)\n"
        "(model / 'card.json').write_text('{}')\n"
        "open(root / 'trace.txt', 'a').write(tag + '\\n')\n")
    return {"id": ident, "title": f"{family}: treino completo", "cwd": str(out),
            "command": [sys.executable, "-c", script, str(out), family, "--families", family],
            "requires": ["pp_wing3d"], "depends_on": depends or [], "status": "pending"}


def _card(out, family: str, *, held: float, tolerance: float = 0.10, baseline: float = 0.953) -> None:
    directory = out / family / "model"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "card.json").write_text(json.dumps({"family": {"name": family},
                                                     "held_out": {"relative_l2": held, "tolerance": tolerance,
                                                                  "constant_field_baseline_relative_l2": baseline}}),
                                         encoding="utf-8")


def _queue(tmp_path, out, *jobs) -> object:
    path = tmp_path / "queue" / "queue.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema": lpm_queue.QUEUE_SCHEMA, "jobs": list(jobs)}), encoding="utf-8")
    return path


def test_each_family_gets_one_job_per_catalogue_and_the_command_is_copied_not_rewritten(tmp_path):
    document = {"jobs": [_job(tmp_path, "pp_car", ident="car-full", depends=["fin3d-refine"]),
                         _job(tmp_path, "pp_pipeflow", ident="pipeflow-full", depends=["car-full"]),
                         {"id": "refine", "command": ["/usr/bin/true"], "status": "pending"}]}
    rewritten, notes = lpm_catalogues.apply(document, tmp_path)
    jobs = {job["id"]: job for job in rewritten["jobs"]}
    assert set(jobs) == {"refine", "pp_car-rigor", "pp_car-baseline", "pp_pipeflow-rigor", "pp_pipeflow-baseline"}
    assert len(notes) == 2
    assert "requires" not in jobs["refine"]        # o que não era da fila de treino não muda
    assert jobs["pp_car-rigor"]["requires"] == [{"family": "pp_wing3d", "criterion": "tolerance"}]
    assert jobs["pp_car-baseline"]["requires"] == [{"family": "pp_wing3d", "criterion": "baseline"}]
    assert jobs["pp_car-rigor"]["command"] == document["jobs"][0]["command"]   # copiado, não reescrito
    assert jobs["pp_car-rigor"]["command"][-1] == "pp_car"
    assert jobs["pp_car-baseline"]["depends_on"] == ["fin3d-refine", "pp_car-rigor"]
    # a cadeia passa pelo baseline, que é o último dos dois a terminar: a ordem da campanha é preservada
    assert jobs["pp_pipeflow-rigor"]["depends_on"] == ["pp_car-baseline"]
    # o skip é o cartão e não o dataset: um fit que morreu no meio não pode ser dado por feito
    assert jobs["pp_car-rigor"]["skip_if"] == str(tmp_path / "pp_car" / "model" / "card.json")
    assert jobs["pp_car-rigor"]["skip_if"] == jobs["pp_car-baseline"]["skip_if"]
    assert set(rewritten["catalogues"]) == {"rigor", "baseline"}
    for spec in rewritten["catalogues"].values():
        assert spec["criterion"] and spec["means"] and spec["admits"] and spec["today"]


def test_a_queue_that_already_has_the_two_catalogues_is_left_alone(tmp_path):
    document = {"jobs": [{"id": "pp_car-rigor", "command": ["/usr/bin/true"],
                          "requires": [{"family": "pp_wing3d", "criterion": "tolerance"}]}]}
    rewritten, notes = lpm_catalogues.apply(document, tmp_path)
    assert notes == [] and rewritten["jobs"] == document["jobs"]


def test_with_the_wing_over_tolerance_the_baseline_runs_and_the_rigor_says_why_it_did_not(tmp_path):
    out = tmp_path / "campaign"
    out.mkdir()
    _card(out, "pp_wing3d", held=0.3447)                        # acima de 0,10, abaixo de 0,953: o caso de hoje
    document = {"jobs": [_job(out, "pp_car", ident="car-full"),
                         _job(out, "pp_pipeflow", ident="pipeflow-full", depends=["car-full"])]}
    rewritten, _ = lpm_catalogues.apply(document, out)
    path = tmp_path / "queue" / "queue.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(rewritten), encoding="utf-8")

    assert lpm_queue.run_queue(out, path, report=False, echo=lambda *_: None) == 0
    jobs = {job["id"]: job for job in json.loads(path.read_text(encoding="utf-8"))["jobs"]}
    assert jobs["pp_car-rigor"]["status"] == "skipped" and "0.345" in jobs["pp_car-rigor"]["detail"]
    assert jobs["pp_car-baseline"]["status"] == "done"
    assert jobs["pp_pipeflow-rigor"]["status"] == "skipped"
    assert jobs["pp_pipeflow-baseline"]["status"] == "done"
    # uma família, um treino: o catálogo rigor não rodou e nada rodou duas vezes
    assert (out / "trace.txt").read_text(encoding="utf-8").split() == ["pp_car", "pp_pipeflow"]


def test_when_the_wing_reaches_its_tolerance_the_rigor_catalogue_is_the_one_that_runs(tmp_path):
    out = tmp_path / "campaign"
    out.mkdir()
    _card(out, "pp_wing3d", held=0.08)                          # dentro de 0,10: agora o catálogo rigor admite
    document = {"jobs": [_job(out, "pp_car", ident="car-full")]}
    rewritten, _ = lpm_catalogues.apply(document, out)
    path = tmp_path / "queue" / "queue.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(rewritten), encoding="utf-8")

    lpm_queue.run_queue(out, path, report=False, echo=lambda *_: None)
    jobs = {job["id"]: job for job in json.loads(path.read_text(encoding="utf-8"))["jobs"]}
    assert jobs["pp_car-rigor"]["status"] == "done"
    assert jobs["pp_car-baseline"]["status"] == "skipped"        # o trabalho já estava feito, e o registro diz isso
    assert "already there" in jobs["pp_car-baseline"]["detail"]
    assert (out / "trace.txt").read_text(encoding="utf-8").split() == ["pp_car"]
