"""A fila: o projeto caro sai da requisição, e o trabalho tem estado em disco — não em memória de um processo.

O que este arquivo protege são as três decisões que fazem de uma fila uma fila:

* **a recusa acontece no enfileiramento.** Chegar à frente da fila para descobrir que o parâmetro não existe é gastar a
  vez de quem esperou: o projeto é checado contra a família antes de virar trabalho;
* **o direito de resolver é exclusivo.** Dois trabalhadores não resolvem o mesmo caso — o marcador é criado com
  ``O_EXCL``, e quem perde passa ao próximo;
* **um trabalho que falha não é re-tentado em silêncio.** Ele fica ``failed`` com o motivo escrito, porque uma fila que
  re-tenta esconde justamente o caso que não converge.
"""
from __future__ import annotations

import json

import pytest

from pinneapple_neural import lpm_jobs


def _requeue(root, family="pp_plate", design=None, operating=None):
    return lpm_jobs.enqueue(family, design if design is not None else
                            {"hole_mm": 8.0, "plate_width_mm": 200.0, "thickness_mm": 4.0},
                            operating if operating is not None else {"tension_mpa": 100.0}, root=root)


def test_a_parameter_the_family_does_not_take_is_refused_at_the_enqueue(tmp_path):
    with pytest.raises(KeyError) as erro:
        lpm_jobs.enqueue("pp_plate", {"diametro": 10.0}, {"tension_mpa": 100.0}, root=tmp_path)
    assert "hole_mm" in str(erro.value)              # a mensagem diz o que a família espera
    assert not list(tmp_path.glob("*/job.json")), "um enfileiramento recusado não deixa trabalho na fila"


def test_a_value_outside_the_family_range_is_refused_before_the_queue(tmp_path):
    with pytest.raises(ValueError, match="fora da faixa"):
        lpm_jobs.enqueue("pp_plate", {"hole_mm": 8.0, "plate_width_mm": 200.0, "thickness_mm": 4.0},
                         {"tension_mpa": 1.0e6}, root=tmp_path)


def test_an_unknown_family_is_refused_by_the_catalogue(tmp_path):
    with pytest.raises(KeyError):
        _requeue(tmp_path, family="pp_nao_existe")


def test_the_worker_resolves_the_job_and_the_result_lands_beside_it(tmp_path):
    record = _requeue(tmp_path)
    assert record["status"] == "queued" and record["id"]
    finished = lpm_jobs.run_one(tmp_path / record["id"])
    assert finished["status"] == "done", finished.get("reason")
    assert finished["route"] == "calculator"
    stored = json.loads((tmp_path / record["id"] / "result.json").read_text())
    assert stored["trust"] == "computed_directly_from_the_reference"
    assert (tmp_path / record["id"] / "field.npz").is_file()
    looked_up = lpm_jobs.status(record["id"], root=tmp_path)
    assert looked_up["status"] == "done" and looked_up["result"]["route"] == "calculator"


def test_two_workers_do_not_take_the_same_job(tmp_path):
    record = _requeue(tmp_path)
    first = lpm_jobs.claim(root=tmp_path, worker="a")
    assert first is not None and first.name == record["id"]
    assert lpm_jobs.claim(root=tmp_path, worker="b") is None      # o marcador já existe: é do primeiro
    assert json.loads((first / "job.json").read_text())["status"] == "running"


def test_a_job_that_fails_keeps_the_reason_and_is_not_retried(tmp_path, monkeypatch):
    from pinneapple_neural import lpm_direct

    def explode(*args, **kwargs):
        raise RuntimeError("o solver não está instalado")

    monkeypatch.setattr(lpm_direct, "run", explode)
    record = _requeue(tmp_path)
    finished = lpm_jobs.run_one(tmp_path / record["id"])
    assert finished["status"] == "failed" and "solver não está instalado" in finished["reason"]
    assert lpm_jobs.claim(root=tmp_path) is None                  # failed não volta para a fila


def test_a_status_of_something_that_does_not_exist_is_none(tmp_path):
    assert lpm_jobs.status("nao-existe", root=tmp_path) is None
    assert lpm_jobs.listing(root=tmp_path) == []
