"""A execução da campanha: cache, duplicata, timeout, retry, cancelamento, retomada e isolamento.

Cada teste aqui é uma das três maneiras pelas quais uma campanha falha sem que o solver esteja errado: o caso certo
rodando duas vezes, o caso errado derrubando o resto, a máquina reiniciando de madrugada. As tarefas de autoteste
(``selftest:ok``, ``:slow``, ``:fail``, ``:flaky``, ``:crash``) existem para isso: cada uma encena uma falha em
segundos, e o teste cobra o veredito — ``timeout`` não é ``failed``, ``cancelled`` não é ``failed``, e um processo que
morre com ``os._exit`` não leva a campanha junto.
"""
from __future__ import annotations

import json
import threading
import time

import numpy as np
import pytest

from pinneapple_neural.lpm_case import cad, runner
from pinneapple_neural.lpm_case.case import BoundaryCondition, MeshSpec, Surface


# ----------------------------------------------------------------------------------------- identidade e estado
def test_the_job_id_is_content_addressed():
    first = runner.Job("selftest:ok", {"value": 3})
    second = runner.Job("selftest:ok", {"value": 3})
    other = runner.Job("selftest:ok", {"value": 4})
    assert first.key == second.key
    assert first.key != other.key
    assert runner.Job("selftest:ok", {"value": 3}, note="outra nota").key == first.key


def test_the_store_writes_its_state_atomically_and_reads_it_back(tmp_path):
    store = runner.CaseStore(tmp_path)
    store.record("abc", status="done", seconds=1.5)
    assert not (tmp_path / "state.tmp").exists()
    again = runner.CaseStore(tmp_path)
    assert again.status("abc") == "done"
    assert again.state["abc"]["seconds"] == 1.5


# ------------------------------------------------------------------------------------- cache, duplicata e retomada
def test_identical_jobs_are_deduplicated_and_run_once(tmp_path):
    campaign = runner.Campaign(tmp_path, workers=2, timeout_s=30)
    summary = campaign.run([runner.Job("selftest:ok", {"value": 1}), runner.Job("selftest:ok", {"value": 1})])
    assert summary["duplicates"] == 1
    assert summary["ran"] == 1
    assert list(summary["outcomes"].values())[0]["status"] == "done"


def test_a_second_run_skips_what_already_succeeded(tmp_path):
    campaign = runner.Campaign(tmp_path, workers=1, timeout_s=30)
    job = runner.Job("selftest:ok", {"value": 9})
    first = campaign.run([job])
    assert first["skipped_done"] == 0
    second = runner.Campaign(tmp_path, workers=1, timeout_s=30).run([job])
    assert second["skipped_done"] == 1
    assert second["ran"] == 0


# ------------------------------------------------------------------------------- timeout, retry, aborto e isolamento
def test_a_case_that_overruns_its_deadline_is_a_timeout_and_not_a_failure(tmp_path):
    campaign = runner.Campaign(tmp_path, workers=1, timeout_s=1.0)
    summary = campaign.run([runner.Job("selftest:slow", {"seconds": 20})])
    outcome = list(summary["outcomes"].values())[0]
    assert outcome["status"] == "timeout"
    assert "1" in outcome["error"]


def test_a_case_that_raises_is_recorded_with_its_reason(tmp_path):
    campaign = runner.Campaign(tmp_path, workers=1, timeout_s=10)
    summary = campaign.run([runner.Job("selftest:fail", {"message": "o solver não convergiu"})],
                           resume=False)
    outcome = list(summary["outcomes"].values())[0]
    assert outcome["status"] == "failed"
    assert "código 1" in outcome["error"]


def test_a_case_that_kills_its_own_process_does_not_kill_the_campaign(tmp_path):
    campaign = runner.Campaign(tmp_path, workers=1, timeout_s=10)
    summary = campaign.run([runner.Job("selftest:ok", {"value": 2}), runner.Job("selftest:crash", {})])
    statuses = sorted(outcome["status"] for outcome in summary["outcomes"].values())
    assert statuses == ["done", "failed"]
    assert summary["ran"] == 2


def test_retries_turn_a_flaky_case_green(tmp_path):
    campaign = runner.Campaign(tmp_path, workers=1, timeout_s=10, retries=2, retry_delay_s=0.01)
    job = runner.Job("selftest:flaky", {"fail_times": 2})
    summary = campaign.run([job])
    outcome = summary["outcomes"][job.key]
    assert outcome["status"] == "done"
    assert outcome["attempts"] == 3


def test_without_retries_the_flaky_case_stays_failed(tmp_path):
    campaign = runner.Campaign(tmp_path, workers=1, timeout_s=10, retries=0)
    job = runner.Job("selftest:flaky", {"fail_times": 1})
    summary = campaign.run([job])
    assert summary["outcomes"][job.key]["status"] == "failed"
    assert summary["outcomes"][job.key]["attempts"] == 1


def test_a_second_attempt_succeeds_when_the_state_is_kept_between_runs(tmp_path):
    """O retry não é a única saída: uma campanha nova sobre o mesmo diretório também retoma o que falhou."""
    job = runner.Job("selftest:flaky", {"fail_times": 1})
    first = runner.Campaign(tmp_path, workers=1, timeout_s=10, retries=0).run([job])
    assert first["outcomes"][job.key]["status"] == "failed"
    second = runner.Campaign(tmp_path, workers=1, timeout_s=10, retries=0).run([job])
    assert second["outcomes"][job.key]["status"] == "done"


def test_cancelling_stops_the_campaign_and_a_later_run_finishes_it(tmp_path):
    campaign = runner.Campaign(tmp_path, workers=2, timeout_s=60)
    token = runner.CancelToken()
    jobs = [runner.Job("selftest:slow", {"seconds": 10, "index": index}) for index in range(4)]
    threading.Thread(target=lambda: (time.sleep(0.4), token.cancel()), daemon=True).start()
    cancelled = campaign.run(jobs, cancel=token)
    assert cancelled["counts"]["cancelled"] == 4
    assert cancelled["counts"]["done"] == 0

    resumed = runner.Campaign(tmp_path, workers=2, timeout_s=60).run(jobs, cancel=runner.CancelToken())
    assert resumed["counts"]["done"] == 4


def test_a_cancel_file_on_disk_stops_a_running_campaign(tmp_path):
    campaign = runner.Campaign(tmp_path, workers=1, timeout_s=60)
    job = runner.Job("selftest:slow", {"seconds": 10})
    threading.Thread(target=lambda: (time.sleep(0.4), (tmp_path / "CANCEL").write_text("agora", encoding="utf-8")),
                     daemon=True).start()
    summary = campaign.run([job], cancel=runner.CancelToken(tmp_path / "CANCEL"))
    assert summary["counts"]["cancelled"] == 1


def test_the_isolated_child_writes_its_log(tmp_path):
    campaign = runner.Campaign(tmp_path, workers=1, timeout_s=10)
    job = runner.Job("selftest:fail", {"message": "olha o motivo"})
    campaign.run([job], resume=False)
    log = campaign.store.log_path(job.key).read_text(encoding="utf-8")
    assert "olha o motivo" in log


# -------------------------------------------------------------------------------- a cadeia completa, ponta a ponta
def _conduction_case():
    box = cad.box_surface((0.0, 0.0, 0.0), (1.0, 0.6, 0.4), n=2)
    case = cad.auto_case(box, name="barra", material="steel", flow_axis=(1.0, 0.0, 0.0))
    for name, surface in list(case.surfaces.items()):
        if surface.kind == "inlet":
            case.surfaces[name] = Surface(name, "inlet", BoundaryCondition("fixed_temperature",
                                                                           {"temperature_k": 300.0}))
        elif surface.kind == "outlet":
            case.surfaces[name] = Surface(name, "outlet", BoundaryCondition("fixed_temperature",
                                                                            {"temperature_k": 400.0}))
        else:
            case.surfaces[name] = Surface(name, "wall", BoundaryCondition("adiabatic"))
    case.mesh = MeshSpec(kind="structured", h_m=0.05)
    return case


def test_the_whole_chain_geometry_mesh_case_solver_extraction_and_storage(tmp_path):
    """A condução numa barra tem solução exata: o fluxo é ``k·A·ΔT/L``, e é isso que o armazenamento tem de conter."""
    case = _conduction_case()
    summary = runner.run_case(case, "pinneapple_neural.lpm_case.demo:conduction", root=tmp_path, timeout_s=120)
    outcome = list(summary["outcomes"].values())[0]
    assert outcome["status"] == "done", outcome
    result = json.loads((tmp_path / "results" / list(summary["outcomes"])[0] / "result.json").read_text())
    value = result["value"]
    expected = 45.0 * 0.24 * 100.0 / 1.0
    assert value["qoi"]["flux_w"] == pytest.approx(expected, rel=1e-6)
    assert value["qoi"]["patches"]["inlet"]["mean"] == pytest.approx(300.0)
    assert value["qoi"]["patches"]["outlet"]["mean"] == pytest.approx(400.0)
    assert np.isfinite(value["qoi"]["field"]["mean"])
    assert summary["mesh"]["cached"] is False


def test_the_mesh_is_generated_once_and_shared_by_content(tmp_path):
    case = _conduction_case()
    first = runner.run_case(case, "pinneapple_neural.lpm_case.demo:conduction", root=tmp_path, timeout_s=120)
    second = runner.run_case(case, "pinneapple_neural.lpm_case.demo:conduction", root=tmp_path, timeout_s=120)
    assert first["mesh"]["cached"] is False
    assert second["mesh"]["cached"] is True
    assert second["mesh"]["mesh_id"] == first["mesh"]["mesh_id"]
    assert second["skipped_done"] == 1


def test_the_self_test_proves_the_environment(tmp_path):
    verdict = runner.selftest(tmp_path, workers=2, timeout_s=2.0)
    assert verdict["verdict"]["passed"] is True, verdict["verdict"]
