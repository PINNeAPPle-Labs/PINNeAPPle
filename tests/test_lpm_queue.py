"""The queue: one job at a time, on record, and it stops when three in a row fail."""
from __future__ import annotations

import json
import os

import pytest

from benchmarks import lpm_queue


def _queue(tmp_path, jobs, report=None):
    path = tmp_path / "queue" / "queue.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {"schema": lpm_queue.QUEUE_SCHEMA, "jobs": jobs}
    if report:
        document["report"] = report
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _quiet(*_: object) -> None:
    return None


def test_a_job_without_a_command_is_a_typo_not_a_job(tmp_path):
    path = _queue(tmp_path, [{"id": "sem-comando"}])
    with pytest.raises(ValueError, match="has no"):
        lpm_queue.load(path)
    with pytest.raises(FileNotFoundError, match="not there"):
        lpm_queue.load(tmp_path / "nao-existe.json")


def test_the_jobs_run_in_order_and_each_one_is_on_record(tmp_path):
    out = tmp_path / "campaign"
    out.mkdir()
    trace = out / "trace.txt"
    jobs = [{"id": "a", "command": ["/bin/sh", "-c", f"echo a >> {trace}"]},
            {"id": "b", "command": ["/bin/sh", "-c", f"echo b >> {trace}"], "depends_on": ["a"]}]
    path = _queue(tmp_path, jobs)
    assert lpm_queue.run_queue(out, path, report=False, echo=_quiet) == 0
    assert trace.read_text(encoding="utf-8").split() == ["a", "b"]
    document = json.loads(path.read_text(encoding="utf-8"))
    assert [job["status"] for job in document["jobs"]] == ["done", "done"]
    assert all(job["started_at"] and job["finished_at"] for job in document["jobs"])


def test_a_failure_marks_the_job_and_leaves_the_next_one_blocked(tmp_path):
    out = tmp_path / "campaign"
    out.mkdir()
    jobs = [{"id": "ruim", "command": ["/bin/sh", "-c", "echo 'sem solver' >&2; exit 3"]},
            {"id": "depois", "command": ["/usr/bin/true"], "depends_on": ["ruim"]}]
    path = _queue(tmp_path, jobs)
    assert lpm_queue.run_queue(out, path, report=False, echo=_quiet) == 1
    document = json.loads(path.read_text(encoding="utf-8"))
    failed, blocked = document["jobs"]
    assert failed["status"] == "failed" and "exit 3" in failed["detail"]
    assert "sem solver" in failed["detail"]                      # the last line of the log travels with the failure
    assert blocked["status"] == "blocked" and "ruim" in blocked["detail"]


def test_a_job_whose_output_is_already_there_is_skipped(tmp_path):
    out = tmp_path / "campaign"
    out.mkdir()
    (out / "pronto.json").write_text("{}", encoding="utf-8")
    path = _queue(tmp_path, [{"id": "feito", "command": ["/usr/bin/true"], "skip_if": str(out / "pronto.json")}])
    lpm_queue.run_queue(out, path, report=False, echo=_quiet)
    assert json.loads(path.read_text(encoding="utf-8"))["jobs"][0]["status"] == "skipped"


def test_a_live_campaign_lock_is_what_the_queue_waits_for(tmp_path):
    out = tmp_path / "campaign"
    out.mkdir()
    assert lpm_queue.campaign_alive(out) is False                  # no lock at all
    (out / ".campaign.lock").write_text("999999 2026-11-28T20:00\n", encoding="utf-8")
    assert lpm_queue.campaign_alive(out) is False                  # a pid that is gone is a stale lock
    (out / ".campaign.lock").write_text(f"{os.getpid()} 2026-11-28T20:00\n", encoding="utf-8")
    assert lpm_queue.campaign_alive(out) is True


def test_the_report_is_rebuilt_after_each_job(tmp_path):
    out = tmp_path / "campaign"
    out.mkdir()
    rebuilt = out / "rebuilt.txt"
    # ``{out}`` is substituted by the runner, which is how the real queue passes the campaign directory
    report = {"cwd": str(tmp_path), "command": ["/bin/sh", "-c", f"echo {{out}} >> {rebuilt}"]}
    path = _queue(tmp_path, [{"id": "um", "command": ["/usr/bin/true"]},
                             {"id": "dois", "command": ["/usr/bin/true"]}], report=report)
    lpm_queue.run_queue(out, path, echo=_quiet)
    lines = rebuilt.read_text(encoding="utf-8").split()
    assert len(lines) == 2 and all(line == str(out) for line in lines)   # once per job, {out} substituted


def test_a_command_that_cannot_start_is_a_failed_job_not_a_dead_queue(tmp_path):
    out = tmp_path / "campaign"
    out.mkdir()
    path = _queue(tmp_path, [{"id": "typo", "command": ["/nao/existe/este/binario"]},
                             {"id": "depois", "command": ["/usr/bin/true"]}])
    assert lpm_queue.run_queue(out, path, report=False, echo=_quiet) == 1
    first, second = json.loads(path.read_text(encoding="utf-8"))["jobs"]
    assert first["status"] == "failed" and "could not start" in first["detail"]
    assert second["status"] == "done"                # no dependency, so the queue walked on


# ------------------------------------------------------------------ the gate: what earns the work that builds on it
def _card(out, family, *, held=None, tolerance=0.10, baseline=0.90):
    directory = out / family / "model"
    directory.mkdir(parents=True, exist_ok=True)
    card = {"schema": "pinneapple.lpm.family_card/1", "family": {"name": family}}
    if held is not None:
        card["held_out"] = {"relative_l2": held, "tolerance": tolerance,
                            "constant_field_baseline_relative_l2": baseline}
    (directory / "card.json").write_text(json.dumps(card), encoding="utf-8")


def test_a_card_earns_the_next_stage_only_inside_its_tolerance_and_above_the_constant_field(tmp_path):
    _card(tmp_path, "pp_boa", held=0.06)
    _card(tmp_path, "pp_ruim", held=0.36)
    _card(tmp_path, "pp_media", held=0.90, tolerance=0.95, baseline=0.90)   # inside the tolerance, but the
    # constant field is no worse: a number that only says "below 0.95" says nothing
    _card(tmp_path, "pp_vazia")
    assert lpm_queue.card_gate(tmp_path, "pp_boa")[0] == "ready"
    assert lpm_queue.card_gate(tmp_path, "pp_ruim")[0] == "skipped"
    assert "0.360" in lpm_queue.card_gate(tmp_path, "pp_ruim")[1]
    assert lpm_queue.card_gate(tmp_path, "pp_media")[0] == "skipped"
    assert "constant field" in lpm_queue.card_gate(tmp_path, "pp_media")[1]
    assert lpm_queue.card_gate(tmp_path, "pp_nada")[0] == "blocked"
    assert lpm_queue.card_gate(tmp_path, "pp_vazia")[0] == "blocked"


def test_a_job_that_requires_a_family_skips_instead_of_running_on_top_of_it(tmp_path):
    out = tmp_path / "campaign"
    out.mkdir()
    _card(out, "pp_ruim", held=0.36)
    ran = out / "ran.txt"
    jobs = [{"id": "novo", "command": ["/bin/sh", "-c", f"echo novo >> {ran}"], "requires": ["pp_ruim"]},
            {"id": "outro", "command": ["/bin/sh", "-c", f"echo outro >> {ran}"], "requires": ["pp_ausente"]},
            {"id": "livre", "command": ["/bin/sh", "-c", f"echo livre >> {ran}"]}]
    path = _queue(tmp_path, jobs)
    lpm_queue.run_queue(out, path, report=False, echo=_quiet)
    statuses = {job["id"]: job for job in json.loads(path.read_text(encoding="utf-8"))["jobs"]}
    assert statuses["novo"]["status"] == "skipped" and "tolerance" in statuses["novo"]["detail"]
    assert statuses["outro"]["status"] == "blocked" and "no card" in statuses["outro"]["detail"]
    assert statuses["livre"]["status"] == "done"
    assert ran.read_text(encoding="utf-8").split() == ["livre"]      # only the ungated job actually ran


def test_the_gate_lets_the_job_through_when_the_card_earned_it(tmp_path):
    out = tmp_path / "campaign"
    out.mkdir()
    _card(out, "pp_boa", held=0.06)
    ran = out / "ran.txt"
    path = _queue(tmp_path, [{"id": "segue", "command": ["/bin/sh", "-c", f"echo ok >> {ran}"],
                              "requires": ["pp_boa"]}])
    assert lpm_queue.run_queue(out, path, report=False, echo=_quiet) == 0
    assert ran.read_text(encoding="utf-8").split() == ["ok"]


def test_a_requirement_can_ask_for_the_weaker_claim_and_say_so_in_the_record(tmp_path):
    """A model at 0.34 against a constant field of 0.95 has learnt something, even having missed a tolerance of 0.10:
    a job that does not build on that family's physics can say which claim it is waiting for."""
    out = tmp_path / "campaign"
    out.mkdir()
    _card(out, "pp_wing", held=0.345, tolerance=0.10, baseline=0.953)
    strict, weaker = ({"id": "estrito", "command": ["/usr/bin/true"],
                       "requires": [{"family": "pp_wing", "criterion": "tolerance"}]},
                      {"id": "folgado", "command": ["/usr/bin/true"],
                       "requires": [{"family": "pp_wing", "criterion": "baseline"}]})
    path = _queue(tmp_path, [strict, weaker])
    lpm_queue.run_queue(out, path, report=False, echo=_quiet)
    jobs = {job["id"]: job for job in json.loads(path.read_text(encoding="utf-8"))["jobs"]}
    assert jobs["estrito"]["status"] == "skipped" and "tolerance" in jobs["estrito"]["detail"]
    assert jobs["folgado"]["status"] == "done"
    assert lpm_queue.card_gate(out, "pp_wing", "baseline")[0] == "ready"
    assert lpm_queue.card_gate(out, "pp_wing", "inventado")[0] == "blocked"


def test_a_job_added_to_the_file_while_the_queue_runs_is_picked_up(tmp_path):
    """The queue is the record, and a person edits it: a job appended between two jobs runs in the same process.

    The campaign runs for a day; a queue that has to be restarted to accept a job is a queue that is restarted at the
    wrong moment. The first job here rewrites the file with a third one, and the runner reads it before the next.
    """
    out = tmp_path / "campaign"
    out.mkdir()
    trace = out / "trace.txt"
    path = _queue(tmp_path, [{"id": "a", "command": ["/usr/bin/true"]}, {"id": "b", "command": ["/usr/bin/true"]}])
    appended = (
        "import json, pathlib\n"
        f"p = pathlib.Path({str(path)!r})\n"
        "d = json.loads(p.read_text())\n"
        "d['jobs'].append({'id': 'c', 'command': ['/bin/sh', '-c', "
        f"'echo c >> {trace}']}})\n"
        "p.write_text(json.dumps(d))\n"
    )
    document = json.loads(path.read_text(encoding="utf-8"))
    document["jobs"][0]["command"] = [__import__("sys").executable, "-c", appended]
    path.write_text(json.dumps(document), encoding="utf-8")

    assert lpm_queue.run_queue(out, path, report=False, echo=_quiet) == 0
    statuses = {job["id"]: job["status"] for job in json.loads(path.read_text(encoding="utf-8"))["jobs"]}
    assert statuses == {"a": "done", "b": "done", "c": "done"}
    assert trace.read_text(encoding="utf-8").split() == ["c"]


def test_a_half_written_queue_does_not_stop_the_runner(tmp_path):
    """An editor that truncates the file and then writes it is one bad read away from a dead campaign, so it is not."""
    out = tmp_path / "campaign"
    out.mkdir()
    trace = out / "trace.txt"
    path = _queue(tmp_path, [{"id": "a", "command": ["/usr/bin/true"]}, {"id": "b", "command": ["/usr/bin/true"]}])
    document = json.loads(path.read_text(encoding="utf-8"))
    document["jobs"][0]["command"] = ["/bin/sh", "-c", f"printf '{{' > {path}; echo a >> {trace}"]
    document["jobs"][1]["depends_on"] = ["a"]
    path.write_text(json.dumps(document), encoding="utf-8")
    lpm_queue.run_queue(out, path, report=False, echo=_quiet)
    assert trace.read_text(encoding="utf-8").split() == ["a"]
    statuses = {job["id"]: job["status"] for job in json.loads(path.read_text(encoding="utf-8"))["jobs"]}
    assert statuses == {"a": "done", "b": "done"}      # the unreadable file did not stop job b
