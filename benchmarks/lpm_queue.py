"""Run a list of campaign jobs one at a time: the next starts when the one before it ends, and each one is on record.

The campaign stops when it is killed and picks up where it stopped, so the thing that is missing overnight is not
resilience but *sequence*: the wing's refinement has to finish before the comparison against the outside corpus means
anything, the airfoil refit has to wait until no other fit is using the machine, and the report has to be rebuilt after
each of them. That is a queue, and this is it — a JSON list of jobs, a runner that holds the lock while one runs, and
`queue.json` itself as the record of what happened.

    python -m benchmarks.lpm_queue --out ~/lpm-campaign                    # run the queue that is there
    python -m benchmarks.lpm_queue --out ~/lpm-campaign --detach queue.log  # outlive the shell
    python -m benchmarks.lpm_queue --out ~/lpm-campaign --status            # what is queued, what ran

A job is ``{"id", "title", "cwd", "command", "status"}`` and optionally ``"log"``, ``"depends_on"`` and ``"skip_if"``.
``command`` is an argument vector, never a shell string: a job that needs a shell says so by asking for ``sh -c``, so
the queue cannot quietly turn a path with a space into two arguments.

Two waits are built in, because both were learnt the hard way:

* it waits for the campaign's own lock (``<out>/.campaign.lock``) to be free before every job, so a queue job never
  competes with a campaign for the same run directory or for the machine;
* it stops after three consecutive failures. A queue that keeps starting a job that cannot run is not a queue, it is a
  loop with a log file, and the third failure is the point where a person has to look.

The report hook is a job like any other and is simply run after each one, so the PDF in ``~/Downloads`` is never more
than one job out of date.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from benchmarks import _daemon

__all__ = ["QUEUE_SCHEMA", "load", "save", "campaign_alive", "run_job", "run_queue", "main"]

QUEUE_SCHEMA = "pinneapple.lpm.queue/1"
JOB_STATUSES = ("pending", "blocked", "running", "done", "skipped", "failed")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def load(path: Path) -> dict[str, Any]:
    """The queue file, with the schema checked: a job without an id or a command is a typo, not a job."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} is not there; a queue is a file with the jobs in it")
    document = json.loads(path.read_text(encoding="utf-8"))
    document.setdefault("schema", QUEUE_SCHEMA)
    for index, job in enumerate(document.get("jobs") or []):
        missing = [key for key in ("id", "command") if not job.get(key)]
        if missing:
            raise ValueError(f"{path}: job {index} has no {missing}")
    return document


def save(path: Path, document: dict[str, Any]) -> None:
    """Write the queue back, atomically: a half-written queue is a queue that loses a job on the next read."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, indent=1), encoding="utf-8")
    temporary.replace(path)


def campaign_alive(out: Path) -> bool:
    """Whether a campaign holds this directory's lock — the same test the guard script uses."""
    lock = out / ".campaign.lock"
    if not lock.is_file():
        return False
    try:
        pid = int(lock.read_text(encoding="utf-8").split()[0])
    except (OSError, ValueError, IndexError):
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def card_gate(out: Path, family: str, criterion: str = "tolerance") -> tuple[str, str]:
    """Whether a family's card earns the work that builds on it: ``(status, detail)``.

    Two criteria, because two different claims are worth gating on:

    * ``"tolerance"`` (the default) — measured on bodies it never saw, **inside the tolerance the family declared before
      measuring**, and better than the constant field. This is the family's own bar, and it means "the design space is
      where it said it would be".
    * ``"baseline"`` — measured on bodies it never saw, and better than the constant field. A weaker claim, and the
      honest one for work that does not build on that family's physics: a model at 0.34 against a baseline of 0.95 has
      learnt something real, even if it missed a tolerance of 0.10.

    Either way a job that declares ``requires`` never runs on top of a family that did not get there — it is skipped
    with the number that stopped it, because a queue that carries on regardless is how a campaign ends up with models
    nothing was ever verified against.
    """
    path = out / family / "model" / "card.json"
    if not path.is_file():
        return "blocked", f"{family} has no card yet: nothing measured to build on"
    try:
        card = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return "blocked", f"{family}'s card is unreadable ({exc})"
    held = card.get("held_out") or {}
    value = held.get("relative_l2")
    tolerance = held.get("tolerance")
    baseline = held.get("constant_field_baseline_relative_l2")
    if value is None:
        return "blocked", f"{family}'s card carries no held-out measurement"
    if baseline is not None and float(value) >= float(baseline):
        return "skipped", f"{family} is at {float(value):.3f}, no better than the constant field's {float(baseline):.3f}"
    if criterion == "tolerance" and tolerance is not None and float(value) > float(tolerance):
        return "skipped", f"{family} is at {float(value):.3f} against a tolerance of {float(tolerance):.3f}"
    if criterion not in ("tolerance", "baseline"):
        return "blocked", f"{criterion!r} is not a criterion this queue knows (tolerance, baseline)"
    verdict = (f" inside {float(tolerance):.3f}" if criterion == "tolerance" and tolerance is not None
               else f", past the constant field's {float(baseline):.3f}" if baseline is not None else "")
    return "ready", f"{family} at {float(value):.3f}{verdict}"


def _requirement(out: Path, item: Any) -> tuple[str, str]:
    """One entry of a job's ``requires``: a family's name, or the family and the criterion it has to meet."""
    if isinstance(item, dict):
        return card_gate(out, str(item.get("family", "")), str(item.get("criterion", "tolerance")))
    return card_gate(out, str(item))


def run_job(job: dict[str, Any], out: Path, *, echo=None) -> tuple[str, str]:
    """Run one job; returns ``(status, detail)``. The log is the job's own, so a failure names its own file."""
    skip_if = job.get("skip_if")
    if skip_if and Path(skip_if).expanduser().exists():
        return "skipped", f"{skip_if} is already there"
    command = [str(part) for part in job["command"]]
    cwd = Path(job.get("cwd") or out).expanduser()
    log = Path(job.get("log") or (out / "queue" / f"{job['id']}.log")).expanduser()
    log.parent.mkdir(parents=True, exist_ok=True)
    if echo:
        echo(f"{job['id']}: {' '.join(command)}")
    environment = dict(os.environ, PINNEAPPLE_QUIET_EXPERIMENTAL="1", MPLBACKEND="Agg")
    with open(log, "ab") as handle:
        handle.write(f"\n=== {_now()} {' '.join(command)}\n".encode())
        handle.flush()
        try:
            finished = subprocess.run(command, cwd=str(cwd), stdout=handle, stderr=subprocess.STDOUT,
                                      env=environment, check=False)
        except OSError as exc:                  # a typo in a path is a failed job, not a dead queue
            return "failed", f"could not start {command[0]!r}: {exc}"
    if finished.returncode == 0:
        return "done", f"exit 0, log {log}"
    tail = ""
    try:
        tail = " | ".join(log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:])
    except OSError:
        pass
    return "failed", f"exit {finished.returncode}, log {log}{f' — {tail[-200:]}' if tail else ''}"


def _reload(path: Path, current: dict[str, Any]) -> dict[str, Any]:
    """The queue as the file now says, because a person edits it while the runner works.

    The runner wakes up between jobs and re-reads its own list, so a job added, retitled or gated overnight is picked
    up without restarting the process — and a file being half-written by an editor is not: an unreadable queue leaves
    the runner on the copy it has, and the next job re-reads it.
    """
    try:
        return load(path)
    except (OSError, ValueError):
        return current


def _record(queue_path: Path, document: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
    """Write one job's state into the queue *as the file now is*: an edit made while it ran is not overwritten.

    Saving the runner's own copy would be simpler and would delete every job a person appended during a two-hour fit,
    which is the one moment a person edits a queue. So the file is read again, the job is replaced by id, and the rest
    of the file — including what the runner has not seen — is written back untouched.
    """
    document = _reload(queue_path, document)
    jobs = document.setdefault("jobs", [])
    for index, existing in enumerate(jobs):
        if existing.get("id") == job.get("id"):
            jobs[index] = job
            break
    else:
        jobs.append(job)
    document["updated_at"] = _now()
    save(queue_path, document)
    return document


def run_queue(out: Path, queue_path: Path, *, idle_s: float = 60.0, report: bool = True, echo=print) -> int:
    """Work through the queue; ``0`` when everything that could run, ran."""
    document = load(queue_path)
    jobs = document["jobs"]
    failures = 0
    index = 0
    while index < len(jobs):
        # the list is index-based and re-read before every job, so an edit lands at the next one and never mid-job —
        # and a job appended while this one runs is one the same process will get to
        document = _reload(queue_path, document)
        jobs = document["jobs"]
        if index >= len(jobs):
            break
        job = jobs[index]
        index += 1
        if job.get("status") in ("done", "skipped"):
            continue
        waiting = [dep for dep in job.get("depends_on") or []
                   if next((j.get("status") for j in jobs if j["id"] == dep), None) not in ("done", "skipped")]
        if waiting:
            job["status"] = "blocked"
            job["detail"] = f"waiting for {', '.join(waiting)}"
            document = _record(queue_path, document, job)
            echo(f"{job['id']}: blocked on {', '.join(waiting)}; not run")
            continue
        gates = [_requirement(out, item) for item in job.get("requires") or []]
        unmet = [detail for status, detail in gates if status == "skipped"]
        if unmet:
            job |= {"status": "skipped", "finished_at": _now(), "detail": "; ".join(unmet)}
            document = _record(queue_path, document, job)
            echo(f"{job['id']}: skipped — {'; '.join(unmet)}")
            continue
        pending = [detail for status, detail in gates if status == "blocked"]
        if pending:
            job |= {"status": "blocked", "detail": "; ".join(pending)}
            document = _record(queue_path, document, job)
            echo(f"{job['id']}: blocked — {'; '.join(pending)}")
            continue
        while campaign_alive(out):
            echo(f"{job['id']}: a campaign holds {out}/.campaign.lock; waiting {idle_s:.0f}s")
            time.sleep(idle_s)
        job |= {"status": "running", "started_at": _now(), "finished_at": None, "detail": ""}
        document = _record(queue_path, document, job)
        status, detail = run_job(job, out, echo=echo)
        job |= {"status": status, "finished_at": _now(), "detail": detail}
        document = _record(queue_path, document, job)
        echo(f"{job['id']}: {status} — {detail}")
        failures = failures + 1 if status == "failed" else 0
        if report and document.get("report"):
            _run_report(document["report"], out, echo=echo)
        if failures >= 3:
            echo("three failures in a row: stopping, this needs a person")
            break
    document["updated_at"] = _now()
    save(queue_path, document)
    return 0 if all(job.get("status") in ("done", "skipped", "blocked") for job in document["jobs"]) else 1


def _run_report(report: dict[str, Any], out: Path, *, echo) -> None:
    """Rebuild the PDF after a job. A report that fails is logged and never stops the queue."""
    command = [str(part).replace("{out}", str(out)) for part in report["command"]]
    cwd = Path(report.get("cwd") or out).expanduser()
    log = Path(report.get("log") or (out / "queue" / "report.log")).expanduser()
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "ab") as handle:
        finished = subprocess.run(command, cwd=str(cwd), stdout=handle, stderr=subprocess.STDOUT,
                                  env=dict(os.environ, PINNEAPPLE_QUIET_EXPERIMENTAL="1", MPLBACKEND="Agg"),
                                  check=False)
    echo(f"report: {'rebuilt' if finished.returncode == 0 else f'failed (exit {finished.returncode})'}, log {log}")


def plan(out: Path, *, families: list[str] | None = None, scale: str = "full",
         validation: bool = True, surrogates_only: bool = True) -> dict[str, Any]:
    """Build the queue from the campaign's recipes — the one command that plays everything.

    The order is not the recipe's: **validation first**. A campaign that spends two days on sixty design spaces and
    only then discovers that its own numbers do not reproduce a published solver has spent two days on nothing. So the
    queue starts with the corpus somebody else solved (the SHIFT-Wing sample) and with the design spaces whose
    reference is a solver this repository calls, and only then lines up the rest in the recipe's order — cheapest
    first, which is the order that fails fast on the cheap ones.

    ``surrogates_only`` (the default) keeps **only the families that are the same use case as a Luminary reference
    model** (:mod:`pinneapple_neural.lpm_surrogates`): a field that costs hours and does not fit a formula. The régua
    families — the Ghia cavity, the bump, the contact — cost seconds and stay as the pipeline's verification, not as a
    model to train; queueing them would spend the night producing a model that does not give back the time it cost.
    ``surrogates_only=False`` queues every recipe.

    Every job carries a ``skip_if``: the artifact that means it is already done. Running the command again is
    therefore safe, and is how a campaign resumes after being stopped — nothing recomputes what already exists.
    """
    from pinneapple_neural.lpm_surrogates import SURROGATE_FAMILIES

    directory = Path(__file__).resolve().parent.parent
    recipes = json.loads((directory / "benchmarks" / "lpm_recipes.json").read_text())
    python = sys.executable or "python"

    #: os espaços de projeto cuja referência é um solver que este repositório chama, e portanto os únicos cujos
    #: números se conferem contra a verificação publicada do próprio solver — o que tem de funcionar antes do resto
    solver_first = ["pp_cavity_ghia", "pp_channelbump", "pp_contact2d"]
    allowed = set(SURROGATE_FAMILIES) if (surrogates_only and families is None) else None
    order = [name for name in recipes["order"] if (families is None or name in families)
             and (allowed is None or name in allowed)]
    ordered = [n for n in solver_first if n in order] + [n for n in order if n not in solver_first]

    jobs: list[dict[str, Any]] = []
    if validation and (families is None or "pp_shift_wing" in families):
        # o corpus mora onde a família o procura ($PINNEAPPLE_LPM_SHIFT_WING), não dentro do diretório da campanha:
        # o dado é cc-by-nc e fica fora do repositório e fora dos artefatos que a campanha publica
        root = Path(os.environ.get("PINNEAPPLE_LPM_SHIFT_WING") or Path.home() / "luminary-data" / "wing")
        jobs.append({
            "id": "shift-wing-data", "title": "SHIFT-Wing: baixar e compactar o corpus da Luminary",
            "cwd": str(directory), "status": "pending",
            "command": [python, "-m", "benchmarks.lpm_shift_wing", "build", "--out", str(root)],
            "skip_if": str(root / "shift_wing.npz")})
        ordered.insert(0, "pp_shift_wing")
        ordered = list(dict.fromkeys(ordered))          # a receita já pode listar a validação; ela entra uma vez

    for name in ordered:
        recipe = recipes.get("families", {}).get(name, {})
        jobs.append({
            "id": f"{name}-{scale}", "title": f"{name}: {recipe.get('geometries') or 'publicado'} corpos",
            "cwd": str(directory), "status": "pending",
            "command": [python, "-m", "benchmarks.lpm_campaign", "--out", str(out), "--families", name,
                        "--scale", scale],
            "skip_if": str(out / name / "model" / "card.json")})
    return {"schema": QUEUE_SCHEMA, "created_at": _now(), "order": ordered, "jobs": jobs,
            "roadmap": roadmap_items()}


def roadmap_items() -> list[dict[str, Any]]:
    """As 68 famílias do roadmap, na ordem em que a fila as vai pegar — **depois** do que já está planejado.

    Elas entram no documento como trabalho, não como comando: o que falta em cada uma não é rodar o que existe (a
    receita atual treinaria sobre a fórmula, que é o erro que a revisão corrigiu), é converter o campo para o solver
    principal ou criar a família. Por isso cada item carrega o estado real e o que o destrava, e o runner os ignora
    — eles não são ``jobs``, são a fila de trabalho que a campanha alimenta quando a conversão acontece.
    """
    from pinneapple_neural.lpm_fidelity import VERDICTS
    from pinneapple_neural.lpm_roadmap import FAMILIES

    items = []
    for name, entry in FAMILIES.items():
        ours = entry["ours"]
        if not ours:
            state, why = "criar", f"a família não existe no catálogo: criar com {entry['main']}"
        elif ours not in VERDICTS:
            state, why = "criar", f"{ours} está no roadmap mas não no catálogo: conferir o mapeamento"
        elif VERDICTS[ours][0] in ("solver", "campanha", "validação"):
            state, why = "pronta", f"o campo de {ours} já vem de {entry['main']}"
        else:
            state, why = "converter", f"{ours} responde por {VERDICTS[ours][0]}; o campo tem de vir de {entry['main']}"
        items.append({"id": f"roadmap-{name}", "title": f"{name}: {entry['main']}", "kind": "roadmap",
                      "family": ours or "", "state": state, "why": why, "phase": entry["phase"],
                      "priority": entry["priority"], "cost": entry["cost"], "complexity": entry["complexity"]})
    rank = {"P0": 0, "P1": 1, "P2": 2}
    return sorted(items, key=lambda item: (item["phase"], rank.get(item["priority"], 9)))


def merge(planned: dict[str, Any], existing: dict[str, Any] | None) -> dict[str, Any]:
    """The planned jobs on top of the queue as it is, never resetting a job that already ran.

    A job is identified by its id, so a plan run over a campaign in progress keeps every ``done``, every ``failed``
    with its detail, and every job a person appended by hand. The planned jobs are written first, which is what makes
    the plan's order the run's order.
    """
    document = existing or {"schema": QUEUE_SCHEMA, "jobs": []}
    known = {job.get("id"): job for job in document.get("jobs", [])}
    ordered, seen = [], set()
    for job in planned["jobs"]:
        ordered.append(known.get(job["id"], job))
        seen.add(job["id"])
    ordered.extend(job for job in document.get("jobs", []) if job.get("id") not in seen)
    document.update({"schema": QUEUE_SCHEMA, "jobs": ordered, "updated_at": _now(),
                     "roadmap": planned.get("roadmap", document.get("roadmap", []))})
    return document


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the campaign's queued jobs one at a time")
    parser.add_argument("--out", type=Path, default=Path.home() / "lpm-campaign", help="the campaign directory")
    parser.add_argument("--queue", type=Path, default=None, help="the queue file (default: <out>/queue/queue.json)")
    parser.add_argument("--idle", type=float, default=60.0, metavar="SECONDS",
                        help="how often to look again while a campaign holds the lock")
    parser.add_argument("--plan", action="store_true",
                        help="write the queue from the recipes, validation first, and exit")
    parser.add_argument("--families", type=str, default=None,
                        help="with --plan: comma-separated families, or omit for every recipe")
    parser.add_argument("--scale", choices=("smoke", "full"), default="full", help="with --plan: which recipe to queue")
    parser.add_argument("--no-validation", action="store_true",
                        help="with --plan: leave the outside corpus (SHIFT-Wing) out")
    parser.add_argument("--all-recipes", action="store_true",
                        help="with --plan: queue every recipe, not only the families that match a Luminary case")
    parser.add_argument("--status", action="store_true", help="print the queue and exit")
    parser.add_argument("--no-report", action="store_true", help="do not rebuild the report after each job")
    parser.add_argument("--detach", type=Path, metavar="LOG", help="run in its own session, so it outlives the shell")
    args = parser.parse_args(argv)

    out = args.out.expanduser().resolve()
    queue_path = (args.queue or out / "queue" / "queue.json").expanduser()
    if args.plan:
        families = [n.strip() for n in args.families.split(",") if n.strip()] if args.families else None
        planned = plan(out, families=families, scale=args.scale, validation=not args.no_validation,
                       surrogates_only=not args.all_recipes)
        existing = None
        if queue_path.is_file():
            try:
                existing = load(queue_path)
            except (OSError, ValueError):
                existing = None
        document = merge(planned, existing)
        save(queue_path, document)
        states = {job.get("id"): job.get("status", "pending") for job in document["jobs"]}
        for job in planned["jobs"]:
            print(f"  {states.get(job['id'], 'pending'):8s} {job['id']}")
        print(f"{queue_path}: {len(document['jobs'])} trabalhos na fila ({len(planned['jobs'])} planejados)")
        items = document.get("roadmap", [])
        if items:
            contagem: dict[str, int] = {}
            for item in items:
                contagem[item["state"]] = contagem.get(item["state"], 0) + 1
            print(f"roadmap anexado: {len(items)} famílias — " + ", ".join(f"{k} {v}" for k, v in sorted(contagem.items())))
            for item in items[:5]:
                print(f"  {item['priority']} {item['title'][:58]:58s} {item['state']:10s} {item['why'][:60]}")
        return 0
    if args.status:
        document = load(queue_path)
        for job in document["jobs"]:
            print(f"{job.get('status', 'pending'):9s} {job['id']:24s} {job.get('title', '')}"
                  f"{('  — ' + job['detail']) if job.get('detail') else ''}")
        return 0
    if args.detach:
        _daemon.detach("benchmarks.lpm_queue", args.detach.expanduser(), marker="LPM_QUEUE_DETACHED")
        return 0
    # flushed, because the detached copy's stdout is a file: a buffered queue log is a queue nobody can see
    return run_queue(out, queue_path, idle_s=args.idle, report=not args.no_report,
                     echo=lambda message: print(message, flush=True))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
