"""A execução da cadeia: geometria → malha → configuração → solver → extração → armazenamento, sem babysitter.

Uma campanha de física computacional falha de três maneiras, e nenhuma delas é "o solver está errado":

* **o caso certo roda duas vezes.** O mesmo corpo pedido por dois caminhos, a mesma malha gerada de novo depois de um
  cancelamento. O identificador de conteúdo (:func:`job_id`) resolve isso por construção: dois pedidos do mesmo caso
  são o mesmo número, e o armazenamento recusa o segundo;
* **o caso errado derruba a campanha.** Um solver que estoura a memória, um arquivo corrompido, um laço infinito numa
  geometria degenerada. Cada simulação roda num **processo filho** com o seu próprio log: o filho pode morrer de
  qualquer jeito, e a campanha continua;
* **a máquina reinicia às 3 da manhã.** Cada caso concluído é escrito em disco na hora (``state.json`` e
  ``results/<id>/result.json``), e a próxima execução retoma do primeiro que falta — com timeout, número de tentativas
  e o motivo de cada falha preservados.

O que fica em disco, e por quê:

``state.json``
    o estado de cada caso: ``pending``, ``running``, ``done``, ``failed``, ``timeout`` ou ``cancelled``, com as
    tentativas e o tempo de cada uma. Escrito atomicamente, porque um leitor (o painel, um humano) nunca pode ver metade;
``results/<id>/result.json``
    o que o caso produziu e o que custou — é o que a etapa de extração lê;
``logs/<id>.log``
    o que o filho imprimiu, inclusive o traceback quando ele levantou;
``meshes/<mesh_id>.msh``
    a malha, identificada por conteúdo: dois casos que compartilham geometria e ``h`` compartilham a malha, e a segunda
    geração não acontece.

``python -m pinneapple_neural.lpm_case.runner --selftest`` roda uma campanha de mentira com quatro casos (um bom, um
lento, um que falha e um que **mata o próprio processo**) para provar na máquina que o isolamento, o timeout e a
retomada funcionam antes de confiar neles numa campanha de trinta horas.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["RUNNER_SCHEMA", "STATUSES", "Campaign", "CaseStore", "Job", "job_id", "mesh_for", "run_case"]

RUNNER_SCHEMA = "pinneapple.lpm.case-runner/1"

#: os estados de um caso. ``timeout`` e ``cancelled`` não são ``failed``: um diz que o caso demorou mais que o
#: permitido, o outro que **alguém** parou a campanha — e confundir os dois faz um cancelamento parecer defeito
STATUSES = ("pending", "running", "done", "failed", "timeout", "cancelled", "skipped")


def job_id(payload: Any) -> str:
    """O identificador de conteúdo de um trabalho: o mesmo pedido, o mesmo número, em qualquer máquina."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


@dataclass(frozen=True)
class Job:
    """Um caso a resolver: o alvo (``task``), o que ele recebe e o identificador de conteúdo."""

    task: str
    payload: dict[str, Any] = field(default_factory=dict)
    key: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        if not self.key:
            object.__setattr__(self, "key", job_id({"task": self.task, "payload": self.payload}))

    def as_dict(self) -> dict[str, Any]:
        return {"task": self.task, "payload": self.payload, "id": self.key, "note": self.note}


class CaseStore:
    """O armazenamento da campanha: um diretório por caso, com estado atômico e o índice de duplicatas."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "results").mkdir(exist_ok=True)
        (self.root / "logs").mkdir(exist_ok=True)
        (self.root / "meshes").mkdir(exist_ok=True)
        self._lock = threading.Lock()
        self.state: dict[str, dict[str, Any]] = self._read_state()

    # ------------------------------------------------------------------------------------------ estado
    @property
    def state_path(self) -> Path:
        return self.root / "state.json"

    def _read_state(self) -> dict[str, dict[str, Any]]:
        if self.state_path.is_file():
            try:
                return dict(json.loads(self.state_path.read_text(encoding="utf-8")).get("cases") or {})
            except (OSError, ValueError):
                return {}
        return {}

    def flush(self) -> Path:
        """Grava o estado inteiro de forma atômica: ``tmp`` + ``replace``, que não deixa arquivo pela metade."""
        with self._lock:
            payload = {"schema": RUNNER_SCHEMA, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                       "cases": self.state}
            temporary = self.state_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(payload, indent=1), encoding="utf-8")
            os.replace(temporary, self.state_path)
        return self.state_path

    def status(self, key: str) -> str:
        return str((self.state.get(key) or {}).get("status") or "pending")

    def record(self, key: str, **fields: Any) -> None:
        with self._lock:
            entry = self.state.setdefault(key, {})
            entry.update(fields)
        self.flush()

    def result(self, key: str) -> dict[str, Any] | None:
        path = self.root / "results" / key / "result.json"
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def log_path(self, key: str) -> Path:
        return self.root / "logs" / f"{key}.log"

    def workdir(self, key: str) -> Path:
        path = self.root / "results" / key
        path.mkdir(parents=True, exist_ok=True)
        return path

    def mesh_path(self, mesh_key: str) -> Path:
        return self.root / "meshes" / f"{mesh_key}.npz"


# ------------------------------------------------------------------------------------------------ a campanha
class Campaign:
    """Roda uma lista de casos com isolamento, cache, paralelismo local, timeout, retry, cancelamento e retomada.

    ``workers`` processos filhos ao mesmo tempo, e cada um resolve um caso: não é paralelismo de threads porque o que
    se paraleliza é um solver, e o solver é um processo que pode gastar toda a memória da máquina — em thread, um
    vazamento derruba a campanha inteira; num filho, derruba o filho.
    """

    def __init__(self, root: str | Path, *, workers: int = 1, timeout_s: float | None = 3600.0, retries: int = 0,
                 retry_delay_s: float = 1.0, python: str | None = None, env: dict[str, str] | None = None) -> None:
        self.store = CaseStore(root)
        self.workers = max(1, int(workers))
        self.timeout_s = timeout_s
        self.retries = max(0, int(retries))
        self.retry_delay_s = max(0.0, float(retry_delay_s))
        self.python = python or sys.executable
        self.env = dict(env or {})

    # -------------------------------------------------------------------------------------------- a API
    def run(self, jobs: Sequence[Job], *, resume: bool = True,
            cancel: CancelToken | None = None) -> dict[str, Any]:
        """Resolve os casos e devolve o resumo — inclusive o que foi pulado por já estar feito e por duplicata."""
        started = time.monotonic()
        cancel = cancel or CancelToken(self.store.root / "CANCEL")
        unique: dict[str, Job] = {}
        duplicates = 0
        for job in jobs:
            if job.key in unique:
                duplicates += 1
                continue
            unique[job.key] = job
        skipped = 0
        queue: list[Job] = []
        for job in unique.values():
            key = job.key
            if resume and self.store.status(key) == "done" and self.store.result(key) is not None:
                skipped += 1
                continue
            queue.append(job)
        outcomes: dict[str, dict[str, Any]] = {}
        lock = threading.Lock()

        def work(job: Job) -> None:
            outcome = self.resolve(job, cancel=cancel)
            with lock:
                outcomes[job.key] = outcome

        threads = []
        remaining = list(queue)
        while remaining:
            batch = remaining[: self.workers]
            remaining = remaining[self.workers:]
            threads = [threading.Thread(target=work, args=(job,), daemon=True) for job in batch]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            if cancel.triggered:
                for job in remaining:                       # o que ainda não começou não começa
                    self.store.record(job.key, status="cancelled", reason="cancelado antes de começar")
                    outcomes[job.key] = {"id": job.key, "status": "cancelled", "seconds": 0.0, "attempts": 0}
                remaining = []
        summary = self._summary(outcomes, duplicates=duplicates, skipped=skipped,
                                seconds=round(time.monotonic() - started, 2))
        (self.store.root / "campaign.json").write_text(
            json.dumps({**summary, "schema": RUNNER_SCHEMA, "workers": self.workers, "timeout_s": self.timeout_s,
                        "retries": self.retries}, indent=1), encoding="utf-8")
        return summary

    def resolve(self, job: Job, *, cancel: CancelToken | None = None) -> dict[str, Any]:
        """Um caso: até ``retries + 1`` tentativas, cada uma num processo filho com o seu log e o seu prazo."""
        cancel = cancel or CancelToken(self.store.root / "CANCEL")
        key = job.key
        attempts = 0
        total = 0.0
        last: dict[str, Any] = {}
        while attempts <= self.retries:
            attempts += 1
            if cancel.triggered:
                outcome = {"id": key, "status": "cancelled", "seconds": round(total, 3), "attempts": attempts}
                self.store.record(key, status="cancelled", seconds=round(total, 3), attempts=attempts)
                return outcome
            started = time.monotonic()
            self.store.record(key, status="running", attempts=attempts, started_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
            outcome = self._attempt(job, attempts, cancel)
            total += time.monotonic() - started
            outcome["seconds"] = round(total, 3)
            outcome["attempts"] = attempts
            outcome["id"] = key
            last = outcome
            if outcome["status"] == "done":
                self.store.record(key, status="done", seconds=round(total, 3), attempts=attempts,
                                  result=outcome.get("result_path", ""))
                return outcome
            if outcome["status"] == "cancelled":
                self.store.record(key, status="cancelled", seconds=round(total, 3), attempts=attempts)
                return outcome
            if attempts <= self.retries:
                time.sleep(self.retry_delay_s)
        self.store.record(key, status=last.get("status", "failed"), seconds=round(total, 3), attempts=attempts,
                          reason=last.get("error", ""))
        return last

    def _attempt(self, job: Job, attempt: int, cancel: CancelToken) -> dict[str, Any]:
        """Uma tentativa: escreve a especificação, sobe o filho, espera com prazo e lê o resultado."""
        workdir = self.store.workdir(job.key)
        spec_path = workdir / "spec.json"
        result_path = workdir / "result.json"
        result_path.unlink(missing_ok=True)
        spec = {"id": job.key, "task": job.task, "payload": job.payload, "attempt": attempt,
                "result": str(result_path), "sys_path": list(sys.path), "note": job.note}
        spec_path.write_text(json.dumps(spec, default=str), encoding="utf-8")
        log_path = self.store.log_path(job.key)
        env = {**os.environ, **self.env, "PYTHONUNBUFFERED": "1"}
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(f"\n=== attempt {attempt} at {time.strftime('%Y-%m-%dT%H:%M:%S')} ===\n")
            log.flush()
            process = subprocess.Popen([self.python, str(Path(__file__).resolve()), "--work", str(spec_path)],
                                       stdout=log, stderr=subprocess.STDOUT, env=env,
                                       cwd=str(Path(__file__).resolve().parents[2]))
            deadline = None if self.timeout_s is None else time.monotonic() + float(self.timeout_s)
            status = "done"
            while process.poll() is None:
                if cancel.triggered:
                    _kill(process)
                    return {"status": "cancelled", "error": "cancelado durante a execução"}
                if deadline is not None and time.monotonic() > deadline:
                    _kill(process)
                    status = "timeout"
                    break
                time.sleep(0.05)
            code = process.wait()
            if status == "timeout":
                return {"status": "timeout", "error": f"passou de {self.timeout_s:g} s"}
            if code != 0:
                tail = _tail(log_path)
                return {"status": "failed", "error": f"o filho saiu com código {code}", "log_tail": tail}
        if not result_path.is_file():
            return {"status": "failed", "error": "o filho saiu sem escrever result.json"}
        return json.loads(result_path.read_text(encoding="utf-8"))

    def _summary(self, outcomes: dict[str, dict[str, Any]], *, duplicates: int, skipped: int,
                 seconds: float) -> dict[str, Any]:
        counts: dict[str, int] = {status: 0 for status in STATUSES}
        for outcome in outcomes.values():
            counts[str(outcome.get("status", "failed"))] = counts.get(str(outcome.get("status")), 0) + 1
        return {"schema": RUNNER_SCHEMA, "cases": len(outcomes) + skipped, "ran": len(outcomes),
                "skipped_done": skipped, "duplicates": duplicates, "counts": counts, "seconds": seconds,
                "outcomes": {k: {"status": v.get("status"), "seconds": v.get("seconds"),
                                 "attempts": v.get("attempts"), "error": v.get("error")}
                             for k, v in outcomes.items()}}


class CancelToken:
    """O cancelamento: um evento em memória ou um arquivo no diretório da campanha, que sobrevive ao shell.

    O arquivo é o que permite parar uma campanha de outra sessão (ou de outro terminal) sem caçar o ``pid``: existe
    ``CANCEL`` no diretório, a campanha para entre casos e mata o filho em execução. É também o que faz um teste de
    interrupção deliberada ser possível sem sinais.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._event = threading.Event()

    @property
    def triggered(self) -> bool:
        return self._event.is_set() or (self.path is not None and self.path.is_file())

    def cancel(self) -> None:
        self._event.set()
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(f"{time.time():.0f}\n", encoding="utf-8")

    def clear(self) -> None:
        self._event.clear()
        if self.path is not None:
            self.path.unlink(missing_ok=True)


def _kill(process: subprocess.Popen) -> None:
    """Termina o filho: SIGTERM, um instante para ele arrumar a casa, e SIGKILL se ele não sair."""
    if process.poll() is not None:
        return
    try:
        process.terminate()
        process.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=3.0)
    except OSError:                                            # pragma: no cover - corrida com o próprio fim
        pass


def _tail(path: Path, lines: int = 12) -> str:
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(content[-lines:])


# ---------------------------------------------------------------------------------------------- a malha cache
def mesh_for(store: CaseStore, case: Any, spec: Any | None = None) -> tuple[Path, dict[str, Any]]:
    """A malha do caso, gerada **uma vez** por conteúdo e guardada: dois casos com a mesma geometria e o mesmo ``h``
    compartilham a malha, e a segunda geração não acontece.

    ``.npz`` e não ``.msh``: o que a campanha consome é a nuvem de pontos, a conectividade e os nomes das fronteiras —
    e um ``.npz`` carrega os três sem leitor de formato e sem ambiguidade de ordem.
    """
    import numpy as np

    from . import meshing

    spec = spec or case.mesh
    key = job_id({"geometry": case.case_id(), "spec": spec.as_dict(), "kind": "mesh"})
    path = store.mesh_path(key)
    if path.is_file():
        data = np.load(path, allow_pickle=True)
        return path, {"mesh_id": key, "cached": True, "cells": int(data["points"].shape[0]),
                      "patches": list(data["patch_names"])}
    mesh = meshing.build(case, spec)
    blocks = [(block.type, np.asarray(block.conn, dtype=np.int64)) for block in mesh.blocks]
    patch_names = [name for name, _ in mesh.boundary_blocks]
    patch_conn = [np.asarray(block.conn, dtype=np.int64) for _, block in mesh.boundary_blocks]
    np.savez_compressed(path, points=np.asarray(mesh.points, float),
                        block_types=np.asarray([b[0] for b in blocks], dtype=object),
                        block_conn=np.asarray([b[1] for b in blocks], dtype=object),
                        patch_names=np.asarray(patch_names, dtype=object),
                        patch_conn=np.asarray(patch_conn, dtype=object))
    return path, {"mesh_id": key, "cached": False, "cells": int(mesh.n_cells), "patches": patch_names}


def run_case(case: Any, solver: str, *, root: str | Path, workers: int = 1, timeout_s: float | None = 3600.0,
             retries: int = 0, resume: bool = True, cancel: CancelToken | None = None,
             spec: Any | None = None) -> dict[str, Any]:
    """Um caso completo: a malha (cacheada), o solver (num filho isolado), a extração e o armazenamento.

    ``solver`` é ``"modulo:funcao"`` e a função recebe ``(payload, workdir)``, devolvendo um dicionário — é o contrato
    do escritor de caso de cada solver. O que este atalho acrescenta é o que fica entre as etapas: a malha é gerada
    antes (e cacheada por conteúdo), o resultado é gravado com o id do caso, e o resumo diz o que aconteceu.
    """
    campaign = Campaign(root, workers=workers, timeout_s=timeout_s, retries=retries)
    path, mesh_info = mesh_for(campaign.store, case, spec)
    payload = {"case": case.as_dict(), "mesh": str(path), "mesh_info": mesh_info}
    job = Job(task=solver, payload=payload, key=job_id({"case": case.case_id(), "solver": solver,
                                                        "mesh": mesh_info["mesh_id"]}),
              note=case.name)
    summary = campaign.run([job], resume=resume, cancel=cancel)
    summary["mesh"] = mesh_info
    return summary


# ------------------------------------------------------------------------------------------------ o processo filho
def _child_main(spec_path: str | Path) -> int:
    """O corpo do processo filho: importa a tarefa pelo nome, executa e escreve ``result.json``."""
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    for entry in reversed(spec.get("sys_path") or []):
        entry = entry or os.getcwd()                 # a entrada vazia do sys.path do pai é o diretório de trabalho
        if entry not in sys.path:
            sys.path.insert(0, entry)
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    result_path = Path(spec["result"])
    started = time.monotonic()
    try:
        function = _resolve(spec["task"])
        value = function(spec.get("payload") or {}, result_path.parent)
        payload = {"status": "done", "value": value, "seconds": round(time.monotonic() - started, 3),
                   "result_path": str(result_path)}
        result_path.write_text(json.dumps(payload, default=str), encoding="utf-8")
        return 0
    except Exception as exc:                                    # noqa: BLE001 - o motivo é o produto do trabalho
        payload = {"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                   "traceback": traceback.format_exc(), "seconds": round(time.monotonic() - started, 3)}
        result_path.write_text(json.dumps(payload, default=str), encoding="utf-8")
        print(f"[child] {payload['error']}", flush=True)
        traceback.print_exc()
        return 1


def _resolve(task: str) -> Callable[[dict[str, Any], Path], Any]:
    """Uma tarefa pelo nome: ``modulo:funcao`` importado, ou uma das tarefas de autoteste deste módulo."""
    if task in SELFTEST_TASKS:
        return SELFTEST_TASKS[task]
    module_name, _, function_name = task.partition(":")
    if not function_name:
        raise ValueError(f"a tarefa {task!r} não é 'modulo:funcao' nem uma tarefa de autoteste "
                         f"({', '.join(SELFTEST_TASKS)})")
    import importlib

    module = importlib.import_module(module_name)
    function = getattr(module, function_name, None)
    if not callable(function):
        raise AttributeError(f"{module_name} não tem a função {function_name!r}")
    return function


# ---------------------------------------------------------------------------------- tarefas de autoteste
def _task_ok(payload: dict[str, Any], workdir: Path) -> dict[str, Any]:
    """A tarefa que funciona: escreve um número e devolve o que fez — o controle de todo experimento de falha."""
    value = float(payload.get("value", 1.0)) * 2.0
    (workdir / "value.txt").write_text(f"{value}\n", encoding="utf-8")
    return {"value": value, "workdir": str(workdir)}


def _task_slow(payload: dict[str, Any], workdir: Path) -> dict[str, Any]:
    """A tarefa que demora: existe para o timeout ser medido, não suposto."""
    seconds = float(payload.get("seconds", 5.0))
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        time.sleep(0.05)
    return {"slept": seconds}


def _task_fail(payload: dict[str, Any], workdir: Path) -> dict[str, Any]:
    """A tarefa que levanta: o caso que falha tem de aparecer como falha, com o motivo, e não derrubar a campanha."""
    raise RuntimeError(payload.get("message", "falha deliberada do autoteste"))


def _task_flaky(payload: dict[str, Any], workdir: Path) -> dict[str, Any]:
    """A tarefa que falha ``fail_times`` vezes e depois funciona — o retry só se prova com ela."""
    marker = workdir / "attempts.txt"
    seen = int(marker.read_text(encoding="utf-8")) if marker.is_file() else 0
    marker.write_text(f"{seen + 1}\n", encoding="utf-8")
    if seen < int(payload.get("fail_times", 1)):
        raise RuntimeError(f"falha transitória {seen + 1}")
    return {"succeeded_on_attempt": seen + 1}


def _task_crash(payload: dict[str, Any], workdir: Path) -> dict[str, Any]:
    """A tarefa que mata o próprio processo, sem exceção e sem chance de limpeza: o isolamento é o que a contém."""
    del payload
    print("[child] matando o processo com os._exit", flush=True)
    os._exit(17)
    return {}                                                  # pragma: no cover - inalcançável de propósito


SELFTEST_TASKS: dict[str, Callable[[dict[str, Any], Path], Any]] = {
    "selftest:ok": _task_ok,
    "selftest:slow": _task_slow,
    "selftest:fail": _task_fail,
    "selftest:flaky": _task_flaky,
    "selftest:crash": _task_crash,
}


def selftest(root: str | Path, *, workers: int = 2, timeout_s: float = 2.0) -> dict[str, Any]:
    """Quatro casos que provam o que a campanha precisa: um bom, um lento, um que falha e um que mata o processo.

    Roda duas vezes: a segunda tem de pular o que já estava feito e **não** refazer nada. O veredito sai em
    ``{"isolation": ..., "timeout": ..., "failure": ..., "resume": ...}`` — se algum for falso, o ambiente não
    sustenta uma campanha longa, e é melhor descobrir em oito segundos do que na terceira noite.
    """
    campaign = Campaign(root, workers=workers, timeout_s=timeout_s, retries=0)
    jobs = [Job("selftest:ok", {"value": 21}, note="o caso que funciona"),
            Job("selftest:slow", {"seconds": 30}, note="o caso que estoura o prazo"),
            Job("selftest:fail", {"message": "deliberada"}, note="o caso que falha"),
            Job("selftest:crash", {}, note="o caso que mata o próprio processo")]
    first = campaign.run(jobs)
    second = campaign.run(jobs)
    outcomes = first["outcomes"]
    status = {job.key: outcomes.get(job.key, {}).get("status") for job in jobs}
    verdict = {
        "ok_case": status[jobs[0].key] == "done",
        "timeout": status[jobs[1].key] == "timeout",
        "failure": status[jobs[2].key] == "failed",
        "isolation": status[jobs[3].key] == "failed",
        "resume": second["skipped_done"] == 1,
        "campaign_survived": first["ran"] == len(jobs),
    }
    verdict["passed"] = all(verdict.values())
    return {"verdict": verdict, "first": first, "second": second}


# ------------------------------------------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="A execução da cadeia do caso: um processo filho por simulação")
    parser.add_argument("--work", type=Path, help="a especificação do caso (uso interno do processo filho)")
    parser.add_argument("--selftest", type=Path, metavar="ROOT",
                        help="roda os quatro casos de autoteste e imprime o veredito")
    parser.add_argument("--status", type=Path, metavar="ROOT", help="o estado dos casos de uma campanha")
    parser.add_argument("--cancel", type=Path, metavar="ROOT", help="cria o CANCEL e para a campanha")
    args = parser.parse_args(argv)
    if args.work:
        return _child_main(args.work)
    if args.selftest:
        verdict = selftest(args.selftest)
        print(json.dumps(verdict["verdict"], indent=1))
        return 0 if verdict["verdict"]["passed"] else 1
    if args.status:
        store = CaseStore(args.status)
        rows = [{"id": key, **entry} for key, entry in sorted(store.state.items())]
        print(json.dumps(rows, indent=1))
        return 0
    if args.cancel:
        CancelToken(Path(args.cancel) / "CANCEL").cancel()
        print(f"cancelamento pedido em {Path(args.cancel) / 'CANCEL'}")
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
