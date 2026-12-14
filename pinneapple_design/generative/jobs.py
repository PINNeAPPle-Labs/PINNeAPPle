"""The generative CAD queue: a part costs a model call and tens of seconds of kernel, so it is a job, not a request.

The same shape as ``pinneapple_neural.lpm_jobs`` and for the same reason: serving a generation inside an HTTP request
is turning a proxy timeout into an engineering failure. The request **enqueues** the requirements and answers with
the identifier; a worker (`python -m pinneapple_design.generative.jobs`) generates; whoever asked reads the state.

The state is the filesystem, one directory per job:

    job.json      what was asked, what it cost, and the reason when it failed
    result.json   the GenerationResult as a dict: the specification, the measurements, the gate, every attempt
    out/          the artifacts the generation wrote: STEP, STL, spec.json, measurements.json, report.json
    log.txt       what the worker said

That is what lets the worker be another process, killed and restarted without losing the jobs already queued, and
what makes ``ls`` an administration command for the queue. A job that fails is **not** retried silently: it stays
``failed`` with its reason, and asking again is a decision of whoever asked.

    python -m pinneapple_design.generative.jobs --enqueue "a pipe 200 mm long, 60 mm OD, 50 mm ID" --variants 4
    python -m pinneapple_design.generative.jobs            # the worker: one job at a time until the queue is empty
    python -m pinneapple_design.generative.jobs --list      # what is queued, without generating anything
"""
from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

__all__ = ["JOBS_SCHEMA", "jobs_root", "enqueue", "enqueue_variants", "claim", "run_one", "drain", "status",
           "listing", "artifact_path", "artifact_files", "main"]

JOBS_SCHEMA = "pinneapple.cad.jobs/1"

#: quantos trabalhos um trabalhador resolve antes de sair (``0`` = até a fila esvaziar)
DEFAULT_LIMIT = 0

#: o modelo que o trabalhador usa quando o trabalho não diz outro; o endpoint vem do ambiente do trabalhador
DEFAULT_PROVIDER = "anthropic"


def jobs_root(path: str | Path | None = None) -> Path:
    """Onde a fila mora: ``$PINNEAPPLE_CAD_JOBS``, o argumento, ou o cache do usuário."""
    if path is not None:
        return Path(path)
    return Path(os.environ.get("PINNEAPPLE_CAD_JOBS") or Path.home() / ".cache" / "pinneapple" / "cad-jobs")


def _write(path: Path, payload: dict[str, Any]) -> None:
    """Escreve o JSON de forma atômica: um trabalho pela metade não pode ser lido como trabalho inteiro."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def enqueue(requirements: str, *, variants: int = 0, seed: int = 0, formats: tuple[str, ...] = ("step", "stl"),
            provider: str = DEFAULT_PROVIDER, model: str | None = None, max_repair_attempts: int = 2,
            root: str | Path | None = None, note: str = "") -> dict[str, Any]:
    """Põe um pedido na fila e devolve o registro — recusando aqui o que já se sabe que vai falhar.

    O que é checado antes de entrar na fila é só o pedido, não a geração: o texto não pode ser vazio, ``variants``
    não pode ser negativo. Um pedido que o modelo não consegue atender só se descobre gerando, e por isso o trabalho
    falha com o motivo em vez de ser recusado aqui -- mas um pedido vazio gastaria a vez de quem esperou.
    """
    text = str(requirements or "").strip()
    if not text:
        raise ValueError("the requirements are empty: give the part in words")
    if variants < 0:
        raise ValueError(f"variants must be zero or more, got {variants}")
    formats = tuple(str(f).lower().lstrip(".") for f in formats)
    unknown = [f for f in formats if f not in ("step", "stl")]
    if unknown:
        raise ValueError(f"unsupported format(s) {unknown}; this kernel writes step and stl")

    directory = jobs_root(root)
    job_id = time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
    record = {"schema": JOBS_SCHEMA, "id": job_id, "requirements": text, "status": "queued",
              "variants": int(variants), "seed": int(seed), "formats": list(formats), "provider": provider,
              "model": model or "", "max_repair_attempts": int(max_repair_attempts),
              "created": time.time(), "note": note, "worker": "", "seconds": 0.0, "reason": ""}
    (directory / job_id).mkdir(parents=True, exist_ok=False)
    _write(directory / job_id / "job.json", record)
    return record


def enqueue_variants(source_job_id: str, variants: int, *, seed: int = 0, formats: tuple[str, ...] = ("step", "stl"),
                     root: str | Path | None = None, note: str = "") -> dict[str, Any]:
    """Enfileira a família de um trabalho **aprovado**: a especificação já existe, então não há chamada ao modelo.

    A especificação é copiada do ``result.json`` do trabalho de origem, e recusada se ele não aprovou nada -- variar
    um pedido que foi rejeitado seria variar uma peça que não passou no gate.
    """
    if variants < 1:
        raise ValueError(f"variants must be at least 1, got {variants}")
    source = status(source_job_id, root=root)
    if source is None:
        raise KeyError(f"no job {source_job_id!r} in this queue")
    if not (source.get("result") or {}).get("status") == "approved":
        raise ValueError(f"job {source_job_id!r} is {source.get('status')!r}: there is no approved specification "
                         f"to vary")
    result = _read(jobs_root(root) / source_job_id / "result.json")
    spec = result.get("spec")
    if not spec:
        raise ValueError(f"job {source_job_id!r} carries no specification in its result")

    directory = jobs_root(root)
    job_id = time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
    record = {"schema": JOBS_SCHEMA, "id": job_id, "requirements": "", "spec": spec, "status": "queued",
              "variants": int(variants), "seed": int(seed), "formats": list(formats),
              "provider": "", "model": "", "max_repair_attempts": 0, "source": source_job_id,
              "created": time.time(), "note": note, "worker": "", "seconds": 0.0, "reason": ""}
    (directory / job_id).mkdir(parents=True, exist_ok=False)
    _write(directory / job_id / "job.json", record)
    return record


def status(job_id: str, *, root: str | Path | None = None) -> dict[str, Any] | None:
    """O registro do trabalho, com o resultado e os artefatos quando eles já existem."""
    path = jobs_root(root) / job_id / "job.json"
    if not path.is_file():
        return None
    record = _read(path)
    result_path = path.parent / "result.json"
    if result_path.is_file():
        result = _read(result_path)
        record["result"] = {
            "status": result.get("status"),
            "validation": result.get("validation"),
            "measurements": result.get("measurements"),
            "components": list(result.get("components") or {}),
            "missing": result.get("missing"),
            "attempts": len(result.get("attempts") or []),
            "variants": [{"index": v.get("index"), "status": v.get("status"), "volume": v.get("volume")}
                         for v in (result.get("variants") or [])],
            "artifacts": result.get("artifacts") or {},
        }
    record["files"] = [p.name for p in artifact_files(job_id, root=root)]
    return record


def listing(*, root: str | Path | None = None, limit: int = 50) -> list[dict[str, Any]]:
    """Os trabalhos, do mais novo para o mais velho, com o estado que está no disco."""
    directory = jobs_root(root)
    if not directory.is_dir():
        return []
    entries = []
    for path in sorted((p for p in directory.iterdir() if (p / "job.json").is_file()), reverse=True)[:limit]:
        record = status(path.name, root=directory)
        if record:
            entries.append(record)
    return entries


def claim(*, root: str | Path | None = None, worker: str = "") -> Path | None:
    """Pega o trabalho mais antigo da fila, com ``O_CREAT|O_EXCL`` no marcador: dois trabalhadores não pegam o mesmo."""
    directory = jobs_root(root)
    if not directory.is_dir():
        return None
    for path in sorted(p for p in directory.iterdir() if (p / "job.json").is_file()):
        record = _read(path / "job.json")
        if record.get("status") != "queued" or (path / "result.json").is_file():
            continue
        try:
            handle = os.open(path / "running.marker", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        with os.fdopen(handle, "w", encoding="utf-8") as marker:
            marker.write(f"{worker or os.getpid()} {time.time():.0f}\n")
        record.update({"status": "running", "worker": worker or str(os.getpid()), "started": time.time()})
        _write(path / "job.json", record)
        return path
    return None


def run_one(path: str | Path) -> dict[str, Any]:
    """Resolve **um** trabalho: gera a peça, grava o resultado, e registra o motivo quando falha.

    Um trabalho com ``spec`` é da família de um trabalho anterior: ele reconstrói e varia uma especificação que já
    foi aprovada, sem chamar o modelo.
    """
    from .engine import generate_part, generate_variants
    from .ir import GeometrySpec

    path = Path(path)
    record = _read(path / "job.json")
    started = time.monotonic()
    try:
        if record.get("spec"):
            result = generate_variants(GeometrySpec.from_dict(record["spec"]),
                                       int(record.get("variants") or 1),
                                       seed=int(record.get("seed") or 0),
                                       formats=tuple(record.get("formats") or ("step", "stl")),
                                       out_dir=path / "out")
            record["model"] = "none (the specification was approved by the source job)"
            _write(path / "job.json", record)
        else:
            result = generate_part(record["requirements"],
                                   provider=record.get("provider") or DEFAULT_PROVIDER,
                                   model=record.get("model") or None,
                                   variants=int(record.get("variants") or 0),
                                   seed=int(record.get("seed") or 0),
                                   formats=tuple(record.get("formats") or ("step", "stl")),
                                   max_repair_attempts=int(record.get("max_repair_attempts", 2)),
                                   out_dir=path / "out")
    except Exception as exc:  # noqa: BLE001 - o motivo é o produto, não o traceback
        record.update({"status": "failed", "finished": time.time(), "seconds": round(time.monotonic() - started, 2),
                       "reason": f"{type(exc).__name__}: {exc}"})
        _write(path / "job.json", record)
        (path / "log.txt").write_text(f"{record['reason']}\n", encoding="utf-8")
        return record
    payload = result.to_dict()
    _write(path / "result.json", payload)
    record.update({"status": "done" if result.approved else "rejected", "finished": time.time(),
                   "seconds": round(time.monotonic() - started, 2),
                   "approved": bool(result.approved),
                   "reason": "" if result.approved else (result.attempts[-1].feedback if result.attempts else "")})
    _write(path / "job.json", record)
    (path / "log.txt").write_text(result.summary() + "\n", encoding="utf-8")
    return record


def drain(*, root: str | Path | None = None, limit: int = DEFAULT_LIMIT, worker: str = "") -> list[dict[str, Any]]:
    """Resolve os trabalhos da fila, um de cada vez, até ela esvaziar (ou até ``limit``)."""
    finished: list[dict[str, Any]] = []
    while limit <= 0 or len(finished) < limit:
        path = claim(root=root, worker=worker)
        if path is None:
            break
        finished.append(run_one(path))
    return finished


def artifact_files(job_id: str, *, root: str | Path | None = None) -> list[Path]:
    """Todo arquivo que o trabalho escreveu em ``out/``, em ordem -- o que o endpoint de artefatos serve."""
    directory = jobs_root(root) / job_id / "out"
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.rglob("*") if p.is_file())


def artifact_path(job_id: str, name: str, *, root: str | Path | None = None) -> Path | None:
    """Um artefato pelo nome. ``name`` é o caminho relativo dentro de ``out/``; sair dele é recusado.

    A recusa importa: ``name`` vem de uma requisição HTTP, e um caminho com ``..`` leria qualquer arquivo da máquina
    do trabalhador. O nome é resolvido e comparado com o diretório do trabalho, não filtrado por texto.
    """
    directory = (jobs_root(root) / job_id / "out").resolve()
    if not directory.is_dir():
        return None
    candidate = (directory / str(name)).resolve()
    if directory not in candidate.parents and candidate != directory:
        return None
    return candidate if candidate.is_file() else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="A fila do CAD generativo: enfileirar, listar e gerar um trabalho "
                                                 "por vez")
    parser.add_argument("--root", default=None, help="o diretório da fila (padrão: $PINNEAPPLE_CAD_JOBS)")
    parser.add_argument("--enqueue", default=None, metavar="REQUIREMENTS", help="põe um pedido na fila")
    parser.add_argument("--variants", type=int, default=0, help="quantas variantes gerar depois da peça aprovada")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default=None, help="o modelo que o trabalhador deve usar")
    parser.add_argument("--list", action="store_true", help="lista a fila sem gerar nada")
    parser.add_argument("--once", action="store_true", help="resolve um trabalho e sai")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="quantos trabalhos resolver antes de sair")
    args = parser.parse_args(argv)

    if args.enqueue:
        print(json.dumps(enqueue(args.enqueue, variants=args.variants, seed=args.seed, model=args.model,
                                 root=args.root), indent=1, ensure_ascii=False))
        return 0
    if args.list:
        print(json.dumps(listing(root=args.root), indent=1, ensure_ascii=False))
        return 0
    done = drain(root=args.root, limit=1 if args.once else args.limit)
    for record in done:
        print(f"{record['id']}  {record['status']:9s} {record['seconds']:8.1f}s  "
              f"{record.get('reason') or record.get('model') or ''}")
    return 0 if all(record["status"] in ("done", "rejected") for record in done) else 1


if __name__ == "__main__":
    raise SystemExit(main())
