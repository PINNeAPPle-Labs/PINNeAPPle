"""A fila do catálogo: um projeto que não cabe numa requisição vira um trabalho, e o trabalho tem estado em disco.

Uma chamada direta (``lpm_direct``) resolve um caso **dentro** da requisição, e por isso o orçamento dela é curto: a
cavidade de Ghia cabe em 20 s, o aerofólio RANS custa 100 s, e a aerodinâmica 3-D externa custa horas. Servir esses
casos dentro do HTTP é transformar um timeout de proxy em falha de engenharia. O caminho certo é outro, e é o que este
módulo entrega: a requisição **enfileira** o projeto e devolve o identificador; um trabalhador resolve; quem perguntou
consulta o estado.

O estado é o sistema de arquivos, não um banco: um diretório por trabalho, com ``job.json`` (o que foi pedido e o que
ele vai custar), ``result.json`` e ``field.npz`` (o que saiu) e ``log.txt`` (o que o solver disse). Isso não é
simplicidade por preguiça — é o que permite ao trabalhador ser um processo separado, morto e retomado sem perder o que
já tinha sido feito, e o que faz de ``ls`` um comando de administração de fila.

    python -m pinneapple_neural.lpm_jobs --enqueue pp_airfoil_cfd \\
        --design thickness_pct=12 --design camber_pct=2 --design camber_pos=0.4 \\
        --operating alpha_deg=4 --operating reynolds_million=4
    python -m pinneapple_neural.lpm_jobs            # o trabalhador: pega da fila até ela esvaziar
    python -m pinneapple_neural.lpm_jobs --list     # o que está na fila, sem resolver nada

Um trabalho que falha **não** é re-tentado em silêncio: ele fica ``failed`` com o motivo, e o pedido seguinte é uma
decisão de quem pediu. Uma fila que re-tenta sem dizer é uma fila que esconde um caso que não converge.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

__all__ = ["JOBS_SCHEMA", "jobs_root", "enqueue", "claim", "run_one", "drain", "status", "listing", "main"]

JOBS_SCHEMA = "pinneapple.lpm.jobs/1"

#: quantos trabalhos um trabalhador resolve antes de sair (``0`` = até a fila esvaziar)
DEFAULT_LIMIT = 0

#: o teto de parede de um trabalho. Não é o orçamento da requisição: aqui o caso caro é o ponto
DEFAULT_BUDGET_S = 6 * 3600.0


def jobs_root(path: str | Path | None = None) -> Path:
    """Onde a fila mora: ``$PINNEAPPLE_LPM_JOBS``, o argumento, ou o cache do usuário."""
    if path is not None:
        return Path(path)
    return Path(os.environ.get("PINNEAPPLE_LPM_JOBS") or Path.home() / ".cache" / "pinneapple" / "lpm-jobs")


def _write(path: Path, payload: dict[str, Any]) -> None:
    """Escreve o JSON de forma atômica: um trabalho pela metade não pode ser lido como trabalho inteiro."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def _estimate(family: str) -> float:
    """O custo por projeto que o catálogo declara para a rota que vai resolvê-lo, em segundos."""
    from .lpm_routes import routes

    costs = [route.seconds for route in routes(family) if route.available and route.seconds]
    return float(max(costs)) if costs else 0.0


def enqueue(family: str, design: dict[str, float] | None = None, operating: dict[str, float] | None = None,
            *, root: str | Path | None = None, note: str = "") -> dict[str, Any]:
    """Põe um projeto na fila e devolve o registro do trabalho — recusando antes o que a família não aceita.

    A recusa acontece aqui e não no trabalhador, porque chegar à frente da fila para descobrir que o parâmetro não
    existe é gastar a vez de quem esperou. O que é checado é o que o catálogo sabe sem resolver: a família existe, e
    o projeto está na faixa que ela declara (``describe`` traz as faixas e o ``validate`` da família é chamado).
    """
    from .lpm_direct import describe, expected_keys

    design = {str(k): float(v) for k, v in (design or {}).items()}
    operating = {str(k): float(v) for k, v in (operating or {}).items()}
    described = describe(family)                       # KeyError para família fora do catálogo
    keys = expected_keys(family)
    unknown = sorted(set(design) - set(keys["geometry"])) + sorted(set(operating) - set(keys["operating"]))
    if unknown:
        raise KeyError(f"{family} não recebe {', '.join(unknown)}; a geometria dela é "
                       f"[{', '.join(keys['geometry'])}] e a operação [{', '.join(keys['operating'])}]")
    ranges = {**described.get("geometry_params", {}), **described.get("operating_params", {}),
              **described.get("geometry_features", {})}
    for scope, values in (("geometria", design), ("operação", operating)):
        for key, value in values.items():
            bounds = ranges.get(key)
            if bounds and not min(bounds) <= value <= max(bounds):
                raise ValueError(f"{family}: {key} = {value:g} fora da faixa da família "
                                 f"[{min(bounds):g}, {max(bounds):g}] ({scope})")

    directory = jobs_root(root)
    job_id = time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
    record = {"schema": JOBS_SCHEMA, "id": job_id, "family": family, "design": design, "operating": operating,
              "status": "queued", "created": time.time(), "estimate_seconds": _estimate(family),
              "title": described.get("title") or family, "tier": described.get("tier"),
              "note": note, "worker": "", "result": {}, "seconds": 0.0, "reason": ""}
    (directory / job_id).mkdir(parents=True, exist_ok=False)
    _write(directory / job_id / "job.json", record)
    return record


def status(job_id: str, *, root: str | Path | None = None) -> dict[str, Any] | None:
    """O registro do trabalho, com o resumo do resultado quando ele já existe."""
    path = jobs_root(root) / job_id / "job.json"
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    result_path = path.parent / "result.json"
    if result_path.is_file():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        record["result"] = {key: result.get(key) for key in ("schema", "family", "route", "backend", "seconds",
                                                            "summary", "metrics", "integral", "trust", "n_points")}
        record["result"]["artifacts"] = result.get("artifacts", {})
    return record


def listing(*, root: str | Path | None = None, limit: int = 50) -> list[dict[str, Any]]:
    """Os trabalhos, do mais novo para o mais velho — com o estado que está no disco."""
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
    """Pega o trabalho mais antigo da fila para si, ou ``None`` se não há nada.

    O direito de resolver é um ``O_CREAT|O_EXCL`` em ``running.marker``: quem chega primeiro cria o arquivo e ganha;
    quem chega depois recebe ``FileExistsError`` e passa ao próximo. É o que impede dois trabalhadores de resolverem o
    mesmo caso — e, num diretório em rede, o que impede dois processos de gastarem duas vezes a mesma hora de solver.
    """
    directory = jobs_root(root)
    if not directory.is_dir():
        return None
    for path in sorted(p for p in directory.iterdir() if (p / "job.json").is_file()):
        record = json.loads((path / "job.json").read_text(encoding="utf-8"))
        if record.get("status") != "queued" or (path / "result.json").is_file():
            continue
        try:
            handle = os.open(path / "running.marker", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue                                   # outro trabalhador já pegou este
        with os.fdopen(handle, "w", encoding="utf-8") as marker:
            marker.write(f"{worker or os.getpid()} {time.time():.0f}\n")
        record.update({"status": "running", "worker": worker or str(os.getpid()), "started": time.time()})
        _write(path / "job.json", record)
        return path
    return None


def run_one(path: str | Path, *, budget_s: float = DEFAULT_BUDGET_S) -> dict[str, Any]:
    """Resolve **um** trabalho e grava o resultado: o que saiu, o que custou, e o motivo quando falha."""
    from .lpm_direct import run as direct_run

    path = Path(path)
    record = json.loads((path / "job.json").read_text(encoding="utf-8"))
    started = time.monotonic()
    try:
        result = direct_run(record["family"], record.get("design") or {}, record.get("operating") or {},
                            out=path, budget_s=budget_s)
    except Exception as exc:                      # noqa: BLE001 - o motivo é o produto, não o traceback
        record.update({"status": "failed", "finished": time.time(), "seconds": round(time.monotonic() - started, 2),
                       "reason": f"{type(exc).__name__}: {exc}"})
        _write(path / "job.json", record)
        (path / "log.txt").write_text(f"{record['reason']}\n", encoding="utf-8")
        return record
    _write(path / "result.json", result)
    record.update({"status": "done", "finished": time.time(), "seconds": round(time.monotonic() - started, 2),
                   "route": result.get("route"), "backend": result.get("backend")})
    _write(path / "job.json", record)
    return record


def drain(*, root: str | Path | None = None, limit: int = DEFAULT_LIMIT, budget_s: float = DEFAULT_BUDGET_S,
          worker: str = "") -> list[dict[str, Any]]:
    """Resolve os trabalhos da fila, um de cada vez, até ela esvaziar (ou até ``limit``)."""
    finished: list[dict[str, Any]] = []
    while limit <= 0 or len(finished) < limit:
        path = claim(root=root, worker=worker)
        if path is None:
            break
        finished.append(run_one(path, budget_s=budget_s))
    return finished


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="A fila do catálogo: enfileirar, listar e resolver um projeto por vez")
    parser.add_argument("--root", default=None, help="o diretório da fila (padrão: $PINNEAPPLE_LPM_JOBS)")
    parser.add_argument("--enqueue", default=None, metavar="FAMILY", help="põe um projeto na fila")
    parser.add_argument("--design", action="append", default=[], metavar="K=V", help="parâmetro de geometria")
    parser.add_argument("--operating", action="append", default=[], metavar="K=V", help="parâmetro de operação")
    parser.add_argument("--list", action="store_true", help="lista a fila sem resolver nada")
    parser.add_argument("--once", action="store_true", help="resolve um trabalho e sai")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="quantos trabalhos resolver antes de sair")
    parser.add_argument("--budget", type=float, default=DEFAULT_BUDGET_S, help="teto de parede por trabalho, em s")
    args = parser.parse_args(argv)

    def pairs(items: list[str]) -> dict[str, float]:
        out = {}
        for item in items:
            key, _, value = item.partition("=")
            out[key.strip()] = float(value)
        return out

    if args.enqueue:
        record = enqueue(args.enqueue, pairs(args.design), pairs(args.operating), root=args.root)
        print(json.dumps(record, indent=1, ensure_ascii=False))
        return 0
    if args.list:
        print(json.dumps(listing(root=args.root), indent=1, ensure_ascii=False))
        return 0
    limit = 1 if args.once else args.limit
    done = drain(root=args.root, limit=limit, budget_s=args.budget)
    for record in done:
        print(f"{record['id']}  {record['family']:20s} {record['status']:8s} {record['seconds']:8.1f}s  "
              f"{record.get('reason') or record.get('route') or ''}")
    return 0 if all(record["status"] == "done" for record in done) else 1


if __name__ == "__main__":
    raise SystemExit(main())
