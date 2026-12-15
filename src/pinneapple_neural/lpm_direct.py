"""Rodar a referência direto: o campo de **um** projeto, calculado na hora, sem modelo no meio.

Este é o caminho que não passa por surrogate. O cliente descreve o caso — a geometria e o ponto de operação — e o
campo sai da própria referência da família: uma fórmula avaliada no processo quando ela é fechada, um solver quando
ela é um solver (OpenFOAM, CalculiX, OPM Flow). Não há treino, não há erro de modelo, e o preço é o tempo: instantâneo
na calculadora, minutos no solver.

A interface é a mesma para as duas rotas de propósito. Quem chama não precisa saber se por trás existe uma equação
fechada ou um `simpleFoam`: pede `pp_cavity_ghia` com Re = 400 e recebe o campo, os números de engenharia, a
procedência e o custo medido. O que muda é o campo ``route`` do resultado e o tempo.

    python -m pinneapple_neural.lpm_direct --list
    python -m pinneapple_neural.lpm_direct --family pp_cavity_ghia \\
        --design '{"aspect": 1.0}' --operating '{"reynolds": 400}' --out /tmp/cavity
    python -m pinneapple_neural.lpm_direct --family pp_plate --design '{"hole_ratio": 0.2, "stress_mpa": 100}'

Um projeto fora da faixa da referência é recusado com o motivo que a família declara (:meth:`validate`), e um caso
que custaria mais que o orçamento (``--budget``, 120 s por padrão) é recusado **antes** de rodar, com o comando que o
executaria — a mesma regra do resto do repositório: recusar com a razão, nunca falhar dentro do processo.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["RESULT_SCHEMA", "run", "describe", "expected_keys"]

#: o esquema do que este módulo devolve, e que a API do Studio repassa sem traduzir
RESULT_SCHEMA = "pinneapple.lpm.direct/1"

#: quanto um caso pode custar antes de virar trabalho de fila. O padrão cobre o solver mais caro que já roda aqui
#: (a cavidade de Ghia, 6,1 s por caso) com folga, e recusa o resto antes de gastar o tempo
DEFAULT_BUDGET_S = 120.0


def _family(name: str) -> Any:
    from .lpm_families_3d import families_3d
    from .lpm_pipeline import families

    known = {**families(), **families_3d()}
    if name not in known:
        raise KeyError(f"unknown family {name!r}; known: {', '.join(sorted(known))}")
    return known[name]


def expected_keys(name: str) -> dict[str, list[str]]:
    """As chaves que o projeto desta família aceita: geometria, operação e descritores do corpo.

    Uma família de campanha não sorteia geometria — ela aponta para um caso publicado (``case``) — e a lista devolve
    exatamente o que a família espera, para a mensagem de erro dizer o que faltou em vez de "chave inválida".
    """
    family = _family(name)
    return {"geometry": sorted(family.geometry_params), "operating": sorted(family.operating_params),
            "features": sorted(family.geometry_features)}


def describe(name: str) -> dict[str, Any]:
    """O que a família é e o que ela espera receber, para o formulário do Studio se montar sozinho."""
    from .lpm_fidelity import VERDICTS
    from .lpm_routes import routes

    family = _family(name)
    keys = expected_keys(name)
    tier, real, cost, verdict = VERDICTS.get(name, ("", "", "", ""))
    return {"name": name, "title": family.title, "domain": family.domain, "dim": family.dim,
            "field_names": list(family.field_names), "field_units": list(family.field_units),
            "n_points": family.n_points, "tolerance": family.tolerance,
            "geometry_params": {k: list(v) for k, v in family.geometry_params.items()},
            "operating_params": {k: list(v) for k, v in family.operating_params.items()},
            "geometry_features": {k: list(v) for k, v in family.geometry_features.items()},
            "expected": keys, "tier": tier, "cost_label": cost, "verdict": verdict,
            "would_be_real_with": real,
            "licence": getattr(family.reference, "licence", ""),
            "reference": {"name": family.reference.name, "citation": family.reference.citation,
                          "assumptions": list(family.reference.assumptions),
                          "implements": family.reference.implements,
                          "provenance": family.reference.provenance},
            "routes": [route.as_dict() for route in routes(name)]}


def _fills(design: dict[str, float], family: Any, keys: dict[str, list[str]]) -> dict[str, float]:
    """O ``geometry`` do projeto com os descritores do corpo que a família espera ali, e nada inventado.

    A convenção do repositório é que ``geometry`` carrega tanto os parâmetros sorteados quanto os descritores que a
    nuvem de pontos não carrega (``geometry_features``), porque é deles que :meth:`conditioning` se alimenta. Quem
    chama informa um dicionário só; a separação é feita aqui.
    """
    geometry = dict(design or {})
    unknown = sorted(set(geometry) - set(keys["geometry"]) - set(keys["features"]))
    if unknown:
        raise KeyError(f"{family.name}: {unknown} não é parâmetro desta família; ela espera "
                       f"geometria {keys['geometry']} e descritores {keys['features']}")
    return geometry


def run(name: str, design: dict[str, float] | None = None, operating: dict[str, float] | None = None, *,
        out: str | Path | None = None, budget_s: float = DEFAULT_BUDGET_S) -> dict[str, Any]:
    """Roda a referência para um projeto e devolve o campo, os números de engenharia e a procedência.

    O custo é medido, não estimado: ``seconds`` é o tempo de parede desta chamada. Quando a família tem solver, é o
    solver que gastou esse tempo.
    """
    from .lpm_pipeline import DesignSpec
    from .lpm_routes import route_for

    family = _family(name)
    keys = expected_keys(name)
    geometry = _fills(design or {}, family, keys)
    operation = dict(operating or {})
    unknown = sorted(set(operation) - set(keys["operating"]))
    if unknown:
        raise KeyError(f"{name}: {unknown} não é ponto de operação desta família; ela espera {keys['operating']}")
    spec = DesignSpec(geometry=geometry, operating=operation, geometry_id=0,
                      label=f"{name}:direct", split="")

    reason = family.validate(spec)
    if reason:
        raise ValueError(f"{name}: o projeto está fora da faixa da referência ({reason})")

    # a rota diz o que vai acontecer — fórmula ou solver — e o orçamento é conferido antes de gastar o tempo
    route = route_for(name, "solver")
    if not route.available:
        route = route_for(name, "calculator")
    if route.seconds is not None and route.seconds > budget_s:
        raise TimeoutError(f"{name}: {route.kind} custa {route.seconds:.1f} s por projeto, acima do orçamento de "
                           f"{budget_s:.0f} s; rode como trabalho de fila "
                           f"(python -m benchmarks.lpm_campaign --families {name} ...)")

    started = time.perf_counter()
    points, normals = family.points_and_normals(spec)
    field = family.field(spec)
    seconds = time.perf_counter() - started

    points = np.asarray(points, dtype=np.float64)
    field = np.asarray(field, dtype=np.float64).reshape(len(points), len(family.field_names))
    metrics: dict[str, float] = {}
    for hook in ("engineering_metrics",):
        method = getattr(family, hook, None)
        if method is not None:
            try:
                metrics.update({k: float(v) for k, v in method(spec, points, field).items()})
            except Exception as exc:                      # noqa: BLE001 - um gancho opcional que falha não é o campo
                metrics[f"{hook}_error"] = float("nan")
                del exc
    integral = None
    method = getattr(family, "field_integral", None)
    if method is not None:
        try:
            value = method(spec, points, field)
            integral = float(value) if value is not None else None
        except Exception:                                 # noqa: BLE001 - idem
            integral = None

    summary = {f"{field_name}_{stat}": float(getattr(field[:, i], stat)())
               for i, field_name in enumerate(family.field_names) for stat in ("min", "mean", "max")}
    result: dict[str, Any] = {
        "schema": RESULT_SCHEMA, "family": name, "route": route.kind, "backend": route.backend,
        "design": {"geometry": geometry, "operating": operation, "label": spec.label},
        "n_points": int(len(points)), "seconds": round(seconds, 4),
        "field_names": list(family.field_names), "field_units": list(family.field_units),
        "summary": summary, "metrics": metrics, "integral": integral,
        "reference": {"name": family.reference.name, "implements": family.reference.implements,
                      "assumptions": list(family.reference.assumptions),
                      "provenance": family.reference.provenance, "licence": family.reference.licence},
        "trust": "computed_directly_from_the_reference" if route.available else "unavailable",
    }
    if out is not None:
        directory = Path(out).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
        np.savez_compressed(directory / "field.npz", points=points.astype(np.float32),
                            normals=np.asarray(normals, dtype=np.float32), field=field.astype(np.float32))
        result["artifacts"] = {"result": str(directory / "result.json"), "field": str(directory / "field.npz")}
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Roda a referência de um projeto direto, sem modelo no meio")
    parser.add_argument("--family", default=None)
    parser.add_argument("--design", default="{}", help="JSON do geometry: parâmetros e descritores do corpo")
    parser.add_argument("--operating", default="{}", help="JSON do ponto de operação")
    parser.add_argument("--out", default=None, help="diretório dos artefatos (result.json e field.npz)")
    parser.add_argument("--budget", type=float, default=DEFAULT_BUDGET_S, help="orçamento de parede por caso, em s")
    parser.add_argument("--list", action="store_true", help="as famílias que rodam direto, por classe")
    parser.add_argument("--describe", action="store_true", help="o que esta família espera receber")
    args = parser.parse_args(argv)

    if args.list:
        from .lpm_routes import catalogue

        data = catalogue()
        for name, entry in data["families"].items():
            routes = {r["kind"]: r for r in entry["routes"]}
            calculator = routes.get("calculator", {})
            solver = routes.get("solver", {})
            if calculator.get("available") or solver.get("available"):
                which = "calculadora" if calculator.get("available") else "solver"
                print(f"{name:22s} {which:12s} {solver.get('backend', '')}")
        return 0
    if not args.family:
        parser.error("--family é obrigatório (ou use --list)")
    if args.describe:
        json.dump(describe(args.family), sys.stdout, ensure_ascii=False, indent=1)
        return 0

    result = run(args.family, json.loads(args.design), json.loads(args.operating), out=args.out,
                 budget_s=args.budget)
    json.dump(result, sys.stdout, ensure_ascii=False, indent=1)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
