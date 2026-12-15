"""As rotas de cada espaço de projeto: calculadora, solver ou surrogate — e qual delas responde a pergunta do cliente.

O catálogo tem setenta espaços de projeto e três formas de responder a um caso, que não são a mesma coisa e
não servem ao mesmo cliente:

``calculator``
    avalia a referência **na hora**, para um projeto que o cliente descreve. É o que serve quando o campo cabe numa
    fórmula: o engenheiro informa a geometria e a condição, e recebe o campo exato daquele ponto, sem modelo e sem
    solver. Instantâneo, e é a resposta honesta para as famílias de forma fechada.
``solver``
    roda o **solver** para o projeto do cliente — OpenFOAM, CalculiX, OPM Flow — e devolve o campo que ele escreveu.
    É o que serve quando não há fórmula: minutos por caso, e a única resposta que não é uma aproximação do problema.
``surrogate``
    consulta o **modelo** treinado sobre o espaço de projeto inteiro. É o que serve quando o cliente quer explorar
    milhares de variantes em segundos — e o que só vale a pena quando a referência por trás custa minutos ou horas.

A regra que decide qual delas existe em cada família está em :mod:`benchmarks.lpm_fidelity`: **se o campo cabe numa
fórmula, não é caso de uso de surrogate** — o modelo aprenderia a fórmula, e a fórmula já está escrita. As famílias
de forma fechada ficam com a calculadora; as que hoje são fórmula reduzida de um fenômeno 2-D ou 3-D ganham um solver
planejado, e a rota ``solver`` delas nasce ``planned`` até a conversão acontecer.

Uma rota ``planned`` não é uma promessa de fachada: ela carrega o backend que a tornaria real, o custo por projeto e
o motivo de ainda não estar pronta. Quem lê o catálogo sabe exatamente o que existe hoje e o que falta.

    python -m pinneapple_neural.lpm_routes            # a tabela, por família
    python -m pinneapple_neural.lpm_routes --json     # o catálogo que a API do Studio serve
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from typing import Any, Literal

__all__ = ["Route", "CARD_SCHEMA", "routes", "catalogue", "route_for", "KINDS"]

CARD_SCHEMA = "pinneapple.lpm.routes/1"

#: as três rotas, na ordem em que o Studio as apresenta: a mais direta primeiro
KINDS: tuple[str, ...] = ("calculator", "solver", "surrogate")

#: o custo por projeto que o ``lpm_recipes`` mediu, quando ele mediu: é a fonte preferida para a coluna de custo
def _measured_seconds(name: str) -> float | None:
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent.parent / "benchmarks" / "lpm_recipes.json"
    try:
        recipes = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    value = recipes.get("field_seconds", {}).get(name)
    return float(value) if value is not None else None


@dataclass(frozen=True)
class Route:
    """Uma forma de responder a um projeto, com o que ela custa e se ela existe nesta máquina agora."""

    kind: Literal["calculator", "solver", "surrogate"]
    backend: str = ""
    available: bool = False
    #: ``ready`` quando a rota funciona hoje; ``planned`` quando é a conversão que falta, com o motivo
    status: Literal["ready", "planned"] = "ready"
    seconds: float | None = None
    why: str = ""
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "backend": self.backend, "available": self.available, "status": self.status,
                "seconds": self.seconds, "why": self.why, "note": self.note}


#: o backend que faria de cada família reduzida uma solução real, quando ele é externo ao processo. As que resolvem
#: no próprio processo (painéis, diferenças finitas) têm backend ``inprocess`` e a nota diz o que falta na física.
_BACKEND_OF: dict[str, str] = {
    "pp_channelbump": "openfoam", "pp_cavity_ghia": "openfoam", "pp_contact2d": "calculix",
    "pp_airfoil_cfd": "openfoam",
    "pp_airfoil": "openfoam", "pp_nozzle": "openfoam", "pp_nozzle3d": "openfoam", "pp_fin": "openfoam",
    "pp_coldplate": "openfoam", "pp_exchanger": "openfoam", "pp_freesurface": "openfoam", "pp_valve": "openfoam",
    "pp_pipeerosion": "openfoam", "pp_separator": "openfoam", "pp_reactor": "openfoam",
    "pp_datacenter": "openfoam", "pp_buildingwind": "openfoam", "pp_aorta": "openfoam", "pp_pump": "openfoam",
    "pp_compressor": "openfoam", "pp_turbine": "openfoam", "pp_marine": "openfoam", "pp_casting": "openfoam",
    "pp_welding": "openfoam", "pp_hotrolling": "openfoam", "pp_mill": "openfoam", "pp_granular": "openfoam",
    "pp_aircraft": "openfoam", "pp_wing3d": "openfoam", "pp_car": "openfoam",
    "pp_cantilever": "calculix", "pp_bracket": "calculix", "pp_bracket3d": "calculix", "pp_composite": "calculix",
    "pp_carcrash": "calculix", "pp_fatigue": "calculix", "pp_plate": "calculix", "pp_fracture": "calculix",
    "pp_chippackaging": "calculix", "pp_thermalstress": "calculix", "pp_billet": "calculix",
    "pp_motor": "elmer", "pp_eddycurrent": "elmer", "pp_capacitor": "elmer", "pp_antenna": "elmer",
    "pp_reservoir": "opm",
}


def _family(name: str) -> Any:
    from .lpm_families_3d import families_3d
    from .lpm_pipeline import families

    known = {**families(), **families_3d()}
    if name not in known:
        raise KeyError(f"unknown family {name!r}; known: {', '.join(sorted(known))}")
    return known[name]


def _data_ready(name: str, family: Any) -> tuple[bool, str]:
    """A referência desta família está em disco? Um corpus externo ausente não é uma rota disponível."""
    try:
        family.specs()
    except FileNotFoundError as exc:
        return False, str(exc)
    except Exception as exc:                      # noqa: BLE001 - uma referência que quebra é uma rota indisponível
        return False, f"{type(exc).__name__}: {exc}"
    return True, ""


def routes(name: str) -> tuple[Route, ...]:
    """As três rotas desta família, cada uma com a sua disponibilidade.

    A calculadora existe quando a referência é uma fórmula avaliada no processo — que é o caso de todas as famílias
    ``analytic``. O solver existe quando o backend está instalado e a família de fato o chama por projeto; as demais
    trazem a rota ``planned`` com o backend que a tornaria real. O surrogate existe sempre, e o que varia é se o
    dataset dele pode ser construído aqui.
    """
    from .lpm_fidelity import VERDICTS

    family = _family(name)
    tier, real, cost, verdict = VERDICTS.get(name, ("", "", "", ""))
    data_ready, why_data = _data_ready(name, family)
    seconds = _measured_seconds(name)

    out: list[Route] = []

    # -- calculadora: a fórmula avaliada agora ---------------------------------------------------------------
    reference = getattr(family, "reference", None)
    analytic = str(getattr(reference, "implements", "")).lower() == "analytic"
    if analytic:
        out.append(Route("calculator", backend="formula", available=data_ready,
                         why="" if data_ready else why_data, seconds=seconds or 0.0,
                         note="a referência é uma fórmula: o campo do projeto informado sai exato, na hora"))
    else:
        out.append(Route("calculator", backend="", available=False, status="planned",
                         why="a referência desta família não é uma fórmula: o campo vem de um solver",
                         note=real))

    # -- solver: o campo que um solver escreveria para o projeto do cliente ---------------------------------
    from .lpm_families_solver import calculix_available, openfoam_available

    live = {"openfoam": openfoam_available(), "calculix": calculix_available()}
    backend = _BACKEND_OF.get(name, "")
    if tier in ("solver",) and backend in live:
        ok = live[backend] and data_ready
        out.append(Route("solver", backend=backend, available=ok, seconds=seconds,
                         why="" if ok else (why_data or f"{backend} não está instalado nesta máquina"),
                         note="o solver roda um caso por projeto, aqui"))
    elif tier == "campanha":
        # o campo é de um solver: a rota existe e é pronta, o que não existe é um solver para rodar aqui — a campanha
        # já rodou. Para um projeto fora dela, a nota diz o que seria preciso.
        out.append(Route("solver", backend=("opm" if name == "pp_reservoir_opm" else "openfoam") + " (campanha)",
                         available=data_ready, seconds=seconds,
                         why="" if data_ready else why_data,
                         note="o campo vem de uma campanha publicada de solver, não de um caso rodado aqui"))
    elif tier == "validação":
        out.append(Route("solver", backend="luminary (corpus)", available=data_ready, seconds=seconds,
                         why="" if data_ready else why_data,
                         note="o campo é o do solver da Luminary: régua externa do pipeline, licença não comercial"))
    else:
        out.append(Route("solver", backend=backend or "inprocess", available=False, status="planned",
                         why=f"a rota ainda é a fórmula/redução: {verdict}" if verdict else "sem solver por projeto",
                         seconds=seconds, note=real))

    # -- surrogate: o modelo treinado no espaço de projeto --------------------------------------------------
    out.append(Route("surrogate", backend="lpm", available=data_ready, why="" if data_ready else why_data,
                     note=("o campo é de um corpus de validação (licença não comercial): serve de régua, não de produto"
                           if tier == "validação" else f"treinado sobre {family.n_points} pontos por projeto")))

    return tuple(out)


def route_for(name: str, kind: str) -> Route:
    """A rota ``kind`` desta família, ou ``KeyError`` com as que existem."""
    for route in routes(name):
        if route.kind == kind:
            return route
    raise KeyError(f"{name}: no route {kind!r}; it has {[r.kind for r in routes(name)]}")


def catalogue() -> dict[str, Any]:
    """O catálogo inteiro, pronto para a API: por família, a classe de fidelidade e as três rotas."""
    from .lpm_fidelity import TIERS, VERDICTS

    families: dict[str, dict[str, Any]] = {}
    for name in sorted(VERDICTS):
        family = _family(name)
        tier, real, cost, verdict = VERDICTS[name]
        families[name] = {
            "name": name, "title": family.title, "domain": family.domain, "dim": family.dim,
            "tier": tier, "tier_title": TIERS.get(tier, {}).get("title", ""), "verdict": verdict,
            "would_be_real_with": real, "cost_label": cost,
            "n_points": family.n_points, "tolerance": family.tolerance,
            "licence": getattr(family.reference, "licence", ""),
            "routes": [route.as_dict() for route in routes(name)],
        }
    counts: dict[str, int] = {}
    for entry in families.values():
        counts[entry["tier"]] = counts.get(entry["tier"], 0) + 1
    ready = sum(1 for entry in families.values() if any(r["kind"] == "solver" and r["available"]
                                                       for r in entry["routes"]))
    return {"schema": CARD_SCHEMA, "n_families": len(families), "tiers": counts,
            "families_with_live_solver": ready, "families": families}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="As rotas de cada espaço de projeto: calculadora, solver, surrogate")
    parser.add_argument("--json", action="store_true", help="imprime o catálogo inteiro em JSON")
    parser.add_argument("--family", default=None, help="uma família, em detalhe")
    args = parser.parse_args(argv)

    if args.json:
        json.dump(catalogue(), sys.stdout, ensure_ascii=False, indent=1)
        return 0
    if args.family:
        for route in routes(args.family):
            state = "pronta" if route.available else ("planejada" if route.status == "planned" else "indisponível")
            cost = f"{route.seconds:.2f} s" if route.seconds is not None and route.seconds else "—"
            print(f"{route.kind:11s} {state:12s} backend={route.backend or '—':9s} custo={cost:>10s}  {route.note}")
            if route.why:
                print(f"            porque: {route.why[:160]}")
        return 0

    data = catalogue()
    print(f"{data['n_families']} famílias · {data['families_with_live_solver']} com o campo vindo de um solver")
    for tier, count in sorted(data["tiers"].items(), key=lambda kv: -kv[1]):
        print(f"  {tier:10s} {count}")
    print()
    print(f"{'família':22s} {'calculadora':12s} {'solver':16s} {'surrogate':10s} backend")
    def state(entry: dict[str, Any], kind: str) -> str:
        route = next((r for r in entry["routes"] if r["kind"] == kind), None)
        if route is None:
            return "—"
        return "pronta" if route["available"] else ("planejada" if route["status"] == "planned" else "sem dado")

    for name, entry in data["families"].items():
        by_kind = {r["kind"]: r for r in entry["routes"]}
        solver = by_kind.get("solver", {})
        print(f"{name:22s} {state(entry, 'calculator'):12s} {state(entry, 'solver'):16s} {state(entry, 'surrogate'):10s} "
              f"{solver.get('backend', '—')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
