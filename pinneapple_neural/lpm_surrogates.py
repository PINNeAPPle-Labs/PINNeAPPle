"""Quais famílias nossas são o mesmo caso de uso dos modelos da a commercial physics-AI platform — e o que justifica o surrogate em cada uma.

A a commercial physics-AI platform publica nove modelos de referência (SHIFT-SUV, Truck, Crash, Battery, Wing, CCA, Missile, Submarine, Pump).
O que os une não é o setor: é o custo do campo. Todos são simulações 3-D de horas, e é **por isso** que eles treinam um
modelo — ninguém consulta um RANS de veículo inteiro em milissegundos de outra forma. Esse é o critério que este módulo
aplica à nossa lista: uma família entra na fila de treino quando o campo dela tem o mesmo perfil (3-D, caro, fora de
fórmula), e não porque daria um modelo bonito.

O mapa é 1 para 1 onde dá, e é honesto onde não dá:

| modelo deles | o nosso |
|---|---|
| SHIFT-SUV, SHIFT-Truck | ``pp_car`` — a mesma física (aero 3-D de veículo), um corpo por família |
| a commercial surrogate | ``pp_carcrash`` — crash frontal veicular |
| SHIFT-Battery | ``pp_coldplate`` — o canal de resfriamento do pack é a placa fria |
| SHIFT-Wing | ``pp_wing3d`` (asa 3-D nossa) e ``pp_shift_wing`` (o corpus deles) |
| SHIFT-CCA | ``pp_aircraft`` — aeronave completa, asa e empenagem |
| a commercial surrogate | ``pp_aircraft`` — não temos família de míssil; é o mesmo solver e outro corpo |
| SHIFT-Submarine | ``pp_marine`` — casco em escoamento externo |
| SHIFT-Pump | ``pp_pump`` — bomba centrífuga com MRF |

Duas consequências, e as duas mudam a fila:

* **a régua sai da fila.** A cavidade de Ghia, o degrau do canal, o contato 2-D e o aerofólio 2-D custam segundos a
  minutos: um modelo sobre eles não devolve o tempo que custou. Eles continuam sendo a verificação do pipeline (nos
  testes e no ``lpm_direct``), não um produto treinado;
* **sete das oito precisam de conversão antes de treinar.** O campo delas hoje é um modelo reduzido no próprio processo;
  o que as põe no caso da a commercial physics-AI platform é o solver 3-D, e o custo disso está na coluna do ``real`` de cada uma.

    python -m pinneapple_neural.lpm_surrogates            # a tabela, dos dois lados
"""
from __future__ import annotations

import sys
from typing import Any

__all__ = ["LUMINARY_MODELS", "SURROGATE_FAMILIES", "coverage", "is_surrogate", "main"]

#: os nove modelos de referência da a commercial physics-AI platform, e o que cada um resolve — a coluna ``our`` é a família (ou famílias)
#: nossa que atende o mesmo caso de uso, na ordem em que a campanha as roda
LUMINARY_MODELS: dict[str, dict[str, Any]] = {
    "SHIFT-SUV": {"industry": "automotive", "physics": "aero 3-D de um SUV, RANS incompressível",
                  "our": ("pp_car",), "why": "é o mesmo escoamento externo de veículo, com o corpo do Ahmed body"},
    "SHIFT-Truck": {"industry": "automotive", "physics": "aero 3-D de picape, com esteira e caçamba",
                    "our": ("pp_car",), "why": "a física é a do SUV; o que muda é o corpo, que é geometria de entrada"},
    "SHIFT-Crash": {"industry": "automotive", "physics": "crash frontal de veículo inteiro, dinâmica explícita",
                    "our": ("pp_carcrash",), "why": "o caso de uso é o mesmo: sobrevivência da célula, 10 min a 2 h por corpo"},
    "SHIFT-Battery": {"industry": "automotive", "physics": "resfriamento do pack, canal da placa fria, CHT",
                      "our": ("pp_coldplate",), "why": "o canal da placa fria é o objeto, não o pack inteiro"},
    "SHIFT-Wing": {"industry": "aerospace", "physics": "asa transônica 3-D, CRM, RANS compressível",
                   "our": ("pp_wing3d", "pp_shift_wing"),
                   "why": "a asa 3-D é nossa; o corpus deles é a régua externa do mesmo caso"},
    "SHIFT-CCA": {"industry": "defense", "physics": "aeronave de combate, aero 3-D completa",
                  "our": ("pp_aircraft",), "why": "asa e empenagem no mesmo solver; o CCA é um corpo dessa família"},
    "SHIFT-Missile": {"industry": "defense", "physics": "aero de míssil em várias geometrias e condições de voo",
                      "our": ("pp_aircraft",), "why": "não temos família de míssil: mesmo solver, corpo mais esbelto"},
    "SHIFT-Submarine": {"industry": "marine", "physics": "casco em escoamento externo, 3-D",
                        "our": ("pp_marine",), "why": "casco e apêndices, com a superfície livre quando ela importa"},
    "SHIFT-Pump": {"industry": "industrial", "physics": "bomba centrífuga, rotor e voluta, MRF",
                   "our": ("pp_pump",), "why": "bomba inteira, com o rotor girando no referencial do MRF"},
}

#: as famílias nossas que são o mesmo caso de uso de um modelo deles — e portanto as únicas que entram na fila de
#: treino. A ordem é a da campanha: primeiro o que já tem campo de solver, depois o que precisa de conversão
SURROGATE_FAMILIES: tuple[str, ...] = (
    "pp_shift_wing",      # corpus da a commercial physics-AI platform: o campo é de um solver deles
    "pp_car",             # campanha publicada de RANS 3-D
    "pp_wing3d",          # precisa do RANS 3-D compressível
    "pp_aircraft",        # idem, com asa e empenagem
    "pp_marine",          # precisa do interFoam com superfície livre
    "pp_pump",            # precisa do MRF 3-D
    "pp_carcrash",        # precisa do explícito (CalculiX ou LS-DYNA)
    "pp_coldplate",       # precisa do CHT conjugado
)

#: as classes de fidelidade em que o campo já vem de um solver — as que treinam hoje, sem conversão
READY_TIERS = ("solver", "campanha", "validação")


def is_surrogate(name: str) -> bool:
    """Esta família é o caso de uso de um modelo da Luminary?"""
    return name in SURROGATE_FAMILIES


def coverage() -> dict[str, Any]:
    """A tabela dos dois lados: cada modelo deles, a nossa família, e o estado real dela hoje.

    ``ready`` é o que decide se a família entra na fila para treinar agora ou se ela depende de uma conversão — e o
    ``needs`` é a frase que a conversão teria de cumprir, lida do inventário de fidelidade, não escrita à mão aqui.
    """
    from .lpm_fidelity import VERDICTS
    from .lpm_routes import routes

    by_family: dict[str, dict[str, Any]] = {}
    for name in SURROGATE_FAMILIES:
        tier, real, cost, verdict = VERDICTS[name]
        solver = next(route for route in routes(name) if route.kind == "solver")
        by_family[name] = {"family": name, "tier": tier, "ready": tier in READY_TIERS,
                           "backend": solver.backend, "available": solver.available,
                           "seconds": solver.seconds, "needs": real, "cost": cost, "verdict": verdict}
    models = {model: {"model": model, **entry,
                      "families": [by_family[name] for name in entry["our"]]}
              for model, entry in LUMINARY_MODELS.items()}
    ready = [name for name, entry in by_family.items() if entry["ready"]]
    return {"models": models, "families": by_family, "ready": ready,
            "needs_conversion": [name for name in SURROGATE_FAMILIES if name not in ready],
            "n_models": len(models), "n_families": len(by_family)}


def main(argv: list[str] | None = None) -> int:
    data = coverage()
    print(f"{data['n_models']} modelos da Luminary · {data['n_families']} famílias nossas · "
          f"{len(data['ready'])} treinam hoje · {len(data['needs_conversion'])} precisam de conversão")
    print()
    for model, entry in data["models"].items():
        ours = ", ".join(f"{f['family']} ({f['tier']})" for f in entry["families"])
        print(f"{model:15s} {entry['industry']:10s} -> {ours}")
        for family in entry["families"]:
            state = "treina hoje" if family["ready"] else f"converte: {family['needs']} ({family['cost']})"
            print(f"{'':16s}{family['family']:16s} {state}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
