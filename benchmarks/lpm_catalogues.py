"""Os dois catálogos da fila: o mesmo conjunto de espaços de projeto sob dois critérios de admissão.

A campanha chegou a um resultado que pede uma escolha, e a escolha é do dono da campanha, não do código: o `pp_wing3d`
mede 0,3447 no held-out depois do refit — doze vezes acima da tolerância de 0,10 que a família declarou, e muito abaixo
do campo constante (0,953). Isso quer dizer duas coisas ao mesmo tempo:

* a alegação forte, "este espaço de projeto chega onde se comprometeu a chegar", **não** foi atingida;
* a alegação fraca, "o modelo aprendeu algo real sobre esta física", foi.

Um único portão obrigaria a descartar uma das duas leituras. Dois catálogos não: cada um admite o mesmo conjunto de 45
espaços de projeto por um critério diferente, ambos escritos aqui e no relatório, e **nenhum dos dois é descartado**.
Cada família recebe dois trabalhos, um por catálogo:

``<família>-rigor``
    exige ``{"family": "pp_wing3d", "criterion": "tolerance"}`` — o portão estrito. Roda só se o espaço de referência
    chegou à tolerância que ele mesmo declarou.

``<família>-baseline``
    exige ``{"family": "pp_wing3d", "criterion": "baseline"}`` — o portão honesto para trabalho que não depende da
    física daquela família. Roda se o espaço de referência bateu o campo constante.

O segundo depende do primeiro e carrega o mesmo ``skip_if`` (o dataset da família). Assim, em cada família, **ou** o
rigor roda e o baseline registra "já está feito", **ou** o rigor registra o número que o barrou e o baseline roda. Nos
dois casos a família é treinada exatamente uma vez, e o registro diz qual critério a admitiu — que é a pergunta que um
leitor do relatório vai fazer.

    python -m benchmarks.lpm_catalogues --queue ~/lpm-campaign/queue/queue.json            # aplica
    python -m benchmarks.lpm_catalogues --queue ... --dry-run                              # mostra o que faria
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

__all__ = ["CATALOGUES", "apply"]

#: Os dois critérios, com a frase que cada um usa para explicar a si mesmo. Vão para o ``queue.json`` e o relatório lê
#: daí: o critério de um catálogo não pode existir só na cabeça de quem escreveu a fila.
CATALOGUES: dict[str, dict[str, Any]] = {
    "rigor": {
        "title": "Catálogo rigor — só o que atingiu a tolerância declarada",
        "criterion": "tolerance",
        "means": "O espaço de projeto que serve de referência (pp_wing3d) tinha de medir, em corpos que nunca viu, "
                 "dentro da tolerância que ele mesmo declarou antes de medir (0,10). É a alegação forte: o pipeline "
                 "chega onde se comprometeu a chegar.",
        "admits": "As 45 famílias novas treinam e são medidas exatamente como as primeiras, e o número delas é "
                  "comparável ao de qualquer família que passou por este portão.",
        "today": "Não admitido hoje: pp_wing3d está em 0,3447 contra 0,10. Os trabalhos deste catálogo ficam "
                 "registrados como não executados, com o número que os barrou — não são apagados.",
    },
    "baseline": {
        "title": "Catálogo baseline — o que bateu o campo constante",
        "criterion": "baseline",
        "means": "O espaço de referência tinha de medir melhor que o campo constante (prever sempre a média do "
                 "treino), em corpos que nunca viu — 0,3447 contra 0,953. É a alegação que o trabalho realmente "
                 "sustenta: o modelo aprendeu algo sobre a física, mesmo sem chegar à tolerância.",
        "admits": "As mesmas 45 famílias, com o mesmo treino e a mesma medição; o que muda é a alegação que o número "
                  "autoriza, e ela vai escrita no cartão de cada uma.",
        "today": "Admitido hoje: é o critério que libera as 45 famílias novas enquanto o pp_wing3d estiver acima da "
                 "tolerância.",
    },
}


def _gate(family: str, criterion: str) -> dict[str, str]:
    return {"family": family, "criterion": criterion}


def _family_of(command: list[str]) -> str:
    """The family a job trains, read from its own ``--families``: the job id is a label, the argument is the truth."""
    try:
        return str(command[list(command).index("--families") + 1])
    except (ValueError, IndexError):
        return ""


def apply(document: dict[str, Any], out: Path) -> tuple[dict[str, Any], list[str]]:
    """Reescreve a fila com os dois trabalhos por família; devolve o documento e o que mudou.

    A transformação é conservadora de propósito: o comando de cada trabalho é copiado, não reescrito, e a cadeia de
    dependências é preservada — o rigor de uma família espera o *baseline* da anterior, que é o último dos dois a
    terminar, então a ordem da campanha continua sendo a ordem de ``lpm_recipes.json``.
    """
    jobs = document.get("jobs") or []
    singles = [job for job in jobs if job.get("requires") and "-full" in str(job.get("id"))]
    if not singles:
        return document, []
    rename = {str(job["id"]): _family_of(job.get("command") or []) for job in singles}
    rebuilt: list[dict[str, Any]] = []
    notes: list[str] = []
    for job in jobs:
        family = rename.get(str(job.get("id")))
        if not family:
            rebuilt.append(job)
            continue
        dependencies = [rename.get(str(dep), str(dep)) + "-baseline" if str(dep) in rename else str(dep)
                        for dep in job.get("depends_on") or []]
        # the card is written at the end of a fit, and the dataset manifest at the start of one: skipping on the
        # manifest would skip a family whose run died mid-fit, which is exactly the one that has to run again
        card = out / family / "model" / "card.json"
        command, title = job.get("command"), str(job.get("title") or family)
        for criterion, suffix in (("tolerance", "rigor"), ("baseline", "baseline")):
            item = {key: value for key, value in job.items() if key not in ("status", "started_at", "finished_at",
                                                                           "detail", "requires", "depends_on")}
            item["id"] = f"{family}-{suffix}"
            item["title"] = f"{title} — catálogo {suffix}"
            item["command"] = command
            item["requires"] = [_gate("pp_wing3d", criterion)]
            item["depends_on"] = dependencies + ([f"{family}-rigor"] if suffix == "baseline" else [])
            item["skip_if"] = str(card)
            item.setdefault("status", "pending")
            rebuilt.append(item)
        notes.append(f"{family}: {job['id']} → {family}-rigor (tolerância) + {family}-baseline (campo constante)")
    document["jobs"] = rebuilt
    document["catalogues"] = {name: dict(spec) for name, spec in CATALOGUES.items()}
    return document, notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Split the campaign queue into its two admission catalogues")
    parser.add_argument("--queue", type=Path, required=True, help="the queue.json to rewrite")
    parser.add_argument("--out", type=Path, default=None, help="the campaign directory (default: the queue's parent)")
    parser.add_argument("--dry-run", action="store_true", help="say what would change and write nothing")
    args = parser.parse_args(argv)
    path = args.queue.expanduser()
    out = (args.out or path.parent.parent).expanduser()
    document = json.loads(path.read_text(encoding="utf-8"))
    document, notes = apply(document, out)
    for note in notes:
        print(note)
    if args.dry_run:
        print(f"{len(document['jobs'])} trabalhos, nada escrito (--dry-run)")
        return 0
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, indent=1), encoding="utf-8")
    temporary.replace(path)
    print(f"{path}: {len(document['jobs'])} trabalhos em dois catálogos")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
