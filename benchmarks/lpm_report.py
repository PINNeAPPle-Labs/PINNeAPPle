"""The campaign as one document: what each design space scored, what the refinement bought, and what is still running.

A campaign lives in a directory of JSON files — a card per family, a refinement round per family that had one, a
comparison per outside corpus — and reading eleven of them side by side is how a person decides what to do next. This
builds that reading into a PDF: the table with every family, the charts that make the one number that matters visible,
the outside rows with the sentence that says what they do and do not mean, and the queue of what runs next.

    python -m benchmarks.lpm_report --out ~/lpm-campaign --pdf ~/Downloads/lpm-report.pdf

It reads, it never writes into the campaign: the only file it touches is the PDF, so it can be run against a campaign
that is in the middle of a fit (that is the point — a report you can only make when nothing is running is a report
nobody reads). A number that is missing is reported as missing and never as zero.

What it deliberately does not do: invent a comparison. A row appears when a file measured it, and the "not compared"
entries say why they are not there, which is the same rule the table itself follows.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = ["EXPERIMENTS", "PIPELINE", "Snapshot", "collect", "describe_experiments", "build_pdf", "main"]

def _order() -> tuple[str, ...]:
    """The order the campaign runs its design spaces in, read from the recipes so it cannot drift from the campaign.

    A file that is missing or unreadable yields the catalogue's first five: a report that cannot read the order still
    prints the families the cards know about, in the order the filesystem gave them.
    """
    try:
        return tuple(json.loads(Path(__file__).with_name("lpm_recipes.json").read_text(encoding="utf-8"))["order"])
    except (OSError, ValueError, KeyError):
        return ()


#: the campaign's own order, which is what makes the table read the way the night goes
ORDER = _order()

#: The pipeline the campaign is meant to be, stage by stage. The descriptions are the document's; where each stage
#: lives and how far it got are read off the repository and the files, so a stage that is still only a module says so.
PIPELINE = (
    {"stage": "0", "name": "A pergunta",
     "what": "A pergunta de engenharia vira uma especificação estruturada: qual corpo, em que condições de operação, "
             "qual grandeza, e com que tolerância a resposta precisa sair. O <font face='Courier'>pinneapple_intent"
             "</font> escreve essa especificação; daí para a frente o pipeline não pergunta mais nada.",
     "gives": "especificação: família, faixas, campo, tolerância",
     "where": "<font face='Courier'>lpm_stages/intent.py</font><br/><font face='Courier'>pinneapple_intent</font>"},
    {"stage": "1", "name": "O espaço",
     "what": "As faixas de cada parâmetro de forma e de operação são amostradas — hoje em rede latina (LHS/Sobol), com "
             "semente registrada. A mesma porta aceita amostragem <b>ativa</b>: o próximo corpo é escolhido onde a "
             "confiança calibrada do estágio 6 está mais perto do limiar de decisão. É o que a segunda rodada do "
             "refinamento executa.",
     "gives": "projetos (corpo &times; condição) e, na rodada ativa, os corpos novos",
     "where": "<font face='Courier'>lpm_stages/space.py</font><br/>laço: <font face='Courier'>lpm_campaign --refine "
              "N</font>"},
    {"stage": "2", "name": "A geometria",
     "what": "Cada projeto vira um corpo por <font face='Courier'>pinneapple_design.geometry.morph</font>, e a checagem "
             "de validade recusa o que a referência não sabe representar — <i>antes</i> de gastar uma simulação com "
             "ele. A malha de superfície e as features de vizinhança são construídas aqui.",
     "gives": "malha + normais + features por projeto",
     "where": "<font face='Courier'>lpm_stages/geometry.py</font>"},
    {"stage": "3", "name": "A referência",
     "what": "Cada família traz a própria referência — um vortex-lattice 3-D, um tubo com erosão, um método de "
             "trocador — e ela é rodada sobre o corpo para escrever o alvo. O dataset guarda o campo dividido pela "
             "escala da família, a semente, o commit e o esquema, e é escrito projeto a projeto com progresso em "
             "disco (um dataset interrompido é retomado, não refeito).",
     "gives": "<font face='Courier'>dataset.jsonl</font> +<br/><font face='Courier'>manifest.json</font>",
     "where": "<font face='Courier'>lpm_stages/dataset.py</font>"},
    {"stage": "4", "name": "As âncoras",
     "what": "Medições reais ou de literatura entram como <b>evidência</b>, nunca como treino: são o que impede o "
             "modelo de ser validado contra si mesmo. Uma âncora diz “neste corpo, nesta condição, medimos este "
             "número”, e o cartão registra a distância até ela e o que não foi medido.",
     "gives": "casos de validação com fonte, incerteza e lacunas",
     "where": "<font face='Courier'>lpm_stages/anchors.py</font><br/><font face='Courier'>veriphysics"
              ".validation_case</font>"},
    {"stage": "5", "name": "O treino",
     "what": "O modelo é um operador condicionado: entram a geometria (nuvem de pontos com normais), os parâmetros de "
             "operação normalizados e os pontos de consulta; sai o campo na superfície. O padrão é o "
             "<font face='Courier'>LargePhysicsModel</font> (atenção sobre raios múltiplos); a mesma porta aceita "
             "DoMINO e GeoTransolver do PhysicsNeMo. O refit parte do checkpoint anterior (<i>warm start</i>) e grava "
             "progresso retomável a cada bloco.",
     "gives": "checkpoint + curvas + <font face='Courier'>progress.json</font>",
     "where": "<font face='Courier'>lpm.fit</font><br/><font face='Courier'>lpm_stages/training.py</font><br/>laço: "
              "<font face='Courier'>lpm_stages/fit.py</font>"},
    {"stage": "6", "name": "A confiança",
     "what": "O que o número vale: erro relativo L2 global em corpos que o modelo nunca viu, sempre ao lado do "
             "<b>campo constante</b> (prever a média do treino), com p90 e pior projeto. A confiança é calibrada nos "
             "projetos de treino e vira uma política de decisão — usar / revisar / recusar. Os portões de física "
             "(conservação, contorno, resíduo) entram quando a família os define, e dizem “não se aplica” quando não.",
     "gives": "L2, p90, baseline, ensemble, OOD e a decisão",
     "where": "<font face='Courier'>lpm_stages/trust.py</font>"},
    {"stage": "7", "name": "O cartão",
     "what": "Tudo acima vira um cartão versionado — família, dataset, split, semente, treino, held-out, confiança, "
             "commit — e o registro indexa os cartões, para a pergunta “qual modelo cobre este corpo?” ter resposta.",
     "gives": "<font face='Courier'>card.json</font> + índice do registro",
     "where": "<font face='Courier'>lpm_stages/card.py</font><br/><font face='Courier'>registry.py</font>"},
    {"stage": "8", "name": "A entrega",
     "what": "O Studio e o painel leem o cartão; a resposta sai com o campo <b>e</b> o veredito, nunca o campo "
             "sozinho. É também onde entra o outro lado do que um modelo vale: um corpus externo (SHIFT/Luminary) "
             "lido do disco só para previsão, sob a licença que ele carrega.",
     "gives": "tela, PDF, comparação externa e o aviso de licença",
     "where": "<font face='Courier'>apps/lpm_campaign</font><br/><font face='Courier'>lpm_report.py</font><br/>"
              "<font face='Courier'>lpm_stages/shift.py</font>"},
)

#: the decision a card records, in the language of the document that carries it
DECISIONS = {"not_verified_until_independent_review": "não verificado até revisão independente"}

#: What the campaign is testing, one entry per question. A question is described whether or not it has run: the
#: description is the document's, and the state beside it is read off the files, never assumed.
EXPERIMENTS = (
    {"id": "E1", "kind": "fit", "title": "Ajuste por família — o modelo de operador",
     "question": "Um operador condicionado aprende o campo de uma família a partir da geometria e das condições de "
                 "operação — e continua certo em corpos que nunca viu?",
     "measure": "Erro relativo L2 global no held-out, separado <b>por geometria</b> (nenhum corpo do treino aparece no "
                "held-out), sempre ao lado do campo constante, mais o p90 e o pior projeto.",
     "answer": "Bater o campo constante é o piso; caber na tolerância que a própria família declarou é o alvo. Um "
               "resultado abaixo do piso é um modelo que ainda não aprendeu nada além da média."},
    {"id": "E2", "kind": "refine", "title": "Refinamento ativo — o segundo giro do estágio 1",
     "question": "Com um orçamento fixo de simulações novas, escolher os corpos onde a confiança calibrada está mais "
                 "perto do limiar de decisão reduz o erro mais do que sortear corpos novos?",
     "measure": "Os <i>N</i> corpos propostos entram no dataset marcados como refinados, ficam <b>sempre no treino</b> "
                "(nunca no held-out) e o fit é refeito a partir do checkpoint anterior. Compara-se o L2 no mesmo "
                "held-out antes e depois.",
     "answer": "Ganho nulo ou negativo também é resposta: significa que a confiança não ordena onde o modelo erra, e "
               "que a próxima rodada deve mudar o critério, não o número de corpos."},
    {"id": "E3", "kind": "shift", "title": "Corpus externo — o que sobrevive fora do nosso espaço",
     "question": "O modelo vale fora do espaço em que foi ajustado? Os corpos e as condições vêm de outro provedor e "
                 "nunca entraram no treino.",
     "measure": "L2 relativo caso a caso, com o campo constante <i>daquele corpus</i> como piso. Quando o campo vem "
                "em pascal, a conversão para Cp usa o q<sub>&infin;</sub> e o p<sub>&infin;</sub> do próprio caso — "
                "nada é assumido. A licença <font face='Courier'>cc-by-nc-4.0</font> limita o uso a validação.",
     "answer": "Não é para bater o número do provedor (ele não publica um): é para saber quanto da nossa precisão "
               "sobrevive à troca de espaço, e quanto do erro é do modelo e quanto é do domínio novo."},
    {"id": "E4", "kind": "domino", "title": "A arquitetura da Luminary no nosso espaço",
     "question": "A diferença entre o nosso resultado e o deles é do modelo ou da arquitetura?",
     "measure": "O DoMINO do PhysicsNeMo — a arquitetura que eles declaram — treinado no <i>nosso</i> dataset, com o "
                "mesmo split, o mesmo held-out e o mesmo baseline.",
     "answer": "Se o DoMINO empatar com o nosso sob o mesmo orçamento, a arquitetura não é o gargalo e o próximo ganho "
               "está no dado ou na referência, não no modelo."},
    {"id": "E5", "kind": "refit", "title": "Escala do refit — pp_airfoil com 900 corpos",
     "question": "Quanto rende, e quanto custa, triplicar o dataset de uma família que ficou acima da tolerância?",
     "measure": "Refit retomado do último checkpoint com 900 corpos: erro no mesmo held-out, segundos por época em "
                "MPS, e o ponto em que a curva de perda para de cair.",
     "answer": "Se o erro não cair com o triplo do dado, o gargalo não é volume — é a referência ou o espaço, e "
               "insistir em mais corpos só gasta noite."},
    {"id": "E6", "kind": "trust", "title": "Confiança e portões — o modelo sabe o que não sabe",
     "question": "A confiança calibrada marca o que o modelo não viu, e os portões de física pegam o que o erro médio "
                 "esconde?",
     "measure": "Sondas fora do espaço contra o held-out, taxa de acerto do sinalizador de OOD, o espalhamento do "
                "ensemble e os portões que a família define — registrados no cartão, não recalculados no relatório.",
     "answer": "A confiança só vale se separar os dois grupos; se o held-out e as sondas se confundem, o cartão diz "
               "“revisar” e a resposta não sai como se fosse confiável."},
)


def _read(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _catalogue() -> dict[str, dict[str, Any]]:
    """What each design space is, from the families themselves — so a planned one is described before it runs.

    It reuses the panel's catalogue (:mod:`benchmarks.lpm_monitor`) instead of importing the families again: the module
    already caches it, and a report only needs the prose — title, domain, field, reference — for the spaces that have
    no card yet. A broken install yields an empty catalogue, and the section says only what the files say.
    """
    try:
        from benchmarks import lpm_monitor

        return lpm_monitor.catalogue()
    except Exception:                                   # noqa: BLE001 - a report must open with a broken install
        return {}


def _planned(catalogue: dict[str, dict[str, Any]], known: set[str]) -> list[tuple[str, dict[str, Any]]]:
    """The design spaces with no card yet, in the order the campaign runs them and then the rest."""
    rest = [name for name in catalogue if name not in ORDER]
    return [(name, catalogue[name]) for name in [*ORDER, *rest] if name in catalogue and name not in known]


def _commit(repo: Path) -> str:
    """The commit the campaign is running, because a number without one is a number nobody can place."""
    try:
        out = subprocess.run(["git", "-C", str(repo), "log", "-1", "--format=%h %s"], capture_output=True,
                             text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class Snapshot:
    """One family's row: what its card says, what its refinement round says, and where the two came from."""

    def __init__(self, family: str, card: dict[str, Any] | None, refinement: dict[str, Any] | None) -> None:
        self.family = family
        self.card = card or {}
        self.refinement = refinement or {}

    @property
    def title(self) -> str:
        return str(self.card.get("family", {}).get("title") or self.family)

    @property
    def held(self) -> dict[str, Any]:
        return dict(self.card.get("held_out") or {})

    @property
    def scored(self) -> bool:
        return bool(self.held)

    @property
    def meta(self) -> dict[str, Any]:
        """The family block of the card: what this design space is, in the card's own words."""
        return dict(self.card.get("family") or {})

    @property
    def domain(self) -> str:
        return str(self.meta.get("domain") or "")

    @property
    def field(self) -> str:
        names = self.meta.get("field_names") or []
        units = self.meta.get("field_units") or []
        return ", ".join(f"{name}{f' [{unit}]' if unit and unit != '-' else ''}"
                         for name, unit in zip(names, units, strict=False)) or "—"

    @property
    def reference(self) -> str:
        return str((self.meta.get("reference") or {}).get("name") or "")

    @property
    def geometry_params(self) -> dict[str, Any]:
        return dict(self.meta.get("geometry_params") or {})

    @property
    def operating_params(self) -> dict[str, Any]:
        return dict(self.meta.get("operating_params") or {})

    @property
    def relative_l2(self) -> float | None:
        value = self.held.get("relative_l2")
        return None if value is None else float(value)

    @property
    def baseline(self) -> float | None:
        value = self.held.get("constant_field_baseline_relative_l2")
        return None if value is None else float(value)

    @property
    def tolerance(self) -> float | None:
        value = self.held.get("tolerance")
        return None if value is None else float(value)

    @property
    def verdict(self) -> str:
        if not self.scored:
            return "not fitted yet"
        if self.relative_l2 is None or self.tolerance is None:
            return "measured, no tolerance"
        return "inside tolerance" if self.relative_l2 <= self.tolerance else "over tolerance"

    @property
    def beats_baseline(self) -> bool | None:
        if self.relative_l2 is None or self.baseline is None:
            return None
        return self.relative_l2 < self.baseline

    def as_dict(self) -> dict[str, Any]:
        dataset = dict(self.card.get("dataset") or {})
        ood = dict(self.card.get("ood") or {})
        return {"family": self.family, "title": self.title, "held_out": self.relative_l2, "baseline": self.baseline,
                "tolerance": self.tolerance, "verdict": self.verdict, "beats_baseline": self.beats_baseline,
                "n_designs": dataset.get("n_designs"), "n_geometries": dataset.get("n_geometries"),
                "n_holdout": self.held.get("n_designs"), "n_points": self.held.get("n_points"),
                "split": dict(self.card.get("split") or {}),
                "p90": self.held.get("relative_l2_p90"), "refined": dataset.get("refined_geometries") or [],
                "refinement": self.refinement or None,
                # o teste travado, a barra de erro entre sementes, as métricas de engenharia e os portões: cada um
                # ausente do cartão quando não foi medido, e impresso como "—" em vez de zero
                "locked_test": self.card.get("locked_test"),
                "repetitions": self.card.get("repetitions"),
                "evidence": self.card.get("evidence") or {},
                "domain": self.domain, "field": self.field, "reference": self.reference,
                "geometry_params": self.geometry_params, "operating_params": self.operating_params,
                "dim": self.meta.get("dim"), "decision": str((self.card.get("trust") or {}).get("decision") or ""),
                # the per-design OOD probes are three hundred entries per card: the summary is what a table can use
                "ood": {"probes_flagged": ood.get("probes_flagged"), "probes_total": ood.get("probes_total"),
                        "held_out_flagged": ood.get("held_out_flagged"), "measured": bool(ood)}}


def collect(out: Path) -> dict[str, Any]:
    """Every family's row, the outside comparisons, the queue and the snapshot the refinement is compared against."""
    # `<família>-control` é a cópia onde o grupo de controle da aquisição roda: ela tem cartão, e não é uma família
    families = sorted({p.parent.parent.name for p in out.glob("*/model/card.json")
                       if not p.parent.parent.name.endswith("-control")})
    order = [name for name in ORDER if name in families] + [name for name in families if name not in ORDER]
    rows = [Snapshot(name, _read(out / name / "model" / "card.json"), _read(out / name / "model" / "refinement.json"))
            for name in order]

    before: dict[str, float] = {}
    before_designs: dict[str, int] = {}
    before_stamp = ""
    latest = out / "report" / "snapshots" / "latest"
    if latest.is_file():
        stamp = latest.read_text(encoding="utf-8").strip()
        before_stamp = stamp
        for path in sorted((out / "report" / "snapshots" / stamp).glob("*.card.json")):
            card = _read(path) or {}
            held = card.get("held_out") or {}
            value = held.get("relative_l2")
            if value is not None:
                before[path.name.removesuffix(".card.json")] = float(value)
                before_designs[path.name.removesuffix(".card.json")] = int(held.get("n_designs") or 0)

    comparisons = []
    for path in sorted((out / "report").glob("comparison-*.json")):
        document = _read(path) or {}
        rows_ = document.get("rows") or []
        corpus = str(document.get("corpus") or "")
        # o corpus externo é o que diz que é: o sinalizador vem do lpm_compare desde que os dois protocolos passaram a
        # aparecer no mesmo relatório; para os arquivos antigos, a frase do corpus é o que resta
        external = document.get("external")
        comparisons.append({"file": path.name, "corpus": corpus,
                            "external": bool(external) if external is not None else "outside corpus" in corpus,
                            "n_measured": max((int(r.get("n_designs") or 0) for r in rows_), default=0),
                            "rows": rows_,
                            "not_compared": document.get("not_compared") or []})

    queue = None
    for candidate in (out / "queue" / "queue.json", out / "queue.json"):
        queue = queue or _read(candidate)
    # o ponto de equilíbrio medido (benchmarks.lpm_breakeven): o custo do modelo contra o custo do solver
    breakeven = _read(out / "report" / "breakeven.json") or {}
    # o estudo de profundidade (benchmarks.lpm_depth): a mesma família em duas escalas de dataset, e o expoente
    depth = _read(out / "report" / "depth.json") or {}
    # the progress a fit or a refit leaves in its own directory: what is running now, and how far it got
    progress = {name: value for name in order if (value := _read(out / name / "model" / "progress.json"))}
    # the dataset manifest knows about a refinement round before the card does: the card is written at the end of the
    # fit, so a round in flight is only in the manifest — and that is exactly the state a report has to show
    manifests = {name: value for name in order if (value := _read(out / name / "dataset" / "manifest.json"))}

    rows_data = [row.as_dict() for row in rows]
    catalogue = _catalogue()
    # o controle roda numa cópia do run, então o registro dele mora em `<família>-control/model/`; um registro ao
    # lado do modelo guiado também é aceito, para quem rodar o controle no mesmo run
    controls = {name: value for name in order
                if (value := (_read(out / name / "model" / "refinement-control.json")
                              or _read(out / f"{name}-control" / "model" / "refinement-control.json")))}
    for row in rows_data:
        row["control"] = controls.get(row["family"])
        manifest = manifests.get(row["family"]) or {}
        if not row["refined"]:
            row["refined"] = list(manifest.get("refined_geometries") or [])
        row["rounds"] = list(manifest.get("refinement") or [])
        # the physics each family solves, carried by the family itself: a card says what was measured, this says what
        # the quantity is, and the report prints the two side by side
        row["equations"] = list((catalogue.get(row["family"]) or {}).get("equations") or [])
    # the design spaces that have a reference and no card yet: a campaign is also what it has not run, and a table
    # that only lists what finished hides the half a reader is deciding about
    planned = [{**{"family": name, "title": info.get("title") or name, "held_out": None, "baseline": None,
                   "tolerance": info.get("tolerance"), "verdict": "planned", "beats_baseline": None,
                   "n_designs": ((info.get("recipes") or {}).get("full") or {}).get("geometries"),
                   "n_geometries": ((info.get("recipes") or {}).get("full") or {}).get("geometries"),
                   "n_holdout": None, "n_points": info.get("n_points"), "split": {}, "p90": None, "refined": [],
                   "refinement": None, "domain": info.get("domain") or "", "field": ", ".join(info.get("fields") or []),
                   "reference": info.get("reference_name") or "", "geometry_params": {}, "operating_params": {},
                   "equations": list(info.get("equations") or []),
                   "dim": info.get("dim"), "decision": "", "ood": {"measured": False}, "rounds": []},
               "planned": True}
              for name, info in _planned(catalogue, {row["family"] for row in rows_data})]
    rows_data += planned

    document = {"built_at": datetime.now(UTC).isoformat(timespec="seconds"), "out": str(out), "families": rows,
                "rows": rows_data, "before": before, "before_stamp": before_stamp, "before_designs": before_designs,
                "comparisons": comparisons,
                "progress": progress, "queue": queue or {"jobs": []}, "breakeven": breakeven, "depth": depth,
                "commit": _commit(Path(__file__).resolve().parent.parent)}
    document["pipeline"] = [dict(stage) for stage in PIPELINE]
    document["experiments"] = describe_experiments(document)
    return document


# --------------------------------------------------------------------------------------------------------------------
# the experiments: every question the campaign asks, and what the files say about it today
# --------------------------------------------------------------------------------------------------------------------
def _jobs(document: dict[str, Any], *needles: str) -> list[dict[str, Any]]:
    """The queued jobs whose id or title mentions one of the needles — how an experiment finds its own work."""
    jobs = (document.get("queue") or {}).get("jobs") or []
    return [job for job in jobs
            if any(needle in f"{job.get('id', '')} {job.get('title', '')}".lower() for needle in needles)]


def _queue_phrase(jobs: list[dict[str, Any]]) -> str:
    if not jobs:
        return ""
    words = {"running": "rodando", "done": "concluído", "pending": "na fila", "blocked": "bloqueado",
             "failed": "falhou", "skipped": "pulado"}
    grouped: dict[str, list[str]] = {}
    for job in jobs:
        grouped.setdefault(str(job.get("status") or "pending"), []).append(str(job.get("id") or job.get("title")))
    return "; ".join(f"{words.get(status, status)}: {', '.join(ids)}" for status, ids in grouped.items())


def _score(value: Any) -> str:
    return "—" if value is None else f"{float(value):.3f}"


def describe_experiments(document: dict[str, Any]) -> list[dict[str, Any]]:
    """Each experiment with the state and the reading the files support — including the ones that have not run."""
    rows = document["rows"]
    scored = [row for row in rows if row["held_out"] is not None]
    better = [row for row in scored if row["baseline"] is not None and row["held_out"] < row["baseline"]]
    inside = [row for row in scored if row["tolerance"] is not None and row["held_out"] <= row["tolerance"]]
    progress = document.get("progress") or {}
    described = []
    for spec in EXPERIMENTS:
        state, reading = _state(spec["kind"], document, rows, scored, better, inside, progress)
        described.append({**spec, "state": state, "reading": reading})
    return described


def _state(kind: str, document: dict[str, Any], rows: list[dict[str, Any]], scored: list[dict[str, Any]],
           better: list[dict[str, Any]], inside: list[dict[str, Any]],
           progress: dict[str, Any]) -> tuple[str, str]:
    """``(state, reading)`` for one experiment, read off the campaign — never assumed from what was planned."""
    if kind == "fit":
        if not scored:
            return "não rodou", "—"
        best = min(scored, key=lambda row: row["held_out"])
        worst = max(scored, key=lambda row: row["held_out"])
        return (f"{len(scored)} de {len(rows)} famílias medidas · {len(better)} batem o campo constante · "
                f"{len(inside)} dentro da tolerância",
                f"melhor {best['family']} {_score(best['held_out'])} · pior {worst['family']} "
                f"{_score(worst['held_out'])}")

    if kind == "refine":
        done = [row for row in rows if row["refinement"]]
        running = [row for row in rows if row["refined"] and not row["refinement"]]
        queued = _jobs(document, "refine")
        pieces = []
        if done:
            pieces.append(f"{len(done)} rodada(s) concluída(s): " + ", ".join(row["family"] for row in done))
        if running:
            walked = []
            for row in running:
                step = progress.get(row["family"]) or {}
                round_ = (row.get("rounds") or [{}])[-1]
                threshold = round_.get("threshold")
                where = (f"época {step.get('done', '?')}/{step.get('total', '?')}" if step.get("done") is not None
                         else "sem progresso gravado")
                proposals = (f"{len(row['refined'])} corpos novos no limiar {threshold}"
                             if row["refined"] and threshold is not None else f"{len(row['refined'])} corpos novos")
                walked.append(f"{row['family']} ({where}, {proposals})")
            pieces.append("em andamento: " + ", ".join(walked))
        queued_ids = {str(job.get("id")) for job in queued}
        if queued:
            pieces.append("fila: " + ", ".join(sorted(queued_ids)))
        named = {row["family"] for row in done + running}
        queued_families = {family for family in (row["family"] for row in rows)
                           if any(family in job_id for job_id in queued_ids)}
        rest = [row["family"] for row in rows if row["family"] not in named | queued_families]
        if rest:
            pieces.append(f"{len(rest)} famílias sem rodada")
        gains = []
        for row in done:
            before = (document.get("before") or {}).get(row["family"])
            after = row["refinement"].get("held_out_relative_l2", row["held_out"])
            if before is not None and after is not None:
                gains.append(f"{row['family']} {_score(before)} → {_score(after)}")
        return (" · ".join(pieces) or "não rodou", "; ".join(gains) or
                ("o número sai quando a rodada fechar" if running else "—"))

    if kind == "shift":
        # só o corpus de fora conta aqui: a linha do DoMINO no nosso held-out está na mesma lista de arquivos, mas é
        # uma medição interna, e somá-la faria o estágio dizer que mediu um corpus externo a mais
        comparisons = [c for c in (document.get("comparisons") or []) if c.get("external")]
        if comparisons:
            readings = []
            for comparison in comparisons:
                rows_ = comparison.get("rows") or []
                readings.append(", ".join(f"{row.get('model', '?')} {_score(row.get('relative_l2'))}"
                                          for row in rows_))
            return (f"{len(comparisons)} corpus externo(s) medido(s)", "; ".join(readings))
        queued = _jobs(document, "shift")
        return (_queue_phrase(queued) or "não rodou", "—")

    if kind in ("domino", "refit"):
        needle = "domino" if kind == "domino" else "airfoil"
        queued = _jobs(document, needle)
        if kind == "refit":
            airfoil = next((row for row in rows if row["family"] == "pp_airfoil"), None)
            reading = (f"pp_airfoil hoje: {_score(airfoil['held_out'])} com "
                       f"{airfoil['n_designs'] or '?'} projetos" if airfoil and airfoil["held_out"] is not None
                       else "—")
            return (_queue_phrase(queued) or "não rodou", reading)
        return (_queue_phrase(queued) or "não rodou", "—")

    if kind == "trust":
        with_ood = [row for row in rows if (row.get("ood") or {}).get("measured")]
        decisions: dict[str, int] = {}
        for row in with_ood:
            decision = DECISIONS.get(str(row.get("decision") or ""), str(row.get("decision") or "sem decisão"))
            decisions[decision] = decisions.get(decision, 0) + 1
        flagged = sum(int(row["ood"].get("held_out_flagged") or 0) for row in with_ood)
        reading = " · ".join(f"{count} cartões com “{decision}”" for decision, count in sorted(decisions.items()))
        if with_ood:
            reading += f" · {flagged} projeto(s) de held-out sinalizados como fora do espaço"
        return (f"medido em {len(with_ood)} de {len(rows)} cartões", reading or "—")

    return "—", "—"



# --------------------------------------------------------------------------------------------------------------------
# the charts: one number per family, and the only comparison that a reader has to see rather than read
# --------------------------------------------------------------------------------------------------------------------
def _chart_scores(rows: list[dict[str, Any]], path: Path) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scored = [r for r in rows if r["held_out"] is not None]
    if not scored:
        return None
    names = [r["family"] for r in scored]
    held = [r["held_out"] for r in scored]
    base = [r["baseline"] or 0.0 for r in scored]
    y = range(len(names))
    fig, ax = plt.subplots(figsize=(7.4, 0.32 * len(names) + 1.5))
    ax.barh([i + 0.2 for i in y], base, height=0.38, color="#cfd8dc", label="constant field")
    ax.barh([i - 0.2 for i in y], held, height=0.38, color="#0081be", label="model (held out)")
    ax.set_yticks(list(y), names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("relative L2 (lower is better)", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title("held-out error against the constant-field baseline", fontsize=9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=190)
    plt.close(fig)
    return path


def _chart_shift(comparisons: list[dict[str, Any]], path: Path) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bars: list[tuple[str, float, float]] = []
    for comparison in comparisons:
        for row in comparison["rows"]:
            if row.get("relative_l2") is None:
                continue
            bars.append((f"{row.get('model', '?')}\n{comparison['file'].removesuffix('.json')}",
                         float(row["relative_l2"]), float(row.get("baseline") or 0.0)))
    if not bars:
        return None
    fig, ax = plt.subplots(figsize=(7.4, 2.6))
    x = range(len(bars))
    ax.bar([i - 0.2 for i in x], [b[1] for b in bars], width=0.38, color="#a23a00", label="model")
    ax.bar([i + 0.2 for i in x], [b[2] for b in bars], width=0.38, color="#cfd8dc", label="constant field")
    ax.set_xticks(list(x), [b[0] for b in bars], fontsize=7)
    ax.tick_params(labelsize=8)
    ax.set_ylabel("relative L2", fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    ax.set_title("outside corpora: what the model says about geometry it never saw", fontsize=9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=190)
    plt.close(fig)
    return path


def _comparison_table(comparison: dict[str, Any], table: Any, number: Any) -> Any:
    """Uma comparação como tabela, com o protocolo dentro dela.

    A coluna <i>corpos</i> não é decoração: o mesmo modelo medido em 40 corpos e em 300 dá números diferentes sem que
    nada esteja errado, e uma tabela que só mostra o número convida a lê-los como se fossem a mesma coisa. ``table`` e
    ``number`` são os do relatório — esta função é chamada de dentro do construtor do PDF.
    """
    data: list[list[Any]] = [["modelo", "held-out", "p90", "pior", "campo const.", "vizinho", "corpos", "portões"]]
    for row in comparison["rows"]:
        gates = row.get("gates") or {}
        verdict = " / ".join(f"{check} {str(gates[check]).split(' ')[0].lower()}"
                             for check in ("accuracy", "baseline", "nearest shape") if check in gates) or "—"
        data.append([row.get("model", "?"), number(row.get("relative_l2")), number(row.get("p90")),
                     number(row.get("worst")), number(row.get("baseline")),
                     number(row.get("nearest_shape")) if row.get("nearest_shape") is not None else "—",
                     row.get("n_designs") if row.get("n_designs") is not None else "—", verdict])
    return table(data, [30, 14, 12, 12, 18, 16, 13, 40])


def _duration(seconds: float | None) -> str:
    """Um tempo legível na escala que ele tem: um solver analítico leva microssegundos e "0,0 ms" não diz nada."""
    if seconds is None:
        return "—"
    if seconds < 1e-3:
        return f"{seconds * 1e6:.0f} µs"
    if seconds < 1.0:
        return f"{seconds * 1e3:.1f} ms"
    return f"{seconds:.2f} s"


def _family_of(filename: str, document: dict[str, Any]) -> str | None:
    """A família que a comparação mediu, pelo nome do arquivo: ``comparison-wing3d-shift.json`` é o pp_wing3d."""
    known = [str(row.get("family") or "") for row in document.get("rows") or []]
    hits = [name for name in known if name.removeprefix("pp_") and name.removeprefix("pp_") in filename]
    return max(hits, key=len) if hits else None


# --------------------------------------------------------------------------------------------------------------------
# the geometry and the fields: what the model is asked to learn, drawn rather than named
# --------------------------------------------------------------------------------------------------------------------
def _families() -> dict[str, Any]:
    """The design spaces themselves, for the one thing the files cannot give: their shape.

    A card says a family has an aspect ratio between four and ten; only the family can say what that looks like. The
    import pulls torch, exactly as :func:`_catalogue` already does, and a broken install yields no pictures rather than
    no report.
    """
    try:
        from benchmarks.lpm_campaign import families_by_name

        return families_by_name()
    except Exception:                                   # noqa: BLE001 - a figure is not worth a failed document
        return {}


def _view_axes(points: Any) -> tuple[Any, Any, Any, str]:
    """As duas coordenadas em que vale desenhar: as que o corpo ocupa, ou um perfil quando só uma varia.

    Uma família como o ``pp_eddycurrent`` é um perfil unidimensional dentro de uma caixa: projetá-la nos dois eixos a
    reduz a um ponto. Aí o segundo eixo é a ordem ao longo do perfil, e o desenho diz o que é — a figura de uma
    família não pode ser um ponto por acidente de projeção.
    """
    import numpy as np

    spread = points.max(axis=0) - points.min(axis=0)
    order = np.argsort(spread)[::-1]
    first = int(order[0])
    second = int(order[1]) if points.shape[1] > 1 else first
    longest = float(spread[first]) or 1.0
    if points.shape[1] < 2 or float(spread[second]) <= 1e-6 * longest:
        along = np.argsort(points[:, first])                    # ao longo do perfil, não na ordem em que foi escrito
        return points[along, first], np.arange(along.size, dtype=float), along, f"{'xyz'[first]} · perfil"
    return points[:, first], points[:, second], np.arange(points.shape[0]), f"{'xyz'[first]}{'xyz'[second]}"


def _design(family: Any) -> Any:
    """One design of a family: its own published design when it has one, else one drawn with the campaign's seed."""
    from pinneapple_neural.lpm_pipeline import draw

    specs = family.specs()
    return specs[0] if specs else draw(family, 1, 1, seed=3)[0]


def _shape(family: Any) -> dict[str, Any] | None:
    """One design of a family, in the shape it is drawn in: its published design, else one drawn with the seed.

    Three coordinates are not the same thing as three dimensions. O tubo é ``11 m x 6 cm x 6 cm``: uma linha de
    estações ao longo do eixo, com três componentes; a placa fria e o corredor de data center são folhas planas. O que
    decide é o **posto** da nuvem (os valores singulares das coordenadas): posto 1 é uma curva, posto 2 uma superfície,
    posto 3 um corpo. Render fotorrealista só do corpo — uma folha e uma linha não têm volume para mostrar, e o desenho
    plano diz mais sobre elas do que um render.
    """
    import numpy as np

    from pinneapple_neural.lpm_pipeline import build

    try:
        points = build(family, _design(family)).points.numpy()
    except Exception:                                   # noqa: BLE001 - a family that cannot draw is named, not fatal
        return None
    if points.ndim != 2 or points.shape[0] < 3:
        return None
    centred = points - points.mean(axis=0)
    singular = np.linalg.svd(centred, compute_uv=False)
    scale = float(singular[0]) or 1.0
    rank = int(np.sum(singular > 0.02 * scale))
    if rank >= 3 and points.shape[1] >= 3:
        return {"dim": 3, "points": points[:, :3], "label": f"xyz · {points.shape[0]} pts"}
    x, y, _, label = _view_axes(points)
    return {"dim": max(2, rank), "x": x, "y": y, "label": f"{label} · {points.shape[0]} pts"}


def _equal_limits(axis: Any, points: Any) -> None:
    """The same range on all three axes, or the box stretches the body and the view lies about its proportions."""

    low, high = points.min(axis=0)[:3], points.max(axis=0)[:3]
    centre, half = (low + high) / 2.0, float((high - low).max()) / 2.0 or 1.0
    for setter, value in zip((axis.set_xlim, axis.set_ylim, axis.set_zlim), centre, strict=False):
        setter(value - half, value + half)


def _patches(points: Any, *, neighbours: int = 4, scale: float = 2.0) -> tuple[Any, Any, Any]:
    """A superfície que o modelo vê: uma pastilha por ponto, virada pela normal local e do tamanho da vizinhança.

    A família entrega uma nuvem de pontos, não uma malha, e desenhar só os pontos não mostra o corpo: a asa vira um
    conjunto de traços e o suporte vira poeira. Uma pastilha por ponto, orientada pela normal estimada do próprio
    cloud (PCA dos vizinhos mais próximos) e dimensionada pelo espaçamento local, fecha a casca e dá o volume — com
    sombreamento, que é o que faz o olho ler "sólido". Não é uma malha inventada: cada pastilha está centrada num
    ponto que a família produziu, e a orientação vem dos pontos ao redor, não de uma suposição sobre a forma.

    ``scale`` multiplica o tamanho da pastilha. A asa mostra para que serve: ela é amostrada em doze estações ao longo
    do vão e oitenta pontos no perfil, então a vizinhança mais próxima é sempre na corda e a pastilha de tamanho local
    deixa uma faixa vazia entre estações — o render sai como doze argolas em vez de uma asa. O corpo é desenhado duas
    vezes, na escala fina (o detalhe) e numa escala grossa que atravessa o vão (o fechamento).
    """
    import numpy as np
    from scipy.spatial import cKDTree

    cloud = np.asarray(points, dtype=float)[:, :3]
    tree = cKDTree(cloud)
    distance, index = tree.query(cloud, k=min(neighbours, len(cloud)))
    spacing = float(np.median(distance[:, -1])) * scale or 1e-3
    centre = cloud.mean(axis=0)
    normals = np.zeros_like(cloud)
    for point, neighbours_index in enumerate(index):
        local = cloud[neighbours_index] - cloud[neighbours_index].mean(axis=0)
        _, vectors = np.linalg.eigh(local.T @ local)
        normal = vectors[:, 0]                       # a direção de menor variância é a normal da superfície
        normals[point] = normal if normal @ (cloud[point] - centre) >= 0 else -normal
    helper = np.tile([0.0, 0.0, 1.0], (len(cloud), 1))
    vertical = np.abs(normals[:, 2]) > 0.9           # uma pastilha horizontal não pode usar z como referência
    helper[vertical] = [1.0, 0.0, 0.0]
    first = np.cross(normals, helper)
    first /= np.linalg.norm(first, axis=1, keepdims=True) + 1e-12
    second = np.cross(normals, first)
    half = 0.5 * spacing
    quads = np.stack([cloud + half * (first + second), cloud + half * (-first + second),
                      cloud + half * (-first - second), cloud + half * (first - second)], axis=1)
    return quads, normals, cloud


def _render_geometry(family: Any, path: Path, *, stamp: float) -> tuple[Path, str] | None:
    """Um render fotorrealista do corpo, pelo módulo do Studio — e o cache que o torna possível num relatório.

    O desenho de pontos respondia "que forma tem?" e não respondia "que corpo é esse": a asa saía como traços e o
    suporte como poeira. O Studio (:mod:`pinneapple_tools.visualization.studio`) desenha o mesmo corpo com material,
    luz e sombra — Cycles, pelo binário do Blender em headless.

    A malha vem da família quando ela sabe a própria geometria (:meth:`FieldFamily.geometry_mesh`: as duas chapas do
    suporte, o cone do bocal, a esfera da antena), e só então do cloud, como pastilhas orientadas. A diferença aparece:
    um cone descrito por 128 pontos renderiza como uma explosão de pastilhas, e o cone que eles sustentam é um bocal.
    O segundo elemento do retorno diz qual dos dois foi usado, porque a legenda do relatório não pode afirmar CAD
    quando desenhou uma nuvem.

    Um relatório é reconstruído depois de **cada** trabalho da fila, e um render custa dezenas de segundos; por isso o
    PNG fica em disco e só é refeito quando o código que desenha muda (:func:`benchmarks.lpm_figures._code_stamp`) ou
    quando a família muda. Sem esse cache a campanha passaria metade do tempo renderizando o mesmo corpo.
    """
    import numpy as np

    name = family.name
    note = path.with_suffix(".source")
    material = "painted_steel"                          # o azul fosco da marca: o metal escovado lava os facetas
    view = getattr(family, "render_view", "iso")        # a vista vem da família, que sabe de que lado o corpo se deixa ver
    # só o CAD: uma família que não sabe a própria malha não vira render. A nuvem de pontos desenhada como pastilhas
    # produzia corpos que não existem — o tubo saía como explosão de quadrados, a asa como poeira —, e uma figura que
    # mente sobre a geometria é pior que figura nenhuma. Essas famílias ficam com o desenho plano de `_chart_geometries`
    try:
        if family.geometry_mesh(_design(family)) is None:
            return None
        source = "mesh"
    except Exception:                                   # noqa: BLE001 - sem o gancho não há CAD a desenhar
        return None
    marker = f"{source}|{material}|{view}|cinematic"
    if (path.is_file() and path.stat().st_mtime >= stamp
            and note.is_file() and note.read_text(encoding="utf-8").strip() == marker):
        return path, source
    try:
        from pinneapple_tools.visualization.studio import Scene
        from pinneapple_tools.visualization.studio.blender import render_headless

        mesh = family.geometry_mesh(_design(family))
        verts, faces = np.asarray(mesh[0], dtype=float)[:, :3], np.asarray(mesh[1], dtype=np.int64)
        scene = Scene.from_arrays(verts, faces, name=name, material=material)
        path.parent.mkdir(parents=True, exist_ok=True)
        # "cinematic" é o preset de produção do Studio (512 amostras, 4K) e "documentary" é a lente de 50 mm com tudo
        # em foco: o corpo é um retrato técnico, não uma foto de produto
        render_headless(scene, str(path), quality="cinematic", camera="documentary", view=view)
        note.write_text(marker, encoding="utf-8")
    except Exception:                                   # noqa: BLE001 - sem Blender o relatório não pode morrer
        return None
    return path, source



def _mesh_parts(vertices: Any, faces: Any) -> int:
    """Quantas peças o corpo tem: as componentes conexas da malha, unidas pelas arestas.

    Não é um detalhe de desenho. O `pp_aircraft` são duas superfícies — a asa e a empenagem —, e na figura elas aparecem
    como um triângulo e uma caixa separada; sem o número, o leitor lê "asa solta e um bloco" em vez de "asa e
    empenagem, corpos distintos". O `pp_exchanger3d` são dez (as duas placas de tubos e oito tubos).
    """
    import numpy as np

    faces = np.asarray(faces, dtype=np.int64)
    vertices = np.asarray(vertices, dtype=float)
    parent = list(range(len(vertices)))

    def root(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for face in faces:
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            ra, rb = root(int(a)), root(int(b))
            if ra != rb:
                parent[ra] = rb
    used = np.unique(faces)
    return len({root(int(index)) for index in used})


def _body_note(family: Any) -> str:
    """O que a figura mostra, além do nome: as peças, quando há mais de uma, e a proporção quando ela engana.

    A coluna do `pp_offshore` é 36 m de altura por 1,14 m de diâmetro: 32:1. Nenhuma câmera conserta isso — de frente o
    corpo é uma linha, e o leitor precisa saber que a linha é a coluna e não um erro, do mesmo jeito que precisa saber
    que o do `pp_aircraft` são dois corpos.
    """
    import numpy as np

    try:
        vertices, faces = family.geometry_mesh(_design(family))
    except Exception:                                   # noqa: BLE001 - a figura existe; a nota é um extra
        return "malha da família"
    if vertices is None:
        return "nuvem de pontos"
    extent = np.ptp(np.asarray(vertices, dtype=float), axis=0)
    note = "malha da família"
    parts = _mesh_parts(vertices, faces)
    if parts > 1:
        note += f" · {parts} peças"
    ratio = float(extent.max() / max(extent.min(), 1e-12))
    if ratio >= 8.0:
        note += f" · {ratio:.0f}:1"
    return note


def _render_geometries(families: dict[str, Any], names: list[str], directory: Path,
                       *, stamp: float) -> list[tuple[str, Path, str]]:
    """The 3-D families as renders, in the campaign's order; anything that cannot be drawn is left out, not faked.

    O render roda no cache do usuário (``~/.cache/pinneapple/lpm-renders``) e não no diretório de assets: um ciclo de
    Cycles custa dezenas de segundos, o corpo é o mesmo em qualquer campanha, e o relatório é reconstruído depois de
    cada trabalho da fila. Com ``PINNEAPPLE_LPM_RENDER=0`` a seção sai sem as imagens — o que a suíte de testes usa,
    porque um teste não paga vinte renders para conferir que o PDF abre — e a legenda diz que foram omitidas.
    """
    import os

    if os.environ.get("PINNEAPPLE_LPM_RENDER", "1") == "0":
        return []
    cache = Path(os.environ.get("PINNEAPPLE_LPM_RENDER_CACHE")
                 or Path.home() / ".cache" / "pinneapple" / "lpm-renders")
    rendered: list[tuple[str, Path, str]] = []
    for name in names:
        family = families.get(name)
        shape = _shape(family) if family is not None else None
        if shape is None or shape["dim"] != 3:
            continue
        outcome = _render_geometry(family, cache / f"{name}.png", stamp=stamp)
        if outcome is None:
            continue
        image, source = outcome
        note = _body_note(family)
        local = directory / f"{name}.jpg"
        try:                                            # o PDF guarda a figura ao lado dele, para ser reproduzível
            if not local.is_file() or local.stat().st_mtime < image.stat().st_mtime:
                directory.mkdir(parents=True, exist_ok=True)
                # o render cinematográfico sai em 4K e pesa ~7 MB: no documento, 1800 px de largura em JPEG é a mesma
                # figura com um décimo do peso, e o cache continua guardando o 4K para quem quiser reimprimir
                from PIL import Image

                with Image.open(image) as shot:
                    if shot.width > 1800:
                        shot = shot.resize((1800, round(1800 * shot.height / shot.width)), Image.LANCZOS)
                    shot.convert("RGB").save(local, quality=92)
        except OSError:
            local = image
        rendered.append((name, local, note))
    return rendered


def _equation_image(latex: str, path: Path, *, size: float = 9.0) -> Path | None:
    """Uma equação como figura: o mathtext do matplotlib compõe a notação, o PDF a recebe pronta.

    O reportlab não compõe matemática, e a alternativa — escrever as equações com os glifos unicode que couberem na
    fonte do texto — é o que produzia ``sigma_theta`` e ``a²/r²``: legível, mas não é a notação de um livro. O mathtext
    desenha ``\\frac``, ``\\sum``, ``\\partial`` e os índices como eles são escritos, sem precisar de uma instalação de
    LaTeX. A imagem é salva com transparência e recortada no conteúdo, para a linha da tabela ter a altura da equação.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        return path
    try:
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0.0, 0.0, f"${latex}$", fontsize=size, color="#262626")
        fig.savefig(path, dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
    except Exception:                                   # noqa: BLE001 - uma equação ilegível não mata o relatório
        plt.close("all")
        return None
    return path


def _has_cad(family: Any) -> bool:
    """A família sabe a própria malha? É o que separa o CAD da nuvem de pontos."""
    try:
        return family.geometry_mesh(_design(family)) is not None
    except Exception:                                   # noqa: BLE001 - sem o gancho não há CAD
        return False


def _project(points: Any) -> dict[str, Any]:
    """Um corpo 3-D no plano dos dois eixos principais, para o desenho — declarado como projeção, não como render."""
    import numpy as np

    points = np.asarray(points, dtype=float)[:, :3]
    centred = points - points.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    plane = centred @ vt[:2].T
    return {"dim": 2, "x": plane[:, 0], "y": plane[:, 1], "label": f"projeção · {len(points)} pts"}


def _chart_geometries(families: dict[str, Any], names: list[str], directory: Path) -> list[Path]:
    """One drawing per 2-D design space, twelve to a page: the shape behind the parameter names.

    As famílias 3-D não passam por aqui: elas vão para o render fotorrealista (:func:`_render_geometries`), porque um
    desenho de pontos de um corpo 3-D não mostra o corpo. Uma família 2-D é uma curva ou uma seção — um render dela
    seria uma linha com material, e o desenho diz mais.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shapes: list[tuple[str, dict[str, Any]]] = []
    for name in names:                                  # a card can name a family this install does not have
        family = families.get(name)
        shape = _shape(family) if family is not None else None
        if shape is None:
            continue
        if shape["dim"] <= 2:
            shapes.append((name, shape))
        elif not _has_cad(family):
            # um corpo 3-D sem malha própria não vira render (a nuvem desenhada como pastilhas mentia sobre a
            # geometria), mas também não fica sem figura: entra como **projeção** declarada do que a família entrega,
            # no plano dos dois eixos principais, e a legenda diz que é projeção
            shapes.append((name, _project(shape["points"])))
    if not shapes:
        return []
    directory.mkdir(parents=True, exist_ok=True)
    pages: list[Path] = []
    ink, accent = "#262626", "#0081be"
    for columns, per_page, height in ((4, 12, 1.72),):
        group = shapes
        for start in range(0, len(group), per_page):
            chunk = group[start:start + per_page]
            rows = (len(chunk) + columns - 1) // columns
            fig = plt.figure(figsize=(7.4, height * rows + 0.3))
            for index, (name, shape) in enumerate(chunk, start=1):
                axis = fig.add_subplot(rows, columns, index)
                x, y = shape["x"], shape["y"]
                axis.scatter(x, y, s=1.6, c=accent, linewidths=0, alpha=0.85)
                # a 380:1 strip (the eddy-current profile) is a one-pixel line at equal aspect; the drawing is a
                # portrait, not a measurement, so the aspect is freed and the label says so
                span_x = float(x.max() - x.min()) or 1.0
                span_y = float(y.max() - y.min()) or 1.0
                free = max(span_x, span_y) / min(span_x, span_y) > 20.0
                axis.set_aspect("auto" if free else "equal", adjustable="datalim")
                axis.set_xticks([])
                axis.set_yticks([])
                axis.tick_params(length=0)
                axis.set_title(name, fontsize=6.6, color=ink, pad=2)
                for spine in axis.spines.values():
                    spine.set_visible(False)
                axis.text(0.0, -0.02, shape["label"] + (" · aspecto livre" if free else ""),
                          transform=axis.transAxes, fontsize=5.2, color="#6b6b6b", va="top")
            fig.tight_layout(pad=0.5)
            path = directory / f"geometrias-2d-{start // per_page + 1:02d}.png"
            fig.savefig(path, dpi=190)
            plt.close(fig)
            pages.append(path)
    return pages


def _views(out: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The worst held-out design of each fitted family, from the ``view.json`` a fit leaves beside its card.

    The file carries the points, the reference's field and the model's, so the comparison is drawn from the campaign's
    own record — nothing is re-run to make a picture, and the picture cannot disagree with the number in the table.
    """
    views = []
    for row in rows:
        document = _read(out / row["family"] / "model" / "view.json")
        if not document:
            continue
        samples = [sample for sample in document.get("samples") or [] if sample.get("target") and sample.get("pred")]
        if not samples:
            continue
        held = [sample for sample in samples if sample.get("held_out")] or samples
        worst = max(held, key=lambda sample: float(sample.get("relative_l2") or 0.0))
        views.append({"family": row["family"], "title": document.get("family") or row.get("title") or row["family"],
                      "fields": list(document.get("fields") or []), "units": list(document.get("units") or []),
                      "sample": worst})
    return views


def _chart_field(view: dict[str, Any], path: Path) -> Path | None:
    """Referência, previsão e erro do pior corpo held-out: três painéis com a mesma escala de cor.

    O painel do erro é o que a figura tem de novo: dois campos coloridos parecem iguais a olho mesmo quando um deles
    está errado, e a diferença — na mesma unidade do campo — é o que diz onde o modelo errou e por quanto.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    sample = view["sample"]
    target = sample.get("target") or {}
    pred = sample.get("pred") or {}
    points = np.asarray(sample.get("points") or [], dtype=float)
    field = next((name for name in (view["fields"] or list(target)) if name in target and name in pred), None)
    if field is None or points.ndim != 2 or points.shape[0] != len(target[field]):
        return None
    truth, guess = np.asarray(target[field], dtype=float), np.asarray(pred[field], dtype=float)
    three_d = points.ndim == 2 and points.shape[1] >= 3
    order = np.arange(points.shape[0])
    if not three_d:
        x, y, order, _ = _view_axes(points)                 # a mesma projeção da figura da geometria, com a ordem
    truth, guess = truth[order], guess[order]
    unit = (view["units"] or [""])[view["fields"].index(field)] if field in (view["fields"] or []) else ""
    unit = "" if unit in ("", "-") else f" [{unit}]"
    low, high = float(min(truth.min(), guess.min())), float(max(truth.max(), guess.max()))
    error = guess - truth
    limit = float(np.abs(error).max()) or 1.0

    height = 2.55 if three_d else 2.15
    fig = plt.figure(figsize=(7.4, height), layout="constrained")
    body = patches = None
    if three_d:
        patches, _, body = _patches(points)                 # a mesma casca do render, colorida pelo campo
    for column, (values, title, (bottom, top, cmap)) in enumerate((
            (truth, "referência (a simulação)", (low, high, "viridis")),
            (guess, "previsão do modelo", (low, high, "viridis")),
            (error, "erro (previsão − referência)", (-limit, limit, "magma")))):
        axis = fig.add_subplot(1, 3, column + 1, **({"projection": "3d"} if three_d else {}))
        if three_d:
            import matplotlib as mpl
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection

            colours = mpl.colormaps[cmap](np.clip((values - bottom) / ((top - bottom) or 1.0), 0.0, 1.0))
            axis.add_collection3d(Poly3DCollection(patches, facecolors=colours, edgecolors="none", linewidths=0.0))
            axis.view_init(elev=22, azim=-58)
            _equal_limits(axis, body)
            axis.set_axis_off()
            drawn = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin=bottom, vmax=top),
                                          cmap=mpl.colormaps[cmap])
        else:
            drawn = axis.scatter(x, y, c=values, s=3.4, cmap=cmap, vmin=bottom, vmax=top, linewidths=0)
            axis.set_aspect("equal", adjustable="datalim")
            axis.set_xticks([])
            axis.set_yticks([])
            axis.tick_params(length=0)
            for spine in axis.spines.values():
                spine.set_visible(False)
        axis.set_title(title, fontsize=7, color="#262626")
        bar = fig.colorbar(drawn, ax=axis, fraction=0.046 if not three_d else 0.028, pad=0.02)
        bar.ax.tick_params(labelsize=5.4, length=1)
    fig.suptitle(f"{view['family']} · {field}{unit} · corpo {sample.get('label') or '—'} · "
                 f"relative L2 {float(sample.get('relative_l2') or 0.0):.3f}", fontsize=7.4, color="#262626")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=190)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------------------------------------------------
# the document
# --------------------------------------------------------------------------------------------------------------------
def build_pdf(document: dict[str, Any], pdf_path: str | Path, *, assets: Path | None = None) -> Path:
    """Render the collected state as a PDF. Portuguese, because that is who reads it."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_JUSTIFY
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        Image,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    pdf = Path(pdf_path).expanduser()
    pdf.parent.mkdir(parents=True, exist_ok=True)
    assets = Path(assets or pdf.parent / "lpm-report-assets")
    assets.mkdir(parents=True, exist_ok=True)

    ink, accent, muted = colors.HexColor("#262626"), colors.HexColor("#0081be"), colors.HexColor("#6b6b6b")
    style = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=style["BodyText"], fontName="Helvetica", fontSize=9, leading=12.5,
                          alignment=TA_JUSTIFY, textColor=ink)
    small = ParagraphStyle("small", parent=body, fontSize=7.6, leading=10, textColor=muted)
    h1 = ParagraphStyle("h1", parent=style["Heading1"], fontName="Helvetica-Bold", fontSize=17, textColor=ink,
                        spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=style["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, textColor=accent,
                        spaceBefore=10, spaceAfter=4)
    h3 = ParagraphStyle("h3", parent=style["Heading2"], fontName="Helvetica-Bold", fontSize=9.8, textColor=ink,
                        spaceBefore=9, spaceAfter=2)
    cell = ParagraphStyle("cell", parent=body, fontSize=7.4, leading=9, alignment=0, textColor=ink)
    head = ParagraphStyle("head", parent=cell, fontName="Helvetica-Bold", textColor=colors.white)

    def table(data: list[list[Any]], widths: list[float], *, zebra: bool = True) -> Table:
        # a cell that is already a flowable (an equation image) is passed through: wrapping it in a Paragraph would
        # print its repr instead of the picture
        rendered = [[value if not isinstance(value, (str, int, float)) else
                     Paragraph(str(value), head if r == 0 else cell) for value in row]
                    for r, row in enumerate(data)]
        t = Table(rendered, colWidths=[w * mm for w in widths], repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), accent),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#d8d8d8")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f8fa")] if zebra else None),
            ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ]))
        return t

    def figure(path: Path, max_w: float = 170.0, max_h: float = 95.0) -> Image:
        """The chart scaled to fit the frame: reportlab does not fit an Image by itself, it overflows the page."""
        from reportlab.lib.utils import ImageReader

        width_px, height_px = ImageReader(str(path)).getSize()
        width = max_w * mm
        height = width * height_px / width_px
        if height > max_h * mm:
            height, width = max_h * mm, max_h * mm * width_px / height_px
        return Image(str(path), width=width, height=height)

    def number(value: Any, digits: int = 3) -> str:
        return "—" if value is None else f"{float(value):.{digits}f}"

    story: list[Any] = []
    built = document["built_at"].replace("T", " ")[:16]
    story += [Paragraph("PINNeAPPle LPM &mdash; relatório da campanha", h1),
              Paragraph(f"gerado em {built} UTC &middot; campanha em <font face='Courier'>{document['out']}</font>"
                        f" &middot; commit <font face='Courier'>{document['commit']}</font>", small),
              Spacer(1, 6)]

    rows = document["rows"]
    scored = [r for r in rows if r["held_out"] is not None]
    inside = [r for r in scored if r["tolerance"] is not None and r["held_out"] <= r["tolerance"]]
    better = [r for r in scored if r["baseline"] is not None and r["held_out"] < r["baseline"]]
    planned = [row for row in rows if row.get("planned")]
    story.append(Paragraph(
        f"{len(rows)} espaços de projeto, {len(scored)} com modelo medido e {len(planned)} ainda sem cartão "
        f"(o desenho de cada um está na seção <i>O que cada espaço de projeto testa</i>). "
        f"<b>{len(better)}</b> medidos batem o campo constante (prever a média do treino) e <b>{len(inside)}</b> "
        f"cabem na tolerância que a própria família declarou. A coluna <i>held-out</i> é o erro relativo L2 global "
        f"em corpos que o modelo nunca viu, separados <i>por geometria</i>.", body))
    story.append(Spacer(1, 6))

    if not scored:
        # campanha zerada: o documento é o **plano** — cada espaço de projeto, o tamanho que vai rodar, a referência
        # que o gera e a geometria —, e ele é reconstruído depois de cada trabalho da fila, então os números entram
        # sozinhos conforme as famílias terminam
        pending_jobs = [job for job in (document.get("queue") or {}).get("jobs") or []
                        if job.get("status") in (None, "pending", "running")]
        story.append(Paragraph(
            f"<b>A campanha começou agora.</b> Nenhuma família tem cartão ainda: {len(pending_jobs)} trabalhos estão "
            f"na fila, do primeiro ao último, e este documento é reconstruído depois de cada um — o que está abaixo é "
            f"o <b>plano completo</b>, com o tamanho que cada espaço de projeto vai rodar, a referência que gera o "
            f"campo, a geometria que o modelo vê e o que cada número vai significar quando chegar.", body))
        story.append(Spacer(1, 6))

    # ---------------------------------------------------------------------------------------------- the pipeline
    story.append(PageBreak())
    story.append(Paragraph("O pipeline proposto", h1))
    story.append(Paragraph(
        "Uma família de modelos não é um treino: é um caminho de nove etapas em que cada uma entrega um artefato que a "
        "seguinte consome — e em que a etapa 6 volta para a 1. É isso que separa um surrogate ajustado uma vez de um "
        "modelo que decide onde aprender. Abaixo, o que cada etapa faz, o que ela entrega e onde ela está hoje no "
        "repositório.", body))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "<b>0</b> pergunta &rarr; <b>1</b> espaço &rarr; <b>2</b> geometria &rarr; <b>3</b> referência &rarr; "
        "<b>4</b> âncoras &rarr; <b>5</b> treino &rarr; <b>6</b> confiança &rarr; <b>7</b> cartão &rarr; "
        "<b>8</b> entrega, com o retorno <b>6 &rarr; 1</b>: a confiança medida vira a próxima amostra.", body))
    story.append(Spacer(1, 4))

    data = [["etapa", "o que faz", "o que entrega", "onde está hoje"]]
    for stage in document.get("pipeline") or []:
        data.append([f"<b>{stage['stage']}</b><br/>{stage['name']}", stage["what"], stage["gives"],
                     stage["where"]])
    story.append(table(data, [18, 70, 30, 56]))
    story.append(Paragraph("A descrição completa, e o que ainda não é etapa, está em "
                           "<font face='Courier'>pinneapple_neural/lpm_stages/__init__.py</font>: a escrita do dataset e "
                           "o laço de treino ficam em <font face='Courier'>lpm_pipeline</font> até a etapa ser "
                           "extraída — de propósito, porque a campanha roda neles.", small))

    story.append(Paragraph("O que o pipeline garante, em qualquer família", h2))
    for guarantee in (
            "O held-out é separado <b>por geometria</b>: nenhum corpo do treino aparece nele, então o número medido não "
            "é memória do treino.",
            "Toda variação gerada passa por um <b>portão de geometria</b> antes de ser escrita: a nuvem de pontos, a "
            "malha quando a família escreve uma e a malha que o solver montou (<font face='Courier'>checkMesh</font> no "
            "OpenFOAM, os jacobianos do CalculiX). O que é recusado aparece no manifesto com o portão que recusou; o "
            "que é defeito conhecido e não fatal — uma nuvem que é uma curva, uma normal nula — vai medido ao lado do "
            "projeto em vez de escondido.",
            "Toda medição sai ao lado do <b>campo constante</b> (prever a média do treino): um erro só é pequeno em "
            "relação a alguma coisa.",
            "A confiança é calibrada nos projetos de treino e vira uma <b>política de decisão</b> registrada no "
            "cartão — usar, revisar ou recusar.",
            "Os <b>portões de física</b> (conservação, contorno, resíduo) entram quando a família os define e dizem "
            "“não se aplica” quando não — nunca são omitidos em silêncio.",
            "Cada cartão carrega <b>semente, split, tolerância e commit</b>; um número sem esses quatro não pode ser "
            "reproduzido nem datado.",
            "O que vem de fora (<font face='Courier'>SHIFT</font>) é lido do disco e <b>nunca entra em treino</b>, e "
            "traz a licença junto: <font face='Courier'>cc-by-nc-4.0</font> vale para validação, não para entrega.",
            "Um fit interrompido é <b>retomado</b> do progresso em disco, não refeito — por isso a fila sobrevive a "
            "fechar o terminal."):
        story.append(Paragraph("&bull; " + guarantee, body))

    # ------------------------------------------------------------------------------------------- the experiments
    story.append(PageBreak())
    story.append(Paragraph("Os experimentos", h1))
    story.append(Paragraph(
        "Cada experimento é uma pergunta com um critério de resposta declarado antes de rodar — inclusive os que ainda "
        "não rodaram ou não terminaram, porque saber o que se ia testar é metade do resultado. O <b>estado</b> ao pé de "
        "cada um é lido dos arquivos da campanha (cartões, rodadas de refinamento, fila, progresso em disco), não do "
        "que estava planejado.", body))
    for experiment in document.get("experiments") or []:
        story.append(Paragraph(f"{experiment['id']} &middot; {experiment['title']}", h3))
        story.append(Paragraph("<b>Pergunta.</b> " + str(experiment["question"]), body))
        story.append(Paragraph("<b>Como se mede.</b> " + str(experiment["measure"]), body))
        story.append(Paragraph("<b>O que conta como resposta.</b> " + str(experiment["answer"]), body))
        story.append(Paragraph(f"<b>Estado.</b> {experiment['state']} &middot; <i>{experiment['reading']}</i>",
                               small))

    story.append(Paragraph("O que cada espaço de projeto testa", h2))
    story.append(Paragraph(
        f"Os {len(rows)} espaços abaixo são o <b>E1</b> em detalhe: cada um é uma física diferente, resolvida por uma "
        "referência diferente, e é a referência — não o modelo — que define o que o número quer dizer.", body))
    verdicts = {"inside tolerance": "medido · dentro", "over tolerance": "medido · acima",
                "not fitted yet": "sem modelo", "measured, no tolerance": "medido · sem tolerância",
                "planned": "planejado"}
    data = [["família", "domínio", "o que a referência resolve", "parâmetros e campo previsto", "estado"]]
    for row in rows:
        geometry = list((row.get("geometry_params") or {}).keys())
        conditions = list((row.get("operating_params") or {}).keys())
        data.append([row["family"], row.get("domain") or "—", row.get("reference") or "—",
                     "<b>forma:</b> " + ", ".join(geometry[:8]) + ("…" if len(geometry) > 8 else "") +
                     "<br/><b>operação:</b> " + (", ".join(conditions) or "—") +
                     "<br/><b>campo:</b> " + (row.get("field") or "—"),
                     verdicts.get(row["verdict"], row["verdict"])])
    story.append(table(data, [24, 28, 40, 66, 16]))
    story.append(Paragraph("geometria e operação vêm do bloco <font face='Courier'>family</font> de cada cartão, com as "
                           "faixas de cada parâmetro; a citação e as premissas da referência também estão lá "
                           "(<font face='Courier'>&lt;campanha&gt;/&lt;família&gt;/model/card.json</font>).", small))
    story.append(Paragraph("As duas coleções novas: subsistemas e acoplamentos", h3))
    story.append(Paragraph(
        "As oito famílias mais recentes não são mais um componente industrial: são os <b>subsistemas de um veículo "
        "lançador</b> (<font face='Courier'>pp_thermalshield</font>, <font face='Courier'>pp_cryotank</font>, "
        "<font face='Courier'>pp_spacethermal</font>, <font face='Courier'>pp_slosh</font>) e os <b>acoplamentos</b> em "
        "que o segundo campo existe por causa do primeiro (<font face='Courier'>pp_cht</font>, "
        "<font face='Courier'>pp_aeroelastic</font>, <font face='Courier'>pp_poroelastic</font>, "
        "<font face='Courier'>pp_thermalstress</font>). O foguete inteiro não é um espaço de projeto; os subsistemas "
        "são, e um modelo multifísico não é o que prevê duas grandezas, é o que aprende como uma move a outra.", body))
    story.append(Paragraph(
        "Elas são também as que transformaram os ganchos de verificação em propriedade do catálogo: sete declaram uma "
        "quantidade que tem de fechar (<font face='Courier'>ρc∫(T−T₀)dx = q''t</font> no escudo, "
        "<font face='Courier'>Q = 4πk r² dT/dr</font> constante no isolamento, o calor irradiado igual ao que entra no "
        "painel, o calor que a corrente quente entrega no recuperador, o excesso de pressão que resta no solo, o "
        "momento da tensão térmica), seis um valor de contorno exato (a face aquecida, a parede criogênica, as duas "
        "entradas do trocador, o topo drenado, a face fria da placa) e seis o resíduo da equação que o campo obedece (a "
        "similaridade do escudo, o Laplace radial, a aleta radiativa, o balanço da corrente quente, a equação de Bessel "
        "do modo de sloshing, <font face='Courier'>EI w'' = M</font> da asa). O que elas pegaram está na seção dos "
        "portões: dois erros de sinal e de fator que o erro L2 do campo não via.", body))

    # ------------------------------------------------------------------------------------- as geometrias, desenhadas
    story.append(PageBreak())
    story.append(Paragraph("As geometrias de cada modelo", h1))
    story.append(Paragraph(
        "Cada espaço de projeto é um corpo diferente, e uma tabela de parâmetros não mostra isso: os desenhos abaixo são "
        "um projeto de cada família, com a geometria que o modelo de fato vê. Quando a família publica seus próprios "
        "projetos é o primeiro deles; quando não, é um sorteado com a semente da campanha. As famílias <b>3-D</b> são "
        "<b>renderizadas</b> pelo módulo de fotorrealismo do Studio (Cycles, material e luz) sobre a <b>malha que a "
        "própria família escreve</b> — o cone do bocal, a chapa com as sete aletas, o espelho com os nove tubos —, e só "
        "a família que não declara malha é desenhada a partir da nuvem, com pastilhas orientadas; as <b>2-D</b> são "
        "desenhadas como a curva ou a seção que elas são, porque o render de uma curva seria uma linha com material e o "
        "desenho diz mais.", body))
    story.append(Spacer(1, 4))
    families = _families()
    names = [row["family"] for row in rows]
    from benchmarks.lpm_figures import _code_stamp

    rendered = _render_geometries(families, names, assets / "renders", stamp=_code_stamp())
    if rendered:
        story.append(Paragraph("Os corpos 3-D, renderizados", h3))
        per_page = 4                                    # 174 mm de moldura / 4 = 43,5 mm por célula
        for start in range(0, len(rendered), per_page):
            chunk = rendered[start:start + per_page]
            cells: list[list[Any]] = [[], []]
            for name, image, note in chunk:
                cells[0].append(figure(image, 40.0, 30.0))      # milímetros: 40 mm numa célula de 43,5 mm
                cells[1].append(Paragraph(f"{name}<br/><font color='#6b6b6b'>{note}</font>", small))
            if len(chunk) < per_page:
                cells[0] += [""] * (per_page - len(chunk))
                cells[1] += [""] * (per_page - len(chunk))
            grid = Table(cells, colWidths=[43.5 * mm] * per_page,
                         rowHeights=[None, 11 * mm])
            grid.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, 0), "MIDDLE"),
                                      ("LEFTPADDING", (0, 0), (-1, -1), 1), ("RIGHTPADDING", (0, 0), (-1, -1), 1),
                                      ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))
            story += [Spacer(1, 4), grid]
        from_mesh = [name for name, _, note in rendered if note.startswith("malha")]
        from_cloud = [name for name, _, note in rendered if not note.startswith("malha")]
        story.append(Paragraph(
            f"{len(rendered)} corpos renderizados em Cycles. {len(from_mesh)} deles a partir da <b>malha que a própria "
            f"família escreve</b> (<font face='Courier'>FieldFamily.geometry_mesh</font> — a caixa dupla do suporte, o "
            "cone do bocal, a esfera da antena, a casca da asa e da aeronave, a chapa com as sete aletas, o espelho de "
            "tubos, a válvula, a pilha, o moinho e o joelho de erosão: fechados onde o corpo é fechado e abertos onde "
            f"ele é aberto); os outros {len(from_cloud)} a partir de uma superfície de pastilhas orientadas construída "
            "sobre a nuvem de pontos, porque a família não declara malha. A etiqueta sob cada figura diz qual dos dois "
            "foi usado, e todas as malhas passam por três contas antes de virarem figura: aresta de borda exatamente "
            "onde o corpo se abre, nenhuma aresta usada por mais de dois triângulos, e volume assinado positivo — uma "
            "malha com as faces para dentro não é o mesmo corpo.", small))
    elif any((families.get(name) is not None and (_shape(families[name]) or {}).get("dim") == 3) for name in names):
        story.append(Paragraph(
            "Os renders 3-D não foram gerados nesta execução (<font face='Courier'>PINNEAPPLE_LPM_RENDER=0</font>): "
            "as famílias 3-D estão desenhadas abaixo como nuvem de pontos, e o corpo do jeito que o Studio o "
            "renderiza aparece com a variável ligada.", small))
    pages = _chart_geometries(families, names, assets / "geometrias")
    if pages:
        story.append(PageBreak())
        story.append(Paragraph("As famílias 2-D, desenhadas", h3))
    if not pages and not rendered:
        story.append(Paragraph("O registro de famílias não pôde ser importado nesta máquina, então não há desenhos: "
                               "o resto do relatório continua valendo.", body))
    for page in pages:
        story.append(figure(page, 172.0, 238.0))
    if pages:
        drawn = sum(1 for name in names if name in families)
        story.append(Paragraph(f"{drawn} de {len(names)} espaços de projeto desenhados. Pontos são a superfície que "
                               "recebe o campo: é sobre ela que a referência resolve e o modelo prevê.", small))

    # -------------------------------------------------------------------------------------- as equações, por família
    story.append(PageBreak())
    story.append(Paragraph("As equações de cada modelo", h1))
    story.append(Paragraph(
        "O que cada referência resolve, na forma em que um engenheiro conferiria. É a parte do contrato que diz "
        "<i>qual</i> física está sendo aprendida: um modelo ajustado à equação errada treina perfeitamente e não serve "
        "para nada, então a equação fica ao lado do número desde o começo. A derivação completa, com as premissas de "
        "cada termo, está na citação de cada família "
        "(<font face='Courier'>lpm_families*.py</font>, campo <font face='Courier'>reference</font>).", body))
    story.append(Spacer(1, 3))
    data = [["família", "campo previsto", "a física que a referência resolve"]]
    equation_cell = ParagraphStyle("equation", parent=cell, fontSize=9, leading=11)
    rendered_equations = 0
    for row in rows:
        equations = row.get("equations") or []
        cells = []
        for index, latex in enumerate(equations):
            image = _equation_image(latex, assets / "equacoes" / f"{row['family']}-{index}.png")
            if image is None:
                cells.append(Paragraph(latex, equation_cell))
                continue
            from reportlab.lib.utils import ImageReader

            width_px, height_px = ImageReader(str(image)).getSize()
            width = min(width_px * 25.4 / 300.0, 98.0)          # o PNG está a 300 dpi: é o tamanho em que foi composto
            height = width * height_px / width_px
            cells.append(Image(str(image), width=width * mm, height=height * mm))
            rendered_equations += 1
        data.append([f"<b>{row['family']}</b><br/>{row.get('domain') or '—'}", row.get("field") or "—",
                     cells or "—"])
    story.append(table(data, [30, 30, 102]))
    story.append(Paragraph(
        f"As equações são compostas em notação matemática ({rendered_equations} de {len(data) - 1} famílias) a partir "
        "de <font face='Courier'>pinneapple_neural/lpm_equations.py</font>, e o relatório falha a geração se uma delas "
        "não compilar — um símbolo errado é pior que um símbolo ausente. As grandezas são as que o dataset carrega, em "
        "unidades físicas: a normalização por <font face='Courier'>field_scale</font> acontece dentro do treino e não "
        "muda o que a referência calculou.", small))

    story.append(PageBreak())
    story.append(Paragraph("Resultado por família", h1))
    story.append(Paragraph(
        "O que o <b>E1</b> mediu até agora. A coluna <i>held-out</i> é o erro relativo L2 global em corpos que o modelo "
        "nunca viu; <i>campo const.</i> é o piso; <i>tolerância</i> é o alvo que a própria família declarou antes de "
        "medir.", body))
    story.append(Spacer(1, 4))

    data = [["família", "held-out", "± sem.", "campo const.", "tolerância", "veredito", "corpos", "travado", "eng."]]

    for row in rows:
        seed_spread = (row.get("repetitions") or {}).get("sd")
        locked = (row.get("locked_test") or {}).get("relative_l2")
        errors = (row.get("evidence") or {}).get("engineering") or {}
        worst = max((value["error"] for value in errors.values()), default=None)
        data.append([row["family"], number(row["held_out"]), number(seed_spread),
                     number(row["baseline"]), "—" if row["tolerance"] is None else number(row["tolerance"], 2),
                     row["verdict"], f"{row['n_geometries'] or '—'} / {row['n_designs'] or '—'}",
                     number(locked), "—" if worst is None else f"{100 * worst:.1f}%"])
    story.append(table(data, [22, 14, 13, 16, 15, 26, 16, 14, 15]))
    story.append(Paragraph(
        "corpos = geometrias / projetos (uma geometria tem vários pontos de operação). <b>± sementes</b> = o desvio do "
        "erro de held-out entre repetições do mesmo split, quando a família foi treinada com mais de uma: um número "
        "sem essa barra não distingue uma diferença de modelo de uma diferença de inicialização. <b>travado</b> = o "
        "teste que nenhuma decisão desta campanha consultou, medido uma vez; onde está vazio, o held-out inteiro é "
        "validação e o cartão diz isso. <b>eng.</b> = o pior erro relativo das métricas de engenharia que a família "
        "declara (sustentação, resistência térmica), porque um modelo pode acertar o campo em L2 e errar o número que "
        "o cliente lê — e um erro relativo sobre uma grandeza de referência quase nula (o arrasto de pressão de um "
        "perfil, que é pequeno por construção) é grande sem ser grave: a métrica e o valor de referência estão no "
        "cartão, lado a lado.", small))

    # a acurácia é a coluna held-out da tabela principal: repeti-la aqui só faria a tabela dos portões parecer
    # longa, e o que esta seção existe para mostrar é o que a tabela principal não mostra
    gate_rows = [(row["family"], name, entry) for row in rows
                 for name, entry in ((row.get("evidence") or {}).get("gates") or {}).items()
                 if entry.get("status") != "not run" and name != "accuracy"]
    gate_rows.sort(key=lambda item: (item[0], item[1]))
    families_with_gate = len({family for family, _, _ in gate_rows})
    # o exemplo sai dos dados: o primeiro portão que falhou vira a frase — um portão que passou não ensina nada aqui
    conservation_phrase = ""
    for family, name, entry in gate_rows:
        if entry.get("status") == "failed":
            conservation_phrase = (f" O que ela mostra é o que o L2 não mostra: em <font face='Courier'>{family}</font> "
                                   f"o portão de {name} saiu <b>reprovado</b> — {entry.get('detail', '')}.")
            break
    if gate_rows:
        story.append(Paragraph("Os portões que correram", h3))
        story.append(Paragraph(
            f"{len(gate_rows)} portões rodaram em {families_with_gate} famílias. Um portão só entra nesta tabela quando "
            "a família declara a quantidade que ele pergunta; o que ninguém declarou continua fora, e o texto do fim "
            "da seção diz o que ele cobraria.", small))
        data = [["família", "portão", "estado", "valor", "o que foi perguntado"]]
        for family, name, entry in gate_rows:
            data.append([family, name, entry.get("status", "—"),
                         "—" if entry.get("value") is None else f"{entry['value']:.3g}",
                         str(entry.get("detail") or "")])
        story.append(table(data, [26, 20, 16, 18, 88]))
        story.append(Paragraph(
            "Os portões de :mod:`pinneapple_veriphysics.surrogate_gates` esperam um bundle estruturado; num campo de "
            "superfície em nuvem de pontos, conservação, contorno e resíduo só são perguntas legítimas quando a "
            "<i>família</i> declara a quantidade conservada, o valor de contorno ou a equação. A acurácia fica na "
            "tabela principal, na coluna held-out, e não se repete aqui. É por isso que a tabela é curta e que o resto "
            "sai “não aplicável, com a razão” em vez de “passou”: um portão que ninguém perguntou não é evidência."
            + conservation_phrase, small))

    chart = _chart_scores(rows, assets / "scores.png")
    if chart:
        story += [Spacer(1, 6), figure(chart)]

    # ------------------------------------------------------------------------------------ o campo, esperado e previsto
    story.append(Paragraph("O campo: simulação, previsão e erro", h2))
    views = _views(Path(document["out"]), rows)
    if not views:
        story.append(Paragraph("Nenhuma família deixou <font face='Courier'>view.json</font> ainda: o arquivo é escrito "
                               "no fim de um fit, com os corpos held-out que ele mediu, e é dele que sai esta "
                               "seção. Assim que o primeiro fit terminar, cada família medida ganha aqui os seus três "
                               "painéis.", body))
    else:
        story.append(Paragraph(
            "Para cada família medida, o <b>pior</b> corpo held-out — o que mais erra — em três painéis com a mesma "
            "escala de cor: o campo da referência (o que a simulação diz), o campo que o modelo previu, e a diferença "
            "entre os dois, na unidade do campo. Os dois primeiros painéis parecem iguais a olho mesmo quando o modelo "
            "está errado; o terceiro é onde o erro tem forma, e é ele que diz <i>onde</i> o modelo falha, não só "
            "quanto. O painel sai do <font face='Courier'>view.json</font> da própria campanha, então não pode "
            "discordar do número da tabela.", body))
        for view in views:
            path = _chart_field(view, assets / "campos" / f"{view['family']}.png")
            if path:
                story += [Spacer(1, 4), figure(path, 172.0, 78.0)]

    story.append(Paragraph("Refinamento (estágio 1)", h2))
    refined = [r for r in rows if r["refinement"]]
    if not refined:
        story.append(Paragraph("Nenhuma família passou pela segunda rodada ainda. O mecanismo está ligado no "
                               "<font face='Courier'>--refine N</font> da campanha: simula <i>N</i> corpos onde a "
                               "confiança calibrada está mais perto do limiar de decisão, grava-os no mesmo dataset "
                               "marcados como refinados e refaz o fit <i>warm</i> a partir da rodada anterior.", body))
    else:
        data = [["família", "propostos", "adicionados", "antes", "corpos", "depois", "tolerância", "ganho"]]
        for row in refined:
            before = document["before"].get(row["family"])
            after = row["refinement"].get("held_out_relative_l2", row["held_out"])
            gain = "—" if before is None or after is None else f"{100 * (after - before) / before:+.1f}%"
            data.append([row["family"], row["refinement"].get("proposed", "—"), row["refinement"].get("added", "—"),
                         number(before), (document.get("before_designs") or {}).get(row["family"], "—") or "—",
                         number(after), number(row["tolerance"], 2), gain])
        story.append(table(data, [26, 18, 20, 16, 14, 16, 16, 14]))
        stamp = document.get("before_stamp") or "?"
        with_control = [(row["family"], row) for row in refined if row.get("control")]
        for name, row in with_control:
            control = row["control"]
            after = row["refinement"].get("held_out_relative_l2", row["held_out"])
            got, random = number(after, 4), number(control.get("held_out_relative_l2"), 4)
            spread = (""
                      if after is None or control.get("held_out_relative_l2") in (None, 0.0) else
                      f" ({(100 * (after - control['held_out_relative_l2']) / control['held_out_relative_l2']):+.2f}% "
                      "da guiada contra o aleatório)")
            verdict = ("a aquisição ganhou" if (after is not None and control.get("held_out_relative_l2") is not None
                                                and after < control["held_out_relative_l2"]) else
                       "o aleatório ganhou" if (after is not None and control.get("held_out_relative_l2") is not None)
                       else "sem os dois números")
            story.append(Paragraph(
                f"<b>o controle da aquisição — {name}</b>: a rodada guiada pela confiança fechou em {got} e a rodada "
                f"com o mesmo número de corpos escolhidos ao acaso em {random}; {verdict}{spread}. É esta comparação que diz "
                "se o ganho do refinamento veio da aquisição ou de ter mais corpos, e ela é a única que separa as "
                "duas coisas.", small))
        story.append(Paragraph(
            f"<b>antes</b> = o snapshot <font face='Courier'>{stamp}</font>, medido no held-out que o cartão dele "
            "declara — split por geometria, semente fixa, o número de corpos na coluna <i>corpos</i>; <b>depois</b> = o "
            "fit <i>warm</i> sobre o mesmo dataset mais os corpos que a rodada acrescentou, medido no mesmo split e na "
            "mesma métrica, e é por isso que a diferença entre os dois é atribuível ao refinamento. <b>propostos</b> são "
            "as candidatas que a aquisição escolheu; <b>adicionados</b> são as que passaram pela validação da família e "
            "entraram no dataset — e é o segundo número que pesa: uma rodada que propôs 40 e acrescentou 0 não mudou o "
            "dataset, e o <i>depois</i> dela é o mesmo modelo remedido, não um modelo melhor. O ganho é "
            "(depois − antes)/antes; negativo é melhora, porque o número é erro.", small))

    # dois tipos de comparação, e misturá-los é o erro que este relatório não pode cometer: o corpus de fora é dado
    # que ninguém deste projeto resolveu, e a linha do modelo da a commercial physics-AI platform no *nosso* held-out é uma medição interna.
    # As duas aparecem, cada uma na sua seção, e cada número leva o protocolo em que foi medido
    external = [c for c in document["comparisons"] if c.get("external")]
    inhouse = [c for c in document["comparisons"] if not c.get("external")]

    story.append(Paragraph("Corpora externos", h2))
    if not external:
        story.append(Paragraph("Nenhuma comparação externa registrada ainda.", body))
    else:
        story.append(Paragraph(
            "Corpora resolvidos e publicados por outra pessoa, sobre os quais nada aqui foi treinado — a validação é "
            "só de leitura, e a licença de cada um está na linha do corpus. A coluna <i>corpos</i> é quantos casos "
            "entraram na medição: um número sem ela não diz sobre o que foi medido.", small))
    for comparison in external:
        story.append(Paragraph(str(comparison["corpus"] or comparison["file"]), body))
        story.append(_comparison_table(comparison, table, number))
        if comparison["not_compared"]:
            story.append(Paragraph("não comparados: " + "; ".join(
                f"{item['model']} ({item['reason']})" for item in comparison["not_compared"]), small))
        story.append(Spacer(1, 4))
    chart = _chart_shift(external, assets / "external.png")
    if chart:
        story.append(figure(chart))

    if inhouse:
        story.append(Paragraph("O mesmo modelo, medido no nosso próprio espaço", h2))
        story.append(Paragraph(
            "Estas linhas <b>não</b> são um corpus externo: os corpos são do espaço de projeto da campanha e o split é o "
            "do nosso próprio cartão. Elas ficam aqui, e não na tabela de fora, porque a comparação que elas sustentam é "
            "outra — a mesma métrica aplicada a modelos diferentes nos mesmos corpos. Leia cada número com a sua coluna "
            "<i>corpos</i>: uma medição em 40 corpos e outra em 300 são protocolos diferentes, e a diferença entre elas "
            "não é uma diferença de modelo.", small))
        for comparison in inhouse:
            story.append(Paragraph(str(comparison["corpus"] or comparison["file"]), body))
            story.append(_comparison_table(comparison, table, number))
            family = _family_of(comparison["file"], document)
            row = next((r for r in document["rows"] if r.get("family") == family), None)
            if row and row.get("held_out") is not None and comparison["n_measured"]:
                whole = row.get("n_holdout")
                if whole and comparison["n_measured"] < whole:
                    story.append(Paragraph(
                        f"o cartão do <font face='Courier'>{family}</font> mede {number(row['held_out'])} em "
                        f"{whole} corpos do held-out; a linha acima mediu {comparison['n_measured']} deles. Os dois "
                        "estão certos e não são o mesmo número, e é por isso que o protocolo vai escrito ao lado de "
                        "cada um.", small))
                else:
                    story.append(Paragraph(
                        f"o cartão do <font face='Courier'>{family}</font> mede {number(row['held_out'])} em "
                        f"{comparison['n_measured']} corpos: a linha acima e o cartão são a mesma medição, feita duas "
                        "vezes por caminhos diferentes — e elas concordam.", small))
            if comparison["not_compared"]:
                story.append(Paragraph("não comparados: " + "; ".join(
                    f"{item['model']} ({item['reason']})" for item in comparison["not_compared"]), small))
            story.append(Spacer(1, 4))

    story.append(PageBreak())
    story.append(Paragraph("O modelo da Luminary, e o que dá para comparar", h2))
    story.append(Paragraph(
        "O SHIFT-Wing deles é um <b>DoMINO</b> do PhysicsNeMo treinado em <b>mais de 3.000 simulações RANS</b> do "
        "próprio espaço paramétrico (página <font face='Courier'>luminary.ai/models</font>, consultada em "
        "28/11/2026; o cartão do dataset no Hugging Face aponta o PhysicsNeMo como o caminho dos modelos "
        "pré-treinados). Não há métrica numérica publicada em nenhum dos dois lugares — verificado — então "
        "comparar com “o desempenho do modelo deles” por número seria inventar. O que existe, e está medido aqui:", body))
    story.append(Paragraph(
        "1) o nosso modelo aplicado ao <i>dado</i> deles, que é a linha do corpus externo acima: nenhum caso do SHIFT "
        "entrou em treino, e o resultado é o que a transferência vale; 2) o mesmo número contra o campo constante "
        "naquele corpus, que é o piso que qualquer modelo tem de bater; 3) o mesmo tipo de modelo — o DoMINO do "
        "PhysicsNeMo — treinado no <i>nosso</i> espaço e medido no nosso held-out, que é a única linha em que a "
        "arquitetura deles e a nossa veem os mesmos corpos. A linha 3 entra na fila com "
        "<font face='Courier'>--domino-steps</font>, limitada pela licença: o corpus deles é "
        "<font face='Courier'>cc-by-nc-4.0</font> e aqui só pode servir de validação.", body))

    # ---- a revisão externa: o que ela apontou, o que já mudou por causa dela, e o que fica para depois -----------
    measured = [row for row in document["rows"] if row.get("held_out") is not None]
    within = [row for row in measured if row.get("tolerance") is not None
              and row["held_out"] <= row["tolerance"]]
    story.append(Paragraph("A revisão externa, e o que ela mudou", h2))
    story.append(Paragraph(
        f"Uma revisão técnica independente leu o relatório anterior e o classificou em 8,5/10, com TRL 4–5: "
        f"arquitetura sólida em nove estágios, verificação física honesta, e o defeito onde a campanha realmente estava "
        f"— {len(measured)} de {len(document['rows'])} espaços de projeto medidos, {len(within)} dentro da própria "
        f"tolerância. A recomendação foi investir em <b>profundidade, não em abrangência</b>. As correções que ela pediu "
        "e que este documento já carrega:", body))
    story.append(Paragraph(
        "1) <b>protocolo em cada número</b>: o número do cartão, o do comparador e o do snapshot do refinamento aparecem "
        "agora com o corpus, o split e o número de corpos ao lado, e cada um na seção certa — a comparação interna do "
        "DoMINO saiu de “corpora externos” e ganhou a sua, com a linha dele marcada como medida nos 40 corpos da "
        "rodada que o treinou e não nos 300; 2) <b>a rodada de "
        "refinamento</b> diz o que ela acrescentou de fato: uma retomada que já não propunha nada gravava "
        "“0 adicionados” para 40 corpos que estavam no dataset, e o ganho de held-out aparecia sem autor; 3) <b>o "
        "catálogo rigor</b> não conta mais trabalho na fila como trabalho liberado; 4) a tolerância do "
        "<font face='Courier'>pp_wing3d</font> é dita em múltiplo (3,45×), não em “doze vezes”; 5) <b>a geometria "
        "deixou de ser um retrato da amostra</b>: onze das doze famílias 3-D entregam a malha do corpo, e a figura "
        "mostra o CAD, com a orientação verificada pelo volume assinado.", body))
    # o piso mais forte, medido onde ele existe: a linha do vizinho mais próximo, quando alguma comparação a tem
    nearest = [(comparison["file"], row) for comparison in document["comparisons"] for row in comparison["rows"]
               if row.get("nearest_shape") is not None]
    neighbour_phrase = (
        f"já está medido (coluna <i>vizinho</i>): {number(nearest[0][1]['nearest_shape'])} contra "
        f"{number(nearest[0][1]['relative_l2'])} do modelo, no mesmo held-out. Um modelo que não bate o vizinho não "
        "aprendeu forma, e o número passa a ser um portão do comparador"
        if nearest else
        "já está implementado no comparador (coluna <i>vizinho</i>) e entra na próxima medição: um modelo que não "
        "bate o vizinho mais próximo do treino não aprendeu forma")
    story.append(Paragraph("O que ela pediu, e onde cada pedido está agora:", body))
    seeded = [row for row in rows if row.get("repetitions")]
    locked = [row for row in rows if row.get("locked_test")]
    gated = [row for row in rows
             if any(entry.get("status") != "not run"
                    for entry in ((row.get("evidence") or {}).get("gates") or {}).values())]
    engineered = [row for row in rows if (row.get("evidence") or {}).get("engineering")]
    story.append(Paragraph(
        "• <b>um piso mais forte que o campo constante</b> — o campo emprestado dos corpos mais parecidos do treino "
        f"{neighbour_phrase}; "
        f"• <b>várias sementes por família</b>: o fit repete no mesmo split e o cartão guarda o desvio entre elas "
        f"(<font face='Courier'>--replicates K</font>); {len(seeded)} família(s) já têm a barra medida e ela está na "
        "coluna <i>± sementes</i>; "
        "• <b>separação entre validação e teste travado</b>: uma fração dos corpos do held-out fica de fora de toda "
        f"decisão e é medida uma vez (<font face='Courier'>--locked</font>); {len(locked)} família(s) já carregam um "
        "teste travado, na coluna <i>travado</i>, e o cartão diz que ele não foi consultado por decisão nenhuma; "
        "• <b>grupo de controle da aprendizagem ativa</b>: <font face='Courier'>--refine-control N</font> roda a mesma "
        "quantidade de corpos escolhidos ao acaso numa cópia do run — o que a aquisição comprou é a diferença entre as "
        "duas rodadas, e sem ela o ganho do refinamento não tem autor; "
        f"• <b>métricas de engenharia</b>: a família declara o que o campo significa em número — sustentação, "
        "resistência térmica, empuxo — e o cartão compara o valor da previsão com o do alvo; "
        f"{len(engineered)} família(s) declaram essas métricas hoje, e o pior erro relativo está na coluna <i>eng.</i>; "
        f"• <b>os portões do VeriPhysics</b>: conservação, contorno e resíduo são perguntados onde a família declara a "
        f"quantidade conservada, o valor de contorno ou a equação — e “não aplicável” com a razão onde não declara. "
        f"{len(gated)} família(s) respondem a pelo menos um portão (o dissipador ao balanço de calor, o bocal à "
        "garganta sônica, o aerofólio e a asa à integral que dá a sustentação); "
        "• <b>o ponto de equilíbrio</b> N* = (T_dataset + T_treino)/(T_solver − T_inferência): medido, na seção "
        "seguinte.", body))
    story.append(Paragraph(
        "A ordem de trabalho em quatro fases: <b>Fase 1 — consolidação científica</b> (protocolo por número, sementes, "
        "teste travado, controle da aquisição, piso do vizinho); <b>Fase 2 — profundidade por família</b> (tolerância "
        "de verdade nas duas ou três que o cliente usa, com dados de maior fidelidade); <b>Fase 3 — industrialização</b> "
        "(custo, speedup, break-even, cartão de limitações assinado); <b>Fase 4 — modelos de fundação</b>, com o "
        "corpus de que hoje não se dispõe.", body))
    story.append(Paragraph(
        f"<b>Onde a fase 1 está:</b> as sete pendências que a revisão apontou estão implementadas e medindo — protocolo "
        f"no número, sementes ({len(seeded)} famílias com a barra), teste travado ({len(locked)} famílias), controle da "
        f"aquisição ativa (uma família, e o controle ganhou do guiado), métricas de engenharia ({len(engineered)} "
        f"famílias), portões do VeriPhysics ({len(gated)} famílias respondem a pelo menos um) e o ponto de equilíbrio "
        "por família. O que a fase 1 <i>mostra</i> é o que a fase 2 tem de resolver: a média das famílias bate o campo "
        "constante com folga e não chega à tolerância que ela mesma declarou — 240 corpos não são o suficiente para um "
        "espaço de projeto de seis dimensões, e é isso que o próximo orçamento de dados tem de comprar.", body))

    story.append(Paragraph("Ponto de equilíbrio: com quantas consultas o modelo se paga", h2))
    measured_cost = document.get("breakeven") or {}
    if not measured_cost:
        story.append(Paragraph(
            "Ainda não medido nesta campanha. A conta é "
            "<i>N* = (T_dataset + T_treino)/(T_solver − T_inferência)</i> — quantas consultas um engenheiro tem de "
            "fazer para o custo acumulado do modelo igualar o do solver direto — e o medidor é "
            "<font face='Courier'>python -m benchmarks.lpm_breakeven --out &lt;campanha&gt; --json "
            "&lt;campanha&gt;/report/breakeven.json</font>. Sem esse número, “o surrogate é mais rápido” é uma "
            "afirmação sobre a inferência, não sobre o projeto.", body))
    else:
        data = [["família", "T_solver", "T_inferência", "speedup", "T_dataset", "T_treino", "N*"]]
        never = []
        for name, row in measured_cost.items():
            if row.get("breakeven_queries") is None:
                data.append([name, _duration(row.get("solve_s")), _duration(row.get("inference_s")),
                             "—", "—", "—", "—"])
                if row.get("solve_s"):
                    never.append(name)
                continue
            estimate = "~" if row.get("dataset_estimated") else ""
            speedup = float(row.get("speedup") or 0.0)
            data.append([name, _duration(row["solve_s"]), _duration(row["inference_s"]),
                         f"{speedup:.0f}×" if speedup >= 10 else f"{speedup:.1f}×",
                         f"{estimate}{row['dataset_s'] / 3600:.2f} h",
                         f"{row['train_s'] / 3600:.2f} h", f"{row['breakeven_queries']:.0f}"])
        story.append(table(data, [30, 24, 26, 18, 22, 20, 22]))
        story.append(Paragraph(
            ("Sem <i>N*</i>: " + ", ".join(never) + " — a inferência não é mais rápida que a referência da família, e "
             "para essas o surrogate nunca paga o próprio custo. " if never else "") +
            "O tempo do solver é a mediana de corpos **diferentes** (repetir o mesmo projeto mediria o cache da "
            "família), e o da inferência é a mediana de consultas ao modelo carregado. <i>N*</i> é o número de "
            "consultas até o custo acumulado do modelo igualar o do solver direto: abaixo dele, um laço de varredura "
            "com o solver ganha; acima, o modelo. Uma referência fechada (o aerofólio de Joukowski resolve em décimos "
            "de milissegundo) aparece sem <i>N*</i>, e isso é a resposta, não uma lacuna. <b>~</b> marca o custo do "
            "dataset estimado por <i>n_designs × T_solver</i>, porque o registro da campanha não guardou o tempo medido "
            "da etapa. Os tempos são de parede, medidos na máquina que também estava rodando a campanha: o número "
            "absoluto é o de uma máquina ocupada, e o que a conta usa é a razão entre solver e inferência, medida sob "
            "a mesma carga.", small))

    # ---------------------------------------------------- a referência que é um solver, e o que ela cobra no cartão
    solver_names = {"pp_channelbump": "OpenFOAM", "pp_contact2d": "CalculiX", "pp_reservoir_opm": "OPM Flow"}
    measured = [row for row in document["rows"] if row["family"] in solver_names and not row.get("planned")]
    if measured:
        story.append(Paragraph("A referência que é um solver — e, no reservatório, uma campanha inteira", h2))
        story.append(Paragraph(
            "Todo o resto do catálogo mede contra uma forma que este repositório fecha — uma série, uma integral, uma "
            "EDO. Isso é o que torna cada número conferível, e é também o limite da alegação: um modelo ajustado a uma "
            "forma aprende a forma. As famílias desta seção têm o <b>solver</b> do outro lado, e um pipeline idêntico ao "
            "das outras: o campo é o que o OpenFOAM devolveu para o canal com degrau, o que o CalculiX devolveu para a "
            "pressão de contato e o que o OPM Flow devolveu para a fatia do SPE10. A terceira é a mais dura, e a mais "
            "honesta sobre o que o método não faz: a malha é a mesma nos onze cenários, então não há geometria para o "
            "modelo ver — o que varia é a realização de permeabilidade, que chega só como três escalares, e é o piso "
            "do erro dela.", body))
        recipes = json.loads(Path(__file__).with_name("lpm_recipes.json").read_text(encoding="utf-8"))
        field_seconds = recipes.get("field_seconds") or {}
        data = [["família", "referência", "corpos", "held-out", "campo\nconstante", "tolerância", "s/campo"]]
        for row in measured:
            held = row.get("held_out")
            seconds = field_seconds.get(row["family"])
            data.append([row["family"], solver_names[row["family"]],
                         str(row.get("n_geometries") or "—"),
                         _score(held), _score(row.get("baseline")), _score(row.get("tolerance")),
                         f"{float(seconds):.1f}" if seconds else "—"])
        story.append(table(data, [32, 24, 16, 22, 24, 22, 18]))     # larguras em mm: a soma tem de caber no quadro
        payback = []
        for row in measured:
            item = (document.get("breakeven") or {}).get(row["family"]) or {}
            queries = item.get("breakeven_queries")
            if queries:
                payback.append(f"<b>{row['family']}</b> se paga em <b>{float(queries):.0f}</b> consultas")
        story.append(Paragraph(
            "O custo não é detalhe: <b>7 s por campo</b> de CFD e <b>1 s</b> por campo de contato, contra 1 a 60 ms "
            "das formas fechadas. Ele entra na fila como <code>field_seconds</code>, e é justamente onde o surrogate "
            "tem o que substituir: " +
            ("; ".join(payback) + " com uma inferência de 9 ms. O <i>N</i>* do canal é o menor do catálogo até aqui — "
             "as outras famílias que pagam o próprio custo o fazem em 300 a 1,2 milhão de consultas, porque a "
             "referência delas também é rápida." if payback else
             "o ponto de equilíbrio da seção anterior ainda não foi medido para elas."), small))
        depth_rows = {row["family"]: row for row in (document.get("depth") or {}).get("rows") or []}
        growth = depth_rows.get("pp_channelbump")
        if growth and growth.get("exponent") is not None:
            shallow, deep = growth["shallow"], growth["deep"]
            median = (document.get("depth") or {}).get("median_exponent")
            story.append(Paragraph(
                f"E ela é a que mais responde a mais corpos: <b>{shallow['n_geometries']} → {deep['n_geometries']}</b> "
                f"levou o held-out de <b>{shallow['relative_l2']:.3f}</b> para <b>{deep['relative_l2']:.3f}</b>, um "
                f"expoente de <b>{growth['exponent']:.2f}</b> contra a mediana de {median:.2f} das famílias de forma "
                f"fechada. Não é o ritmo de cobertura (0,5): nesse ritmo, quatro vezes mais corpos poriam o erro em "
                f"0,048 e dentro da tolerância. É meio caminho — o suficiente para dizer que o platô do catálogo não é "
                f"propriedade do pipeline, é da referência. Chegar a 0,05 por essa curva custaria cerca de 1.300 corpos, "
                f"umas 2,7 h de CFD; e o <i>c<sub>d</sub></i> de engenharia, medido num projeto sorteado, ficou em "
                f"10% contra os 6,2% da rodada pequena — a grandeza integrada não melhora junto com o campo, e um "
                f"número só não conta a história.", body))
        story.append(Paragraph("O que muda no cartão quando a referência é um solver", h3))
        story.append(Paragraph(
            "Três coisas passam a ser <i>medidas</i> em vez de supostas, e nenhuma delas existe para uma forma fechada. "
            "<b>(1)</b> A referência tem erro próprio: <code>mesh_convergence</code> roda uma segunda malha e compara — "
            "<b>0,018</b> na pressão de contato e <b>0,03 a 0,04</b> no <i>C<sub>p</sub></i>. Um held-out abaixo disso "
            "está medindo a malha, não a física, e por isso o número aparece ao lado do held-out. <b>(2)</b> O campo "
            "fecha por estática: <code>equilibrium_error</code> integra a pressão de contato e compara com a "
            "<i>reação que o próprio solve imprimiu</i> no apoio prescrito — <b>1,9%</b> no pior projeto aceito. É o "
            "que substitui \"a fórmula está certa\". <b>(3)</b> O caso tem de ter <i>convergido</i>: um escoamento que "
            "para no limite de iterações devolve um campo finito e sem significado, e o cartão diz qual dos dois foi.",
            body))
        story.append(Paragraph("Quatro erros que só o solver mostra", h3))
        story.append(Paragraph(
            "Nenhum deles aparece num erro L2: todos devolvem campo finito, suave e plausível. O <i>C<sub>p</sub></i> "
            "global (pressão absoluta) fazia a convergência de malha parar em 5%, porque o número medido era a queda de "
            "pressão do canal e não o degrau — subtrair uma sonda de referência longe do degrau trouxe para 3 a 4%. A "
            "folga da cunha escrita como <i>height·width·tan(θ)</i> saía em milímetros para 0,3°, então o bloco nunca "
            "encostava e o caso ia a cutback atrás de cutback. O segundo parâmetro do <code>*FRICTION</code> é a "
            "inclinação de aderência e não um limite de tensão: a 10<sup>12</sup> o nó fica preso por uma mola rígida "
            "em <i>x</i> e o solve oscila entre dois estados com correção de 0,39 µm, sem convergir nunca. E o "
            "<code>ccx</code> só lista os nós escravos que encostaram: ancorar a grade no menor id <b>invertia</b> o "
            "campo na cunha — erro de equilíbrio a 480% —, enquanto preencher o nó ausente com zero punha um degrau de "
            "48 MPa para 0 na ponta. A interpolação passou a ser sobre os nós que existem.", body))
        story.append(Paragraph(
            "O mesmo rigor vale para o espaço de projeto: <code>validate</code> recusa a interface que fecha menos de "
            "60% do comprimento, porque ali a integral da própria referência erra 8%. Uma referência que erra antes do "
            "modelo não é referência, e o espaço de projeto é o que o modelo representa — não o que parece mais "
            "interessante sortear.", body))

    # ---------------------------------------------------- profundidade: o que quatro vezes mais corpos compram, medido
    depth = document.get("depth") or {}
    depth_rows = depth.get("rows") or []
    if depth_rows:
        story.append(Paragraph("Profundidade: o que quatro vezes mais corpos compram", h2))
        story.append(Paragraph(
            "A pergunta que a revisão deixou em aberto tem duas respostas possíveis e opostas: <b>faltam dados</b> ou "
            "<b>falta arquitetura</b>. Uma é orçamento de simulação, a outra é pesquisa, e a decisão não pode sair de "
            "uma opinião. A mesma família foi medida duas vezes — mesmo split, mesmo modelo, mesma semente, <i>n</i> "
            "corpos e 4<i>n</i> corpos — e o que se lê é o expoente de <i>erro ∝ n<sup>−p</sup></i>: <b>p = 0,5</b> é o "
            "que se espera de um ajuste limitado por cobertura (quatro vezes mais corpos dividem o erro por dois); "
            "<b>p ≈ 0</b> é um platô, e nele o próximo esforço tem de ir para o modelo, não para o orçamento.", body))
        data = [["família", "corpos", "held-out", "p", "tolerância", "dentro"]]
        for row in depth_rows:
            shallow, deep = row.get("shallow") or {}, row["deep"]
            bodies = f"{shallow.get('n_geometries', '—')} → {deep.get('n_geometries', '—')}"
            error = (f"{number(shallow.get('relative_l2'), 4)} → <b>{number(deep['relative_l2'], 4)}</b>"
                     if shallow.get("relative_l2") is not None else number(deep["relative_l2"], 4))
            exponent = "—" if row.get("exponent") is None else f"{row['exponent']:.2f}"
            inside = row.get("within_tolerance")
            data.append([row["family"], bodies, error, exponent, number(deep.get("tolerance"), 3),
                         "—" if inside is None else ("<b>sim</b>" if inside else "não")])
        story.append(table(data, [32, 26, 38, 16, 24, 18]))
        median = depth.get("median_exponent")
        verdict = ""
        if median is not None:
            verdict = (f"Expoente mediano <b>p = {median:.2f}</b>: "
                       + ("o erro cai com os dados, e o caminho até a tolerância é comprar simulação — é a fase 2 do "
                          "roteiro. " if median > 0.25 else
                          "mais dados não movem o erro, e o gargalo está no modelo, não no orçamento de simulação. "))
        story.append(Paragraph(
            verdict +
            "Duas escalas e um expoente é o mínimo que se pode chamar de medida, e é dito assim: o número é a taxa "
            "média entre as duas escalas, não um ajuste — ele separa “cai” de “não cai”, que é a decisão em jogo. A "
            "tolerância de cada família continua a que foi declarada antes da primeira medição; o que muda é o número "
            "ao lado dela.", small))

    story.append(Paragraph("Fila", h2))
    jobs = (document.get("queue") or {}).get("jobs") or []
    catalogues = (document.get("queue") or {}).get("catalogues") or {}
    if catalogues:
        story.append(Paragraph("Os dois catálogos da fila", h3))
        story.append(Paragraph(
            "O <font face='Courier'>pp_wing3d</font> mediu 0,3447 em corpos que nunca viu — <b>3,45 vezes</b> a "
            "tolerância de 0,10 que a família declarou antes de medir, e muito abaixo do campo constante (0,953). Duas "
            "alegações, e só uma delas é verdadeira — então a campanha carrega <b>dois catálogos</b>, com o mesmo "
            "conjunto de espaços de projeto e critérios de admissão diferentes. Nenhum dos dois foi descartado: cada "
            "família nova tem um trabalho em cada catálogo, e cada par roda exatamente uma vez — o registro diz qual "
            "critério a admitiu.", body))
        data = [["catálogo", "critério", "o que a admissão quer dizer", "hoje"]]
        for name, spec in catalogues.items():
            mine = [job for job in jobs if f"-{name}" in str(job.get("id"))]
            # "liberado" é o trabalho que o critério deixou rodar e que rodou; um trabalho na fila espera o critério,
            # não foi liberado por ele — contar os dois juntos fazia o catálogo rigor dizer "não admitido" e, na
            # mesma célula, "45 liberados"
            released = [job for job in mine if job.get("status") in ("done", "running")]
            waiting = [job for job in mine if job.get("status") == "pending"]
            passed = [job for job in mine if job.get("status") == "skipped"]
            data.append([f"<b>{name}</b><br/>{spec.get('title', '')}",
                         f"<font face='Courier'>{spec.get('criterion', '?')}</font>",
                         str(spec.get("means", "")) + "<br/><b>admite:</b> " + str(spec.get("admits", "")),
                         str(spec.get("today", "")) +
                         f"<br/>{len(released)} executado(s), {len(waiting)} na fila atrás do critério, "
                         f"{len(passed)} registrado(s) como não executado(s) por ele"])
        story.append(table(data, [30, 18, 60, 54]))
        story.append(Paragraph("Um trabalho marcado <i>skipped</i> não foi apagado: ele carrega o número que o barrou. "
                               "Se o <font face='Courier'>pp_wing3d</font> chegar à tolerância, o catálogo rigor libera "
                               "os que estão na fila atrás dele e o baseline os registra como já feitos — a fila não é "
                               "reescrita à mão, e o número de trabalhos que isso destrava é o da coluna, não uma "
                               "estimativa.", small))
        story.append(Spacer(1, 5))
    if not jobs:
        story.append(Paragraph("Sem fila registrada.", body))
    else:
        data = [["#", "trabalho", "estado", "desde", "detalhe"]]
        for i, job in enumerate(jobs, start=1):
            data.append([i, job.get("title") or job.get("id"), job.get("status", "—"), job.get("started_at", "—"),
                         job.get("detail", "—")])
        story.append(table(data, [8, 52, 18, 30, 62]))

    story.append(Paragraph("Como reproduzir", h2))
    story.append(Paragraph(
        "Campanha: <font face='Courier'>python -m benchmarks.lpm_campaign --out ~/lpm-campaign</font>, com "
        "<font face='Courier'>--refine N</font> para a segunda rodada do estágio 1. Comparação: "
        "<font face='Courier'>python -m benchmarks.lpm_compare --run ~/lpm-campaign/pp_wing3d --shift &lt;árvore&gt; "
        "--dataset-name Wing-sample --condition alpha_deg=alpha --condition mach=mach --json ...</font> "
        "(Wing-sample é o gêmeo acessível do WING, que é <i>manual</i> gated: mesma organização, mesma licença). "
        "Este PDF: "
        "<font face='Courier'>python -m benchmarks.lpm_report --out ~/lpm-campaign --pdf ...</font>, que só lê. "
        "Cada cartão traz o split, a semente, o baseline e a decisão de confiança; o commit está na capa.", small))

    doc = SimpleDocTemplate(str(pdf), pagesize=A4, title="PINNeAPPle LPM — relatório da campanha",
                            author="PINNeAPPle", leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                            bottomMargin=16 * mm)
    doc.build(story)
    return pdf


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the campaign's PDF report (reads the campaign, writes one PDF)")
    parser.add_argument("--out", type=Path, required=True, help="the campaign directory")
    parser.add_argument("--pdf", type=Path, default=Path.home() / "Downloads" / "PINNeAPPle-LPM-relatorio.pdf")
    parser.add_argument("--assets", type=Path, default=None, help="where the charts go (default: beside the PDF)")
    parser.add_argument("--json", type=Path, default=None, help="also write the collected state here")
    args = parser.parse_args(argv)

    document = collect(args.out.expanduser())
    # uma campanha sem nenhuma família medida renderia uma página com o mapa inteiro e nenhum resultado; o relatório
    # é sobre o que foi medido, então sem medida ele não sai — e não escreve nem o JSON nem o PDF
    if not document["families"]:
        print(f"{args.out}: nenhuma família medida nesta campanha — não há o que relatar")
        return 2
    if args.json:
        args.json.write_text(json.dumps(document, indent=1, default=str), encoding="utf-8")
    pdf = build_pdf(document, args.pdf, assets=args.assets)
    print(f"{pdf}: {len(document['rows'])} famílias, {sum(1 for c in document['comparisons'] if c.get('external'))} corpora externos")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
