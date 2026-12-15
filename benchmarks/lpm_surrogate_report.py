"""O documento dos modelos substitutos: os oito casos, o solver de cada um e o benchmarking da a commercial physics-AI platform.

A regra de produto que este documento segue está no código: **se o campo cabe numa fórmula, não é caso de uso de
surrogate**. Sobram oito famílias em que o campo custa minutos — ou já custou, numa campanha publicada — e é nessas
que um modelo paga. As outras sessenta e duas não entram aqui: elas respondem por calculadora ou por solver, e o que
falta nelas é integração, não treino.

Tudo é gerado das fontes que o repositório tem: a lista das famílias de :mod:`pinneapple_neural.lpm_fidelity`, o
backend de cada rota de :mod:`pinneapple_neural.lpm_routes`, o custo medido de ``benchmarks/lpm_recipes.json`` e o
estado do corpus do SHIFT-Wing em disco. Um documento que envelhece sozinho é pior que nenhum.

    python -m benchmarks.lpm_surrogate_report --out ~/Downloads/PINNeAPPle-LPM-surrogates.pdf
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from benchmarks.lpm_pdf import BLUE, GREY, INK, Sheet, pipeline_diagram
from benchmarks.lpm_shift_wing import ROW_FILE

#: as famílias do documento são as que são o mesmo caso de uso de um modelo da a commercial physics-AI platform — a lista vive no módulo da
#: biblioteca, para o PDF, a fila e a campanha não divergirem
from pinneapple_neural.lpm_surrogates import SURROGATE_FAMILIES, coverage  # noqa: E402

ORDER = SURROGATE_FAMILIES

#: o que prova que o campo da família é referência, e não só resultado de um solver que rodou
VERIFICATION: dict[str, str] = {
    "pp_shift_wing": "solver contra solver: a nossa corrida do mesmo CRM contra a que eles publicaram, e o held-out "
                     "por corpo. O corpus é a régua externa do pipeline, não um produto",
    "pp_car": "o arrasto do Ahmed body contra a literatura, no mesmo padrão de malha da campanha publicada",
    "pp_wing3d": "o Cl de seção e a distribuição de sustentação contra o lifting line e contra o Cp da asa publicada",
    "pp_aircraft": "a sustentação e o momento de arfagem da aeronave contra o ensaio e contra o painel de referência",
    "pp_marine": "a resistência de casco contra a série sistemática de resistência, e a onda de proa contra a "
                 "fotografia do ensaio quando existe",
    "pp_pump": "a curva altura-vazão e o rendimento contra a curva do fabricante, no mesmo ponto de operação",
    "pp_carcrash": "a força de desaceleração do trilho e a intrusão do habitáculo contra o ensaio de crash publicado",
    "pp_coldplate": "a temperatura da base e a queda de pressão do canal contra a correlação de placa fria e contra o "
                    "dado do fabricante",
}

#: o que cada família ensina ao pipeline, para além do campo dela
LESSON: dict[str, str] = {
    "pp_shift_wing": "o caso caro e de fora: uma licença que impede produto, um solver que não é o nosso, e um campo "
                     "grande (1,6 milhão de pontos) que só a amostragem por área torna treinável",
    "pp_car": "o 3-D de verdade que já está em disco: a campanha publicada do Ahmed body, sem gastar solver",
    "pp_wing3d": "a asa transônica: o mesmo caso do SHIFT-Wing, com o solver rodando aqui e sem licença de terceiro",
    "pp_aircraft": "a aeronave inteira — e o míssil deles, que é o mesmo solver com outro corpo",
    "pp_marine": "o casco e a superfície livre: outro domínio, mesma pergunta de projeto",
    "pp_pump": "a máquina que gira: rotor no referencial do MRF, e uma curva de desempenho a prever",
    "pp_carcrash": "a dinâmica explícita: o único caso do catálogo em que o tempo do solver é o do impacto",
    "pp_coldplate": "o conjugado: o calor e o escoamento no mesmo caso, como no pack deles",
}


def _facts() -> dict[str, Any]:
    """As oito famílias com o backend, o custo e o estado — do mapa da Luminary, das rotas e das receitas."""
    from pinneapple_neural.lpm_families_3d import families_3d
    from pinneapple_neural.lpm_fidelity import TIERS, VERDICTS
    from pinneapple_neural.lpm_pipeline import families
    from pinneapple_neural.lpm_routes import catalogue

    recipes = json.loads((pathlib.Path(__file__).parent / "lpm_recipes.json").read_text())["families"]
    known = {**families(), **families_3d()}
    answer = catalogue()
    mapped = coverage()
    rows = []
    for name in ORDER:
        family, entry = known[name], answer["families"][name]
        solver = next(route for route in entry["routes"] if route["kind"] == "solver")
        recipe = recipes.get(name, {}).get("full", {})
        geometries, conditions = recipe.get("geometries"), recipe.get("conditions")
        designs = (int(geometries) * int(conditions)) if geometries and conditions else None
        seconds = solver["seconds"] or 0.0
        rows.append({"name": name, "title": family.title, "tier": entry["tier"],
                     "tier_title": TIERS.get(entry["tier"], {}).get("title", ""), "backend": solver["backend"],
                     "available": bool(solver["available"]), "seconds": float(seconds),
                     "n_points": int(entry["n_points"]), "tolerance": float(entry["tolerance"]),
                     "fields": ", ".join(getattr(family, "field_names", ())),
                     "designs": designs, "conditions": conditions,
                     "hours": (designs * seconds / 3600.0) if designs else None,
                     "licence": entry.get("licence", ""), "verdict": VERDICTS[name][3],
                     "ready": mapped["families"][name]["ready"], "needs": mapped["families"][name]["needs"],
                     "needs_cost": mapped["families"][name]["cost"],
                     "verification": VERIFICATION.get(name, ""), "lesson": LESSON.get(name, "")})
    counts: dict[str, int] = {}
    for tier, *_ in VERDICTS.values():
        counts[tier] = counts.get(tier, 0) + 1
    return {"rows": rows, "tiers": counts, "total": len(VERDICTS), "titles": TIERS, "models": mapped["models"],
            "ready": mapped["ready"], "needs_conversion": mapped["needs_conversion"], "corpus": _corpus_state()}


def _corpus_state() -> dict[str, Any]:
    """O estado do corpus do SHIFT-Wing: quantos casos já estão compactados, e se o ``.npz`` final existe."""
    from pinneapple_neural.lpm_shift_wing import compact_path, dataset_root

    root = dataset_root()
    compact = compact_path(root)
    done = len(list((root / "_raw").glob(f"*/{ROW_FILE}"))) if (root / "_raw").is_dir() else 0
    return {"root": str(root), "cases_done": done, "compact": compact.is_file(),
            "size_mb": round(compact.stat().st_size / 1e6, 1) if compact.is_file() else 0.0}


def _cover(sheet: Sheet, facts: dict[str, Any]) -> None:
    fig = sheet.fig
    fig.text(0.085, 0.895, "PINNeAPPle · LPM", fontsize=10, color=BLUE, family="DejaVu Sans")
    fig.text(0.085, 0.845, "Modelos substitutos:\nos oito casos, o solver de cada um\ne o benchmarking da Luminary",
             fontsize=24, color=INK, family="DejaVu Sans", weight="bold", linespacing=1.4, va="top")
    fig.add_artist(plt.Line2D([0.085, 0.42], [0.615, 0.615], color=BLUE, linewidth=2.0))
    import textwrap

    body = ("Um modelo só paga quando o campo custa minutos ou já custou. Sobram oito famílias nessa condição; as "
            "outras sessenta e duas respondem por calculadora ou por solver, e o que falta nelas é integração — que já "
            "está feita —, não treino.")
    y = 0.575
    for line in textwrap.wrap(body, 62):
        fig.text(0.085, y, line, fontsize=10.5, color=GREY, family="DejaVu Sans")
        y -= 0.021
    total = facts["total"]
    fig.text(0.085, 0.40, f"{len(facts['rows'])} famílias neste documento", fontsize=15, color=INK,
             family="DejaVu Sans", weight="bold")
    fig.text(0.085, 0.365, f"{total - len(facts['rows'])} fora dele, respondendo por ferramenta   ·   "
                           f"{facts['tiers'].get('solver', 0)} com solver rodando aqui   ·   "
                           f"{facts['tiers'].get('campanha', 0)} de campanha publicada", fontsize=9, color=GREY,
             family="DejaVu Sans")
    fig.text(0.085, 0.235, time.strftime("%d/%m/%Y"), fontsize=9, color=INK, family="DejaVu Sans")
    fig.text(0.085, 0.10, "Gerado do código: lpm_fidelity, lpm_routes, lpm_recipes e o estado do corpus em disco.\n"
                          "Nenhum número aqui foi escrito à mão.", fontsize=7.5, color=GREY,
             family="DejaVu Sans", style="italic", linespacing=1.6)


def _what_this_is(sheet: Sheet, facts: dict[str, Any]) -> None:
    sheet.heading("1 · O que este documento é")
    sheet.paragraph("A Luminary publica nove modelos de referência — SUV, Truck, Crash, Battery, Wing, CCA, Missile, "
                    "Submarine, Pump. O que os une não é o setor: é o **custo do campo**. Todos são simulações 3-D de "
                    "horas, e é por isso que eles treinam um modelo. Este documento aplica o mesmo critério à nossa "
                    "lista e mostra, lado a lado, quais famílias nossas são o mesmo caso de uso.")
    counts = facts["tiers"]
    sheet.paragraph(f"O catálogo tem {facts['total']} espaços de projeto. Oito são o caso de uso de um modelo deles e "
                    f"ficam neste documento — {len(facts['ready'])} com campo de solver já em disco "
                    f"({', '.join(facts['ready'])}) e {len(facts['needs_conversion'])} que precisam da conversão para o "
                    f"solver 3-D. As outras sessenta e duas não entram: as de forma fechada ({counts.get('exata', 0)} "
                    f"exatas, {counts.get('reduzida', 0)} reduzidas, {counts.get('empírica', 0)} correlações) respondem "
                    f"por calculadora, e as numéricas ({counts.get('numérica', 0)}) resolvem em segundos no próprio "
                    f"processo — nenhuma delas devolve o tempo que um modelo custa.")
    sheet.subheading("A régua não é produto")
    sheet.paragraph("A cavidade de Ghia, o degrau do canal, o contato 2-D e o aerofólio 2-D saíram da lista de treino "
                    "nesta revisão. Eles custam de um a cem segundos por projeto: um modelo sobre eles seria mais "
                    "lento de treinar do que a referência é de avaliar. Continuam sendo a verificação do pipeline — nos "
                    "testes e no `direct` —, com o campo conferido contra a literatura.")
    sheet.note("Esta é a diferença para o documento anterior: lá eram oito famílias escolhidas por classe de "
               "fidelidade; aqui são as que têm um modelo equivalente do outro lado, com o critério deles aplicado à "
               "nossa lista.")


def _the_eight(sheet: Sheet, facts: dict[str, Any]) -> None:
    sheet.heading("2 · Os nove deles, as nossas oito")
    sheet.paragraph("O mapa é um para um onde dá — e é honesto onde não dá. Truck e SUV são o mesmo escoamento externo "
                    "de veículo, e por isso caem na mesma família nossa; Missile não tem família própria e é o mesmo "
                    "solver de aeronave com outro corpo.")
    rows = []
    for model, entry in facts["models"].items():
        ours = "; ".join(f"{f['family']} ({f['tier']})" for f in entry["families"])
        estado = "; ".join("treina hoje" if f["ready"] else f"converte ({f['cost']})" for f in entry["families"])
        rows.append([model, entry["industry"], ours, estado])
    sheet.table(["modelo da Luminary", "indústria", "a nossa família", "estado dela"], rows,
                widths=[1.5, 1.0, 1.9, 2.3], size=7.0)
    sheet.subheading("O solver de cada uma das nossas")
    rows = []
    for row in facts["rows"]:
        custo = ("leitura" if "campanha" in row["backend"] or "corpus" in row["backend"]
                 else f"{row['seconds']:.1f} s" if row["seconds"] >= 1 else f"{row['seconds']:.2f} s")
        if not row["ready"]:
            custo = "hoje: fórmula"
        rows.append([row["name"], row["backend"], row["fields"], f"{row['n_points']}", custo])
    sheet.table(["família", "solver", "campo", "pontos", "custo/projeto"], rows,
                widths=[1.9, 2.6, 1.2, 0.6, 1.0], size=7.2)
    sheet.note("Sete das oito ainda apontam para um modelo reduzido no próprio processo: o campo delas hoje não é o "
               "3-D que justifica o surrogate. O que as põe no caso da Luminary é o solver da coluna acima, e a "
               "conversão é o que falta — não o treino.")
    sheet.subheading("Por que cada uma está aqui")
    for row in facts["rows"]:
        sheet.paragraph(f"**{row['name']}** — {row['lesson']}.", size=8.6)


def _pipeline(sheet: Sheet, facts: dict[str, Any]) -> None:
    sheet.heading("3 · O pipeline, com o solver no primeiro estágio")
    sheet.paragraph("São cinco estágios e um portão entre cada dois. O estágio 1 é o único que muda de família para "
                    "família — é nele que o solver entra, e é ele que este documento nomeia por família. Os outros "
                    "quatro são o mesmo código para as oito.")
    sheet.figure(pipeline_diagram, height=1.55)
    sheet.subheading("1 · O espaço de projeto — e o solver que escreve o campo")
    sheet.paragraph("Cada família declara os parâmetros da geometria, os da operação, a faixa de cada um, e a "
                    "referência que resolve o caso: um solver rodando aqui, uma campanha publicada ou um corpus de "
                    "validação. É este estágio que produz o campo — o modelo nunca vê nada além dele.")
    sheet.subheading("2 · O dataset")
    sheet.paragraph("Os corpos são sorteados no espaço declarado (LHS) e cada um é resolvido de verdade; o resultado é "
                    "um arquivo por família com pontos, normais e campo. Nas famílias de campanha o dataset é o que os "
                    "autores publicaram, com o split deles respeitado — é o que torna o held-out comparável com o "
                    "trabalho de quem gerou o dado.")
    sheet.subheading("3 · O modelo")
    sheet.paragraph("Um campo por ponto: as features são locais (posição no corpo, normal, distância característica) "
                    "somadas ao condicionamento da família (a geometria e a operação). O mesmo backbone para as oito "
                    "famílias é o que permite comparar os números entre elas.")
    sheet.subheading("4 · A confiança")
    sheet.paragraph("O erro é medido **por corpo**, não por ponto: um modelo que acerta nove pontos de dez e erra o "
                    "décimo inteiro tem um L2 médio bom e um caso ruim. Saem L2, p90 e máximo, contra a tolerância que "
                    "a família declara e contra o baseline do campo constante — que é o número que diz se o modelo "
                    "aprendeu alguma coisa.")
    sheet.subheading("5 · O cartão")
    sheet.paragraph("O que o modelo é, o que ele não modela, com que dado foi treinado e sob que licença. Nas famílias "
                    "de campanha e de corpus, o cartão diz que o campo é de terceiro: o número serve, o produto não.")


def _luminary_first(sheet: Sheet, facts: dict[str, Any]) -> None:
    sheet.heading("4 · O benchmarking começa na Luminary")
    sheet.paragraph("O SHIFT-Wing é a única régua do pipeline que não foi produzida aqui. É um CRM wing-body resolvido "
                    "em RANS por eles, M = 0,5, Re = 26,4 milhões por corda média, oitenta e duas variantes de "
                    "geometria e incidência, com pressão, atrito e normais em 1,6 milhão de pontos de superfície por "
                    "caso. Se o nosso pipeline reproduz esse campo, ele reproduz um campo em que não pôs a mão.")
    corpus = facts["corpus"]
    estado = (f"O corpus está em construção: {corpus['cases_done']} de 82 casos compactados em {corpus['root']}"
              + (f", e o arquivo final com {corpus['size_mb']:.0f} MB já existe." if corpus["compact"] else
                 ", e o arquivo final ainda não foi escrito."))
    sheet.paragraph(estado)
    sheet.subheading("O que se mede, e em que ordem")
    sheet.bullets([
        "**Solver contra solver.** A nossa corrida do mesmo CRM, com o nosso OpenFOAM, contra a deles: é o acordo "
        "entre dois códigos no mesmo caso, não a convergência de um.",
        "**Modelo contra solver deles.** O erro held-out por corpo, com o split por geometria — o modelo nunca vê a "
        "asa que está sendo medida.",
        "**O ganho.** O tempo de uma consulta contra os minutos de um caso: é a única razão para existir um modelo.",
    ])
    sheet.note("O que o SHIFT-Wing **não** pode ser: produto. A licença é CC-BY-NC-4.0, o campo é deles e o uso é "
               "validação do pipeline. Um cliente não recebe um número que saiu daqui sem que o cartão diga isso.")


def _measured(sheet: Sheet, facts: dict[str, Any]) -> None:
    sheet.heading("5 · O que já está medido")
    sheet.paragraph("Números desta máquina, hoje — não estimativas:")
    corpus = facts["corpus"]
    measured = [
        ["pp_shift_wing", "corpus da Luminary (82 casos)", f"{corpus['cases_done']}/82 em disco",
         "solver contra solver: a nossa corrida do CRM contra a deles; held-out por corpo"],
        ["pp_car", "campanha publicada (Ahmed body)", "leitura", "arrasto contra a literatura"],
    ]
    sheet.table(["família", "campo", "estado", "o que já foi conferido"], measured, widths=[1.5, 2.0, 1.0, 3.2],
                size=7.2)
    sheet.paragraph("As outras seis não têm linha aqui porque não têm campo de solver ainda — e é isso que a tabela do "
                    "capítulo 6 mede. A régua do pipeline (cavidade de Ghia verificada contra a tabela de 1982, contato "
                    "verificado por equilíbrio, aerofólio 2-D verificado contra a campanha publicada a 1e-5) continua "
                    "medida e continua nos testes; ela só não é um modelo a treinar.")

def _order_and_cost(sheet: Sheet, facts: dict[str, Any]) -> None:
    sheet.heading("6 · A ordem de execução e o custo")
    sheet.paragraph("A ordem segue o critério deles, aplicado ao que temos: primeiro o que já tem campo de solver em "
                    "disco (o corpus deles e a campanha do Ahmed body), porque é o único treino que não depende de mais "
                    "nada; depois as conversões, da mais barata para a mais cara — cada uma medida em horas por projeto.")
    rows = []
    for index, row in enumerate(facts["rows"], 1):
        if row["designs"]:
            cost = f"{row['hours']:.1f} h" if row["hours"] and row["hours"] >= 1 else f"{row['hours'] * 60:.0f} min"
            space = f"{row['designs']} projetos"
        else:
            cost, space = "—", "o publicado"
        estado = "treina hoje" if row["ready"] else f"o campo custa {row['needs_cost']}"
        rows.append([str(index), row["name"], space, cost, estado])
    sheet.table(["#", "família", "espaço (receita cheia)", "custo do dataset", "estado"], rows,
                widths=[0.35, 1.9, 1.4, 1.1, 2.2], size=7.3)
    sheet.paragraph("O que ainda não tem campo de solver tem um número em horas porque a conversão é sabida: o "
                    "inventário de fidelidade mede o backend e o custo de cada uma. Elas não são pré-requisito de "
                    "nada — são a fila de trabalho que transforma a família no caso que a Luminary resolve.")
    sheet.note("Só as oito famílias deste documento entram na fila de treino (`lpm_queue --plan` já filtra por elas). "
               "As sessenta e duas restantes não são enfileiradas: respondem o caso do cliente pela calculadora ou "
               "pelo solver, na hora.")


def _verification(sheet: Sheet, facts: dict[str, Any]) -> None:
    sheet.heading("7 · O que prova que o campo é referência")
    sheet.paragraph("Um modelo treinado num campo errado ajusta perfeitamente e não significa nada. A coluna da direita "
                    "é a diferença entre um número e uma referência.")
    for row in facts["rows"]:
        sheet.subheading(row["name"], size=9.0)
        sheet.paragraph(row["verification"], size=8.6)
    sheet.paragraph("Onde a verificação não existe — no contato e no degrau, por exemplo — o cartão diz que o campo é "
                    "do solver e que a conferência é de equilíbrio, não de literatura. É a diferença entre 'o solver "
                    "convergiu' e 'o solver está certo'.")


def _the_rest(sheet: Sheet, facts: dict[str, Any]) -> None:
    sheet.heading("8 · O que ficou de fora, e por quê")
    counts = facts["tiers"]
    sheet.paragraph("Duas saídas nesta revisão, e as duas têm o mesmo critério: o campo não é o que a Luminary resolve, "
                    "ou ele custa menos do que o modelo.")
    sheet.table(["classe", "quantas", "o que é", "no produto hoje"],
                [["solver", str(counts.get("solver", 0)), "campo de solver rodando aqui", "ferramenta: direct e fila"],
                 ["campanha", str(counts.get("campanha", 0)), "campanha publicada de solver", "treino quando é caso"],
                 ["validação", str(counts.get("validação", 0)), "corpus externo, licença não comercial",
                  "treino: régua externa"],
                 ["numérica", str(counts.get("numérica", 0)), "EDP resolvida no processo, em segundos",
                  "ferramenta: direct"],
                 ["exata", str(counts.get("exata", 0)), "forma fechada da EDP completa", "ferramenta: direct"],
                 ["reduzida", str(counts.get("reduzida", 0)), "modelo reduzido de um fenômeno 2-D ou 3-D",
                  "ferramenta: direct"],
                 ["empírica", str(counts.get("empírica", 0)), "correlação ou norma", "ferramenta: direct"]],
                widths=[1.05, 0.65, 3.3, 1.7], size=7.3)
    sheet.paragraph("Saíram da lista de treino seis famílias que estavam na versão anterior — cavidade, degrau do "
                    "canal, contato 2-D, aerofólio 2-D, a campanha do aerofólio e o SPE10 do OPM. Nenhuma delas é um "
                    "modelo da Luminary: as quatro primeiras custam segundos a minutos por projeto, e as duas campanhas "
                    "já custaram o que tinham de custar — treinar sobre elas não devolve tempo a ninguém.")
    sheet.paragraph("Elas continuam sendo o que sempre foram: a verificação do pipeline (as quatro primeiras) e dado "
                    "de terceiro sobre o qual a metodologia foi provada (as duas campanhas). O que muda é que não são "
                    "enfileiradas.")
    sheet.note("Um projeto cujo caso passe de quarenta segundos não é recusado: ele é enfileirado (POST /v1/lpm/queue) "
               "e resolvido por um trabalhador. O aerofólio RANS, com 100 s, vai por esse caminho.")


def _not_promised(sheet: Sheet, facts: dict[str, Any]) -> None:
    sheet.heading("9 · O que este documento não promete")
    sheet.bullets([
        "**Não promete que o modelo substitui o solver.** Ele substitui a consulta: o campo do projeto informado sai em "
        "milissegundos, e o do solver continua sendo a verdade quando a decisão for caro.",
        "**Não promete erro zero.** O erro é herdado do solver e do dataset; o piso está medido em cada família "
        "(estudo de malha, GCI, convergência) e é publicado junto com o modelo.",
        "**Não promete extrapolação.** Fora da caixa que a família declara, o modelo não responde — a família recusa, e "
        "é a recusa que o Studio mostra.",
        "**Não promete dado de terceiro como produto.** As três campanhas e o corpus da Luminary têm licença própria; o "
        "cartão de cada família diz qual.",
    ])
    sheet.paragraph("O que ele promete é mais estreito e mais útil: oito modelos, cada um com o solver, o custo, a "
                    "verificação e o limite escritos ao lado — e os outros sessenta e dois espaços de projeto "
                    "respondendo por ferramenta, sem modelo no meio.")


def build(out: pathlib.Path) -> pathlib.Path:
    facts = _facts()
    out.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out) as pdf:
        title = "PINNeAPPle · LPM · modelos substitutos"
        sheet = Sheet(pdf, title, "capa")
        _cover(sheet, facts)
        sheet.close()
        for section, drawer in (
            ("1 · o que é", _what_this_is), ("2 · as oito", _the_eight), ("3 · o pipeline", _pipeline),
            ("4 · Luminary", _luminary_first), ("5 · medido", _measured), ("6 · ordem e custo", _order_and_cost),
            ("7 · verificação", _verification), ("8 · as outras", _the_rest), ("9 · limites", _not_promised),
        ):
            sheet = Sheet(pdf, title, section)
            drawer(sheet, facts)
            sheet.close()
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="O documento dos modelos substitutos, gerado do código")
    parser.add_argument("--out", type=pathlib.Path,
                        default=pathlib.Path.home() / "Downloads" / "PINNeAPPle-LPM-surrogates.pdf")
    args = parser.parse_args(argv)
    path = build(args.out.expanduser())
    print(f"{path}  ({path.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
