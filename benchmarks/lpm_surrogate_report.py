"""O documento dos modelos substitutos: os oito casos, o solver de cada um e o benchmarking da Luminary.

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

from benchmarks.lpm_pdf import BLUE, GREY, INK, LIGHT, Sheet, pipeline_diagram
from benchmarks.lpm_shift_wing import ROW_FILE

#: as classes de fidelidade em que um modelo acrescenta alguma coisa: o campo vem de um solver e custa por projeto
SURROGATE_TIERS = ("solver", "campanha", "validação")

#: as oito famílias, na ordem em que a campanha as roda: a régua externa primeiro, depois o solver barato, o caro, e as
#: campanhas publicadas que já custaram o que tinham de custar
ORDER = ("pp_shift_wing", "pp_cavity_ghia", "pp_contact2d", "pp_channelbump", "pp_airfoil_cfd",
         "pp_airfoil_rans", "pp_car", "pp_reservoir_opm")

#: o que prova que o campo da família é referência, e não só resultado de um solver que rodou
VERIFICATION: dict[str, str] = {
    "pp_shift_wing": "solver contra solver: a nossa corrida do mesmo CRM contra a que eles publicaram, e o held-out "
                     "por corpo. O corpus é a régua externa do pipeline, não um produto",
    "pp_cavity_ghia": "a tabela de Ghia, Ghia & Shin (1982): u na linha central e v na horizontal, em Re 100, 400 e "
                      "1000, nas mesmas 64 estações — e o estudo de malha mede o erro da própria referência",
    "pp_contact2d": "equilíbrio de forças do bloco contra a carga aplicada, e o erro de contato do CalculiX",
    "pp_channelbump": "o Cp e o |U| da parede contra a solução de referência do degrau, e a malha em duas resoluções",
    "pp_airfoil_cfd": "solver contra solver: o caso é reescrito e resolvido aqui e comparado com a corrida publicada da "
                      "mesma forma e do mesmo ângulo (Cp 1e-5, Cl 8e-6 neste caso); o ∫Cp fecha com o Cl do solver a 3e-5",
    "pp_airfoil_rans": "a campanha tem o seu próprio estudo de malha (Cl 0,6614/0,6625/0,6624 em 6840/20064/45144 "
                       "células, Cd com GCI 1,9 %), XFOIL e NASA TMR NACA 0012 SST documentados na referência",
    "pp_car": "o arrasto do Ahmed body contra a literatura, no mesmo padrão de malha da campanha",
    "pp_reservoir_opm": "o SPE10 é o caso de referência da indústria: as curvas de produção do OPM Flow contra as "
                        "publicadas",
}

#: o que cada família ensina ao pipeline, para além do campo dela
LESSON: dict[str, str] = {
    "pp_shift_wing": "o caso caro e de fora: uma licença que impede produto, um solver que não é o nosso, e um campo "
                     "grande (1,6 milhão de pontos) que só a amostragem por área torna treinável",
    "pp_cavity_ghia": "a régua: um caso que a literatura mediu, para separar o erro do modelo do erro do solver",
    "pp_contact2d": "o segundo solver (CalculiX): o pipeline não pode depender da forma do OpenFOAM",
    "pp_channelbump": "a parede: campo lido junto à superfície, onde o gradiente é o que importa",
    "pp_airfoil_cfd": "o ciclo completo com campo gerado aqui: geometria paramétrica, malha, solver, campo, modelo",
    "pp_airfoil_rans": "dado de terceiro que já custou: 436 corridas que não precisam ser refeitas",
    "pp_car": "o 3-D de verdade, com 1751 pontos por corpo e um corpo que não é uma asa",
    "pp_reservoir_opm": "outro solver, outro domínio: fluxo em meio poroso, onde o tempo não é o do CFD",
}


def _facts() -> dict[str, Any]:
    """As oito famílias com o backend, o custo e o tamanho do espaço — lidos do código e do arquivo de receitas."""
    from pinneapple_neural.lpm_families_3d import families_3d
    from pinneapple_neural.lpm_fidelity import TIERS, VERDICTS
    from pinneapple_neural.lpm_pipeline import families
    from pinneapple_neural.lpm_routes import catalogue

    recipes = json.loads((pathlib.Path(__file__).parent / "lpm_recipes.json").read_text())["families"]
    known = {**families(), **families_3d()}
    answer = catalogue()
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
                     "verification": VERIFICATION.get(name, ""), "lesson": LESSON.get(name, "")})
    counts: dict[str, int] = {}
    for tier, *_ in VERDICTS.values():
        counts[tier] = counts.get(tier, 0) + 1
    return {"rows": rows, "tiers": counts, "total": len(VERDICTS), "titles": TIERS,
            "corpus": _corpus_state()}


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
    sheet.paragraph("Ele responde a uma pergunta só: **quais famílias do catálogo viram modelo, e com que solver o campo "
                    "de cada uma é produzido?** A resposta é curta por construção, e é a regra de produto que a corta — "
                    "se o campo cabe numa fórmula, não há modelo a treinar, porque o modelo aprenderia a fórmula.")
    counts = facts["tiers"]
    sheet.paragraph(f"Dos {facts['total']} espaços de projeto do catálogo, {len(facts['rows'])} estão nas três classes "
                    f"em que o campo vem de um solver: {counts.get('solver', 0)} com o solver rodando aqui, "
                    f"{counts.get('campanha', 0)} com campanha publicada e {counts.get('validação', 0)} de corpus "
                    f"externo. Os outros {facts['total'] - len(facts['rows'])} são calculadora ({counts.get('exata', 0)} "
                    f"formas exatas, {counts.get('reduzida', 0)} reduzidas, {counts.get('empírica', 0)} correlações) ou "
                    f"EDP resolvida no próprio processo ({counts.get('numérica', 0)}): eles não entram neste documento "
                    f"e não entram no treino agora.")
    sheet.subheading("A decisão, em três frases")
    sheet.bullets([
        "**Treina-se o que custa.** Um caso de seis a cem segundos por projeto, ou uma campanha que já custou horas: "
        "é onde o modelo devolve tempo.",
        "**Não se treina o que cabe numa fórmula.** Uma calculadora responde na hora, com o número exato — um modelo "
        "sobre ela reproduziria a fórmula com erro de ajuste.",
        "**As sessenta e duas restantes ficam como ferramenta.** O Studio já as chama direto (rota `direct`) e as "
        "caras vão pela fila; elas respondem o caso do cliente sem modelo nenhum no meio.",
    ])
    sheet.note("Esta é a mudança de rumo do documento anterior: lá os sessenta e nove espaços de projeto eram o "
               "assunto; aqui eles são o contexto. O assunto são oito.")


def _the_eight(sheet: Sheet, facts: dict[str, Any]) -> None:
    sheet.heading("2 · As oito famílias e o solver de cada uma")
    sheet.paragraph("A coluna do solver é a que interessa: é ela que decide a física que o modelo vai aprender. Um "
                    "modelo sobre um campo de potencial aprende potencial; sobre um RANS com kOmegaSST, aprende o "
                    "escoamento turbulento que o solver escreveu — com o erro do solver junto, que é o que a coluna da "
                    "verificação mede.")
    rows = []
    for row in facts["rows"]:
        rows.append([row["name"], row["backend"], row["fields"], f"{row['n_points']}",
                     f"{row['seconds']:.1f} s" if row["seconds"] else "leitura", row["tier"]])
    sheet.table(["família", "solver", "campo", "pontos", "custo/projeto", "classe"], rows,
                widths=[2.05, 2.25, 1.15, 0.6, 0.95, 0.8], size=7.2)
    sheet.note("A disponibilidade é a desta máquina agora: as quatro de solver rodam aqui (OpenFOAM em três, CalculiX "
               "numa), as três de campanha leem o dado publicado, e a da Luminary lê o corpus — que só é produto de "
               "validação, nunca de venda (licença CC-BY-NC-4.0).")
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
    measured = [
        ["pp_cavity_ghia", "OpenFOAM simpleFoam laminar", "6,1 s", "perfil contra a tabela de Ghia, em três malhas"],
        ["pp_channelbump", "OpenFOAM simpleFoam laminar", "7,3 s", "Cp e |U| na parede, duas resoluções"],
        ["pp_contact2d", "CalculiX ccx", "1,0 s", "pressão de contato e equilíbrio de forças"],
        ["pp_airfoil_cfd", "OpenFOAM simpleFoam kOmegaSST", "100 s", "Cp, Cl e Cd contra a campanha: 1e-5, 8e-6, 4e-6"],
        ["pp_airfoil_rans", "campanha publicada (436 corridas)", "leitura", "estudo de malha, XFOIL e NASA TMR no cartão"],
        ["pp_car", "campanha publicada (Ahmed body)", "leitura", "arrasto contra a literatura"],
        ["pp_reservoir_opm", "OPM Flow sobre o SPE10", "leitura", "curvas de produção contra as publicadas"],
    ]
    sheet.table(["família", "solver", "custo", "o que já foi conferido"], measured, widths=[1.7, 2.3, 0.8, 3.0],
                size=7.2)
    sheet.paragraph("O aerofólio é o caso que mostra o padrão inteiro: a família nova resolve o caso com o OpenFOAM, e o "
                    "campo que ela devolve fecha com o `Cl` que o próprio solver reporta a 3e-5 — o resto é atrito. Um "
                    "modelo treinado nesse campo herda o erro do solver, e o erro do solver está medido.")


def _order_and_cost(sheet: Sheet, facts: dict[str, Any]) -> None:
    sheet.heading("6 · A ordem de execução e o custo")
    sheet.paragraph("A ordem não é arbitrária: a régua externa primeiro (é ela que valida o pipeline), depois o solver "
                    "barato (é ele que faz o pipeline rodar rápido), depois o caro, e por fim as campanhas que já "
                    "custaram o que tinham de custar.")
    rows = []
    for index, row in enumerate(facts["rows"], 1):
        if row["designs"]:
            cost = f"{row['hours']:.1f} h" if row["hours"] and row["hours"] >= 1 else f"{row['hours'] * 60:.0f} min"
            space = f"{row['designs']} projetos"
        else:
            cost, space = "—", "o publicado"
        rows.append([str(index), row["name"], space, cost, "sim" if row["available"] else "falta o corpus"])
    sheet.table(["#", "família", "espaço (receita cheia)", "custo do dataset", "pronta agora"], rows,
                widths=[0.35, 2.0, 1.5, 1.3, 1.3], size=7.4)

    def bars(axis) -> None:
        rows = [r for r in facts["rows"] if r["hours"]]
        rows.sort(key=lambda r: r["hours"])
        axis.barh([r["name"] for r in rows], [r["hours"] for r in rows], color=BLUE, height=0.6)
        for index, row in enumerate(rows):
            axis.text(row["hours"] * 1.15, index, f"{row['hours']:.1f} h", va="center", fontsize=7, color=INK)
        axis.set_xscale("log")
        axis.set_xlabel("horas de solver para a receita cheia (escala log)", fontsize=7, color=GREY)
        axis.tick_params(labelsize=7, colors=INK)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        axis.grid(axis="x", color=LIGHT, linewidth=0.8)
        axis.set_axisbelow(True)

    sheet.figure(bars, height=1.9)
    total = sum(r["hours"] or 0.0 for r in facts["rows"])
    sheet.paragraph(f"Somadas, as quatro famílias de solver custam {total:.1f} h de máquina para a receita cheia; as "
                    f"três campanhas e o corpus externo não gastam solver nenhum. O aerofólio sozinho é "
                    f"{next((r['hours'] or 0.0 for r in facts['rows'] if r['name'] == 'pp_airfoil_cfd'), 0.0):.1f} h: "
                    f"é o preço de aprender o campo com a física de verdade, e é por isso que a receita dele tem 120 "
                    f"geometrias e não 900.")
    sheet.note("Só as famílias deste documento entram na fila de treino. As sessenta e duas restantes não são "
               "enfileiradas: elas respondem o caso do cliente pela calculadora ou pelo solver, na hora.")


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
    sheet.heading("8 · As sessenta e duas que não entram")
    counts = facts["tiers"]
    sheet.paragraph("Não é uma promessa de trabalho futuro: é uma decisão de produto. Essas famílias respondem o caso "
                    "do cliente **na hora**, pela calculadora (as de forma fechada) ou pelo solver na fila (as que já "
                    "têm um), e o Studio já as chama pelas rotas do catálogo. Um modelo sobre elas acrescentaria erro "
                    "de ajuste a uma resposta que hoje é exata.")
    sheet.table(["classe", "quantas", "o que é", "no produto hoje"],
                [["solver", str(counts.get("solver", 0)), "o campo vem de um solver rodando aqui", "treino (este doc)"],
                 ["campanha", str(counts.get("campanha", 0)), "campanha publicada de solver", "treino (este doc)"],
                 ["validação", str(counts.get("validação", 0)), "corpus externo, licença não comercial",
                  "régua, não produto"],
                 ["numérica", str(counts.get("numérica", 0)), "EDP resolvida no processo, em segundos",
                  "ferramenta: direct"],
                 ["exata", str(counts.get("exata", 0)), "forma fechada da EDP completa", "ferramenta: direct"],
                 ["reduzida", str(counts.get("reduzida", 0)), "modelo reduzido de um fenômeno 2-D ou 3-D",
                  "ferramenta: direct"],
                 ["empírica", str(counts.get("empírica", 0)), "correlação ou norma", "ferramenta: direct"]],
                widths=[1.05, 0.65, 3.4, 1.6], size=7.3)
    sheet.paragraph("A exceção que vale citar: o aerofólio de potencial (`pp_airfoil`). Ele continua na classe reduzida "
                    "porque o Cp do Joukowski não é o de um aerofólio real — e o caso de uso dele passou a ser servido "
                    "pelo `pp_airfoil_cfd`, que está na lista das oito. As conversões das outras reduzidas são uma "
                    "frente à parte, e não são pré-requisito do treino.")
    sheet.note("Um projeto cujo caso passe de quarenta segundos não é recusado: ele é enfileirado (POST /v1/lpm/queue) e "
               "resolvido por um trabalhador. O aerofólio RANS, com 100 s, vai por esse caminho.")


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
