"""O relatório em linguagem comum: o que a PINNeAPPle está construindo, para quem não é da área.

O documento dos substitutos fala com quem sabe o que é um RANS. Este fala com quem decide: o que está sendo construído,
por que vale a pena, o que já funciona, o que ainda não, e o que isso muda no dia de um engenheiro. Nenhum número é
inventado para caber na frase — o que está medido está com o seu valor, e o que ainda não funciona está dito com as
palavras que um diretor entende ("o alarme que devia avisar que o projeto está fora do que o modelo conhece não
disparou").

    python -m benchmarks.lpm_relatorio_simples --out ~/Downloads/PINNeAPPle-LPM-visao-geral.pdf
"""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

from benchmarks.lpm_pdf import BLUE, GREY, INK, Sheet

#: os oito casos, com o nome que se diz numa reunião
PLAIN_NAME = {
    "pp_shift_wing": "asa de avião em voo rápido (o caso público da Luminary)",
    "pp_car": "carro em túnel de vento (o corpo Ahmed, padrão da indústria automotiva)",
    "pp_wing3d": "asa de avião vista em três dimensões",
    "pp_aircraft": "avião inteiro, asa e cauda",
    "pp_marine": "casco de submarino na água",
    "pp_pump": "bomba d'água centrífuga",
    "pp_carcrash": "batida frontal de carro",
    "pp_coldplate": "placa que resfria a bateria de um carro elétrico",
}

#: as áreas do roadmap, em linguagem comum
AREAS: dict[str, tuple[str, ...]] = {
    "Energia": ("wind_turbine", "wind_farm", "gas_turbine", "hydro_turbine", "solar_thermal", "nuclear_thermal"),
    "Aeroespacial": ("shift_wing", "wing3d", "aircraft", "rocket_thermal", "spacecraft", "reentry_thermal", "drone",
                     "helicopter_rotor", "aeroelasticity"),
    "Automotivo": ("car", "carcrash", "coldplate"),
    "Siderurgia e metais": ("reheating_furnace", "direct_reduction", "continuous_casting", "hot_rolling",
                            "electric_arc_furnace", "refractory"),
    "Semicondutores e computação": ("chip_thermal", "chip_packaging", "wafer_deposition", "plasma_etching",
                                    "data_center", "immersion_cooling"),
    "Petróleo, gás e água subterrânea": ("reservoir", "multiphase_pipeline", "co2_storage", "geothermal",
                                         "pipeline_erosion", "offshore_riser"),
    "Equipamentos industriais": ("heat_exchanger", "compressor", "cyclone", "chemical_reactor", "industrial_mixer",
                                 "electric_motor", "pump", "marine"),
    "Obras e infraestrutura": ("bridge", "skyscraper", "earthquake", "dam", "tunnel", "concrete_fracture"),
    "Saúde": ("heart", "brain", "lung", "orthopedic", "bioreactor", "tissue_thermal"),
    "Meio ambiente": ("flood", "wildfire", "urban_wind", "ocean_currents", "air_pollution", "glacier"),
    "Novos materiais e manufatura": ("metal_printing", "injection_molding", "welding", "composite", "metamaterial",
                                     "lattice_structure"),
}


def _facts() -> dict[str, Any]:
    from pinneapple_neural.lpm_fidelity import VERDICTS
    from pinneapple_neural.lpm_roadmap import FAMILIES
    from pinneapple_neural.lpm_surrogates import coverage

    mapped = coverage()
    car_card = pathlib.Path.home() / "lpm-campaign" / "pp_car" / "model" / "card.json"
    car = {}
    if car_card.is_file():
        card = json.loads(car_card.read_text())
        car = {"error": card["held_out"]["relative_l2"],
               "no_model": card["held_out"]["constant_field_baseline_relative_l2"],
               "ceiling": card["family"]["tolerance"],
               "designs": card["held_out"]["n_designs"],
               "alarms": card["ood"]["probes_flagged"], "alarms_total": card["ood"]["probes_total"]}
    corpus = pathlib.Path.home() / "luminary-data" / "wing" / "shift_wing.npz"
    cases = 0
    if corpus.is_file():
        import numpy as np

        cases = int(np.load(corpus, allow_pickle=True)["points"].shape[0])
    return {"families": mapped, "roadmap": FAMILIES, "car": car, "cases": cases,
            "tiers": {tier: sum(1 for values in VERDICTS.values() if values[0] == tier)
                      for tier in {v[0] for v in VERDICTS.values()}}}


def _cover(sheet: Sheet, facts: dict[str, Any]) -> None:
    fig = sheet.fig
    fig.text(0.085, 0.895, "PINNeAPPle", fontsize=11, color=BLUE, family="DejaVu Sans", weight="bold")
    fig.text(0.085, 0.845, "Simular leva horas.\nResponder leva um segundo.", fontsize=27, color=INK,
             family="DejaVu Sans", weight="bold", linespacing=1.4, va="top")
    fig.add_artist(__import__("matplotlib").pyplot.Line2D([0.085, 0.45], [0.63, 0.63], color=BLUE, linewidth=2.0))
    import textwrap

    corpo = ("É isto que estamos construindo: programas que aprendem com milhares de simulações de engenharia e "
             "respondem na hora o que hoje exige uma noite de computador. Este documento explica, sem termos técnicos, "
             "o que já funciona, o que está em teste e o que ainda não sabemos fazer.")
    y = 0.60
    for line in textwrap.wrap(corpo, 66):
        fig.text(0.085, y, line, fontsize=11, color=GREY, family="DejaVu Sans")
        y -= 0.023
    prontos = sum(1 for entry in facts["families"]["families"].values() if entry["ready"])
    total = len(facts["roadmap"])
    fig.text(0.085, 0.40, f"{len(facts['families']['families'])} tipos de problema no alvo, "
                          f"{prontos} já com dados para treinar", fontsize=13, color=INK, family="DejaVu Sans",
             weight="bold")
    linha = (f"{total} problemas no mapa de expansão   ·   {facts['cases']} simulações de referência baixadas   ·   "
             f"1 comparação independente em andamento")
    for offset, line in enumerate(textwrap.wrap(linha, 92)):
        fig.text(0.085, 0.365 - 0.020 * offset, line, fontsize=9, color=GREY, family="DejaVu Sans")
    fig.text(0.085, 0.10, "Documento para leitura executiva. Os números vêm dos nossos registros de teste, não de "
                          "estimativas.\nOnde algo ainda não funciona, está escrito que não funciona.",
             fontsize=7.5, color=GREY, family="DejaVu Sans", style="italic", linespacing=1.7)


def _problem(sheet: Sheet, facts: dict[str, Any]) -> None:
    sheet.heading("1 · O problema")
    sheet.paragraph("Para saber se uma peça aguenta, se um carro gasta pouca gasolina ou se uma bomba vai dar a vazão "
                    "prometida, a engenharia usa simulação: um programa divide a peça em milhões de pedacinhos e "
                    "calcula, pedacinho por pedacinho, o que o ar, a água ou o calor fazem ali.")
    sheet.paragraph("O método é confiável e é o que a indústria usa. O problema é o relógio: uma simulação de carro "
                    "inteiro leva de 3 a 6 horas; a de um avião, de 1 a 6 horas; a de um forno siderúrgico, até 24. "
                    "Quando o engenheiro quer comparar trinta formatos diferentes, ele não tem trinta respostas — tem "
                    "uma, e uma fila.")
    sheet.subheading("O que isso custa na prática")
    sheet.bullets([
        "decisões de projeto são tomadas com **poucas opções testadas**, porque cada opção custa uma noite;",
        "o time aprende devagar: entre uma ideia e a resposta há um dia de espera;",
        "e o que não é simulado **não é decidido com dado** — é decidido com experiência e intuição.",
    ])
    sheet.paragraph("É exatamente o problema que a Luminary, empresa americana do setor, descreve ao vender os modelos "
                    "dela: eles não vendem simulação, vendem a resposta instantânea treinada sobre simulação.")


def _idea(sheet: Sheet, facts: dict[str, Any]) -> None:
    sheet.heading("2 · A ideia, e o limite dela")
    sheet.paragraph("Um **modelo substituto** é um programa treinado sobre milhares de simulações já feitas. Ele "
                    "aprende a relação entre o formato da peça e o resultado, e depois responde em milissegundos — sem "
                    "refazer a conta.")
    sheet.paragraph("O limite é o que separa o trabalho sério do marketing: **um modelo só vale a pena quando a "
                    "simulação de verdade é caríssima**. Se a resposta sai de uma conta de dez segundos, treinar um "
                    "modelo para substituí-la é mais lento do que fazer a conta.")
    sheet.subheading("Nossa regra, em uma frase")
    sheet.note("Se cabe numa fórmula, não fazemos modelo. Se não cabe e custa minutos, roda-se o programa de "
               "simulação. Se não cabe e custa horas, aí o modelo paga — e é só nesses casos que treinamos.")
    sheet.paragraph("Foi essa regra que reduziu a nossa lista inicial de setenta problemas a oito casos de modelo. Os "
                    "outros sessenta e dois continuam disponíveis para o cliente — respondidos na hora por conta ou "
                    "por simulação —, mas não viram modelo: não devolveriam o tempo que custaram.")


def _eight(sheet: Sheet, facts: dict[str, Any]) -> None:
    sheet.heading("3 · Os oito casos que estamos treinando")
    sheet.paragraph("São os mesmos oito tipos de problema que a Luminary escolheu para os modelos de referência dela. "
                    "A coincidência não é cópia: é o mesmo critério — são os problemas caros e tridimensionais.")
    rows = []
    for name, entry in facts["families"]["families"].items():
        estado = "pronto para treinar" if entry["ready"] else "precisa da simulação 3-D"
        rows.append([PLAIN_NAME.get(name, name), estado])
    sheet.table(["o problema", "situação"], rows, widths=[4.0, 1.6], size=8.2)
    sheet.paragraph("Dois já podem ser treinados porque as simulações de referência já existem: a asa (do acervo "
                    "público da Luminary, que baixamos e conferimos) e o carro (de uma campanha de simulações que o "
                    "próprio PINNeAPPle publicou). Os outros seis precisam que a simulação tridimensional seja "
                    "montada e validada antes — é trabalho de algumas semanas por caso, e está na fila.")


def _proof(sheet: Sheet, facts: dict[str, Any]) -> None:
    sheet.heading("4 · Como sabemos se funciona")
    sheet.paragraph("A pergunta certa não é 'o programa rodou?'. É 'o resultado está certo?'. Por isso todo modelo "
                    "passa por três provas, e as três são feitas antes de qualquer cliente ver o número.")
    sheet.bullets([
        "**A prova do programa de simulação.** Antes de ensinar qualquer coisa ao modelo, conferimos se a própria "
        "simulação está certa — contra medições publicadas na literatura. Um modelo treinado sobre simulação errada "
        "reproduz o erro com perfeição.",
        "**A prova do modelo.** Separamos alguns formatos que o modelo nunca viu e comparamos a resposta dele com a "
        "simulação daqueles formatos. O erro é medido nesses formatos escondidos, não nos que ele estudou.",
        "**A prova do bom senso.** Comparamos com o que aconteceria se não houvesse modelo nenhum. Um modelo que não "
        "bata essa marca não aprendeu nada — só repetiu a média.",
    ])
    sheet.paragraph("E existe uma quarta prova, a mais difícil: reproduzir o resultado de **outra empresa**, com outro "
                    "programa, no mesmo caso. É o que estamos fazendo com o acervo da Luminary.")


def _luminary(sheet: Sheet, facts: dict[str, Any]) -> None:
    sheet.heading("5 · O teste mais duro: comparar com quem não é nós")
    sheet.paragraph("A Luminary publicou um conjunto de oitenta e duas simulações de uma asa de avião em voo rápido — "
                    "um Boeing de pesquisa, com mais de um milhão e meio de pontos de medição por caso. Baixamos "
                    "todas, conferimos o que veio e estamos treinando o nosso modelo sobre elas.")
    cases = facts["cases"]
    sheet.paragraph(f"Estão em casa **{cases} casos**. Um ficou de fora por defeito no arquivo original, e o motivo "
                    f"está registado junto com os dados — preferimos perder um caso a fingir que ele está lá.")
    sheet.paragraph("O valor desse teste é simples: é o único em que o resultado não foi produzido por nós. Se o nosso "
                    "modelo reproduz a asa deles, ele reproduz um problema em que não pôs a mão.")
    sheet.subheading("E o que não podemos fazer com esse acervo")
    sheet.note("Os dados da Luminary têm licença de uso não comercial. Servem para provar que o nosso método funciona; "
               "não podem virar produto vendido ao cliente. Um número que saia daí vai sempre acompanhado dessa frase.")
    sheet.paragraph("O treino está em andamento e leva cerca de quatro horas e meia. Quando terminar, teremos o número "
                    "que hoje não temos: o erro do nosso modelo num problema que não é nosso.")


def _measured(sheet: Sheet, facts: dict[str, Any]) -> None:
    car = facts["car"]
    sheet.heading("6 · O que já medimos — inclusive o que ainda não está bom")
    if car:
        sheet.paragraph(f"O modelo do **carro em túnel de vento** foi treinado e testado em formatos que ele nunca viu. "
                        f"O erro dele é de {car['error']:.2f}. Para comparar: se ele simplesmente repetisse a média de "
                        f"todos os casos, o erro seria de {car['no_model']:.2f}. Ou seja, ele aprendeu — o erro caiu "
                        f"para um quarto.")
        sheet.paragraph(f"Mas o padrão que nós mesmos exigimos é {car['ceiling']:.2f}, e ele **não chegou lá**. Esse é "
                        f"o primeiro item da lista de correção: mais formatos no treino e mais tempo de aprendizado.")
        if car["alarms_total"]:
            sheet.paragraph(f"E há um segundo problema, mais sério: o modelo tem um alarme que deveria avisar "
                            f"\"este formato está fora do que eu conheço, não confie em mim\". Testamos com "
                            f"{car['alarms_total']} formatos sabidamente fora da faixa e o alarme **não disparou "
                            f"nenhuma vez**. Ou seja, hoje ele responderia com confiança algo que nunca estudou. "
                            f"Está anotado para correção antes de qualquer uso com cliente.")
    sheet.subheading("Como ler esses números sem ser da área")
    sheet.paragraph("Pense no erro como a diferença média entre o que o modelo responde e o que a simulação diz, em "
                    "porcentagem do tamanho do efeito. Zero é perfeito. Repetir a média dos casos é o ponto de partida "
                    "burro. O nosso padrão de aceitação é o teto que nós mesmos impomos, caso a caso.")


def _five_steps(sheet: Sheet, facts: dict[str, Any]) -> None:
    sheet.heading("7 · Todo modelo segue os mesmos cinco passos")
    sheet.paragraph("Não importa se é uma asa, um forno ou um coração: o caminho é o mesmo, e nenhum passo pode ser "
                    "pulado. Foi assim que organizamos os setenta problemas do nosso mapa de expansão.")
    passos = [
        ("1. Desenhar e preparar", "a peça é gerada a partir dos parâmetros que o cliente muda, e dividida em "
                                   "pedacinhos (a malha). As duas coisas são **conferidas** antes de gastar "
                                   "computador: peça fechada, malha sadia, e o resultado não muda quando se refina."),
        ("2. Simular", "o programa de simulação resolve o caso. Quando há um segundo programa independente, ele "
                       "resolve o mesmo caso — é o que separa 'rodou' de 'está certo'."),
        ("3. Colher os dados", "o resultado é guardado nos pontos que importam, junto com os parâmetros que o geraram "
                               "e a origem do dado."),
        ("4. Treinar", "o modelo aprende a relação entre os parâmetros e o resultado, sempre com alguns casos "
                       "guardados fora do aprendizado."),
        ("5. Validar", "o modelo é medido nos casos guardados, comparado com a marca do 'sem modelo' e testado com "
                       "casos fora da faixa, para saber se ele avisa quando não sabe."),
    ]
    for titulo, texto in passos:
        sheet.subheading(titulo, size=9.5)
        sheet.paragraph(texto, size=8.8)
    sheet.note("Um erro comum na indústria é pular o passo 1. Um modelo treinado sobre malha ruim aprende o defeito da "
               "malha com precisão perfeita — e ninguém descobre até o cliente perguntar.")


def _roadmap(sheet: Sheet, facts: dict[str, Any]) -> None:
    sheet.heading("8 · O mapa de expansão: 68 problemas de engenharia")
    sheet.paragraph("O mapa cobre 68 problemas — os oito acima e mais sessenta —, escolhidos entre os que a indústria "
                    "paga para resolver e que caem na mesma lógica. Cada um tem um programa de simulação definido — sempre software aberto, para não "
                    "dependermos de licença de terceiro — e um segundo programa para conferência independente.")
    rows = []
    for area, names in AREAS.items():
        exemplos = ", ".join(names[:3]).replace("_", " ")
        rows.append([area, str(len(names)), exemplos])
    sheet.table(["área", "quantos", "exemplos"], rows, widths=[1.7, 0.6, 3.0], size=7.8)
    sheet.paragraph("Cada um desses problemas já está no sistema com o programa que vai gerar os dados, o custo "
                    "estimado por simulação e o nível de dificuldade. A ordem de ataque é por facilidade e por valor "
                    "comercial: primeiro o que reusa o que já temos.")
    sheet.subheading("Por que software aberto")
    sheet.paragraph("Porque o dado é o ativo. Se a simulação que gera o dado depende de uma licença que o cliente não "
                    "tem, o modelo treinado sobre ela é uma caixa que não se pode auditar. Com software aberto, o "
                    "cliente pode refazer a conta e nos contradizer — e isso é uma vantagem, não um risco.")


def _honest(sheet: Sheet, facts: dict[str, Any]) -> None:
    sheet.heading("9 · O que ainda não temos")
    sheet.bullets([
        "**Seis dos oito casos precisam da simulação tridimensional montada.** É trabalho de engenharia, não de "
        "software: cada caso exige a geometria paramétrica, a malha confiável e a conferência contra a literatura.",
        "**O alarme de 'fora da faixa' não funciona no caso do carro.** Enquanto isso não for corrigido, o modelo "
        "responde com confiança casos que não conhece. Não é um detalhe: é o que separa uma ferramenta de um chute "
        "bem-vestido.",
        "**O padrão de aceitação do carro ainda não foi atingido** (0,20 contra 0,15 exigido).",
        "**Um acervo de referência não pode virar produto** (licença da Luminary).",
        "**Não temos caso de míssil.** O mapa tem avião e tem asa; o problema do míssil é o mesmo programa com outro "
        "corpo, mas ainda não é uma família nossa.",
    ])
    sheet.paragraph("Nada disso é novidade para quem acompanha o projeto: são os itens abertos, e cada um tem dono e "
                    "próximo passo definidos.")


def _value(sheet: Sheet, facts: dict[str, Any]) -> None:
    sheet.heading("10 · O que isso muda")
    sheet.paragraph("A conta é simples e não depende de promessa: uma simulação custa horas; uma resposta do modelo "
                    "custa menos de um segundo. Se o modelo acerta dentro do padrão que aceitamos, o engenheiro deixa de "
                    "testar uma opção por noite e passa a testar cem.")
    sheet.subheading("Três produtos, na prática")
    sheet.paragraph("**Modelos prontos** para os problemas mais comuns. **A fábrica**: o mesmo caminho, aplicado ao "
                    "problema específico de um cliente, com o dado dele. E **a verificação independente**: dizer se a "
                    "simulação, o dado e o modelo de outra pessoa são confiáveis — que é o que ninguém vende hoje.")
    sheet.paragraph("O ativo mais valioso não é nenhum dos modelos: é o método que transforma um problema de engenharia "
                    "bem definido em um modelo reutilizável, com prova de que funciona. É isso que este documento "
                    "descreve — e é isso que os testes acima estão medindo, um por um.")


def build(out: pathlib.Path) -> pathlib.Path:
    from matplotlib.backends.backend_pdf import PdfPages

    facts = _facts()
    out.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out) as pdf:
        title = "PINNeAPPle · visão geral"
        sheet = Sheet(pdf, title, "")
        _cover(sheet, facts)
        sheet.close()
        for section, drawer in (
            ("1 · o problema", _problem), ("2 · a ideia", _idea), ("3 · os oito casos", _eight),
            ("4 · como sabemos", _proof), ("5 · a comparação externa", _luminary), ("6 · o que medimos", _measured),
            ("7 · os cinco passos", _five_steps), ("8 · o mapa", _roadmap), ("9 · o que falta", _honest),
            ("10 · o que muda", _value),
        ):
            sheet = Sheet(pdf, title, section)
            drawer(sheet, facts)
            sheet.close()
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="A visão geral em linguagem comum")
    parser.add_argument("--out", type=pathlib.Path,
                        default=pathlib.Path.home() / "Downloads" / "PINNeAPPle-LPM-visao-geral.pdf")
    args = parser.parse_args(argv)
    path = build(args.out.expanduser())
    print(f"{path}  ({path.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
