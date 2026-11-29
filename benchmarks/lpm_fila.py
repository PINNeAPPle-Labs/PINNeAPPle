"""A fila: o que roda, em que ordem e por quê — uma fonte só para o documento e para o PDF.

O que este módulo é
-------------------
A resposta escrita à pergunta "o que falta, e em que ordem". Cada item declara **o que é**, **por que está nesta
posição** (não "porque é importante": porque destrava o quê, ou porque depende de qual), **quanto custa** em tempo de
máquina ou de gente, e **o critério de pronto** — o número que precisa aparecer para o item sair da lista.

A ordem não é a do desejo; é a do custo de esperar:

1. o que custa minutos e muda a confiança em tudo o que já foi medido;
2. o que fecha o único caso 3-D com dado real;
3. o que faz os outros dois escopos do gêmeo rodarem de verdade;
4. a linha longa, caso por caso;
5. o que é decisão de gente, não de máquina.

Dois leitores leem daqui: :func:`markdown` escreve o documento do repositório e :func:`linhas` alimenta a tabela do
PDF em linguagem comum. Um item novo entra nesta lista e aparece nos dois — sem ninguém reescrever o PDF à mão.

O que este módulo **não** faz
----------------------------
Não executa nada e não marca nada como feito: ``estado`` é o que alguém mediu, e um item só sai daqui com o critério
de pronto satisfeito e o número escrito.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["Item", "FILA", "PIPELINES", "por_estado", "markdown", "linhas", "resumo"]


@dataclass(frozen=True)
class Item:
    """Uma linha da fila: o que é, por que aqui, quanto custa e o que precisa aparecer para sair."""

    n: int
    id: str
    titulo: str
    o_que: str
    porque_aqui: str
    quanto: str
    pronto_quando: str
    estado: str = "espera"          # rodando | pronto | espera | decisao
    depende: str = ""
    onde: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {**self.__dict__}


# ---------------------------------------------------------------------------
# Os pipelines que rodam — o que cada solver faz, em palavras de gente
# ---------------------------------------------------------------------------

PIPELINES: tuple[dict[str, str], ...] = (
    {"nome": "Escoamento (OpenFOAM)", "para": "onde o fluido passa: velocidade, pressão, perda de carga e o desgaste "
     "que as partículas causam na parede",
     "hoje": "roda nesta máquina, e o resultado foi conferido contra uma fórmula fechada (erro de 19,7 % na perda de "
             "carga de um tubo reto)",
     "tempo": "2 minutos por caso típico",
     "casos": "29 famílias no catálogo"},
    {"nome": "Estrutura (CalculiX)", "para": "quanta tensão o material aguenta, onde ele cede e quantos ciclos ainda "
     "restam antes da trinca",
     "hoje": "roda nesta máquina, e o resultado foi conferido contra a fórmula do vaso de pressão (erro de 1,2 %)",
     "tempo": "30 segundos por caso típico",
     "casos": "12 famílias no catálogo"},
    {"nome": "Eletromagnetismo (Elmer)", "para": "campo magnético, corrente e a perda que aquece motores, bobinas e "
     "barramentos",
     "hoje": "roda dentro de um contentor (a imagem está instalada); falta o gerador de caso, que é o próximo item",
     "tempo": "1 minuto por caso, estimado",
     "casos": "4 famílias no catálogo"},
    {"nome": "Reservatório (OPM Flow)", "para": "quanto óleo e água saem de um campo ao longo dos anos, e com que "
     "pressão",
     "hoje": "NÃO roda: o programa não tem imagem pronta nem pacote para este sistema; o caminho é compilá-lo",
     "tempo": "10 minutos por cenário, estimado",
     "casos": "1 família no catálogo (SPE10)"},
)


# ---------------------------------------------------------------------------
# A fila
# ---------------------------------------------------------------------------

FILA: tuple[Item, ...] = (
    Item(0, "shift_wing", "Terminar o treino da asa (Luminary)",
         "o primeiro modelo da comparação externa, rodando 600 épocas sobre os 81 casos do acervo",
         "está em execução e é ele que produz o número da comparação; parar agora perderia 4 horas",
         "termina por volta das 21:20", "o cartão com o erro fora da amostra escrito nele",
         estado="rodando", onde="python -m benchmarks.lpm_campaign --families pp_shift_wing --scale full"),
    Item(1, "ood_shift_wing", "Religar o alarme no modelo da asa",
         "recalcular a referência do alarme de fora da faixa com o modelo que acabou de ser treinado — o alarme "
         "media só o formato da peça, e num caso em que o formato é sempre o mesmo (o carro) ele ficava sem "
         "referência e nunca tocava",
         "custa cinco minutos e é o que decide se o número da asa pode ser usado: um modelo que não avisa quando não "
         "sabe entrega o erro com cara de resultado",
         "5 minutos de máquina", "as dez sondas de fora da faixa medidas, com o número de acusadas escrito no cartão",
         depende="0", onde="python -m benchmarks.lpm_ood_rebuild ~/lpm-campaign/pp_shift_wing"),
    Item(2, "ood_todas", "Religar o alarme nos outros modelos já treinados",
         "o mesmo comando, um por modelo: asa, carro, aerofólio, bocal, cavidade",
         "mesma razão do item 1, e é barato enquanto o resto da fila espera",
         "10 minutos de máquina", "todos os cartões com o número de sondas acusadas medido, nenhum com referência "
         "vazia", depende="1", onde="python -m benchmarks.lpm_ood_rebuild ~/lpm-campaign/*"),
    Item(3, "car", "Fazer o carro caber no padrão",
         "o único caso tridimensional com dado real de simulação está em 0,203 de erro contra 0,15 exigidos",
         "é o caso que prova que o método funciona em 3-D com dado de verdade; enquanto não fecha, o carro é vendido "
         "como caso de solver, não de modelo",
         "1 hora de máquina", "erro fora da amostra ≤ 0,15, ou a decisão escrita de mudar o padrão (com o motivo)",
         depende="2", onde="python -m benchmarks.lpm_campaign --families pp_car --scale full"),
    Item(4, "elmer", "Fazer o eletromagnetismo rodar de ponta a ponta",
         "escrever o caso do Elmer (arquivo .sif) a partir das dimensões, como já é feito para o escoamento e a "
         "estrutura, e conferir contra um caso com fórmula fechada (indutância de um solenoide)",
         "o programa já roda no contentor; o que falta é a peça que transforma dimensões em caso — e é ela que faz o "
         "terceiro escopo do gêmeo sair do papel",
         "meio dia de trabalho", "um caso escrito, resolvido e comparado com a fórmula, com o erro ao lado",
         depende="2", onde="app/gemeo/artefatos.py (na API)"),
    Item(5, "opm", "Fazer o reservatório rodar",
         "construir a imagem do OPM Flow e rodar o caso de referência SPE10",
         "é o quarto escopo do gêmeo e o único que não roda hoje; a compilação é longa mas não depende de mais nada",
         "1 a 2 dias de máquina", "o SPE10 rodando e a curva de produção comparada com a da literatura",
         depende="2", onde="imagem a construir a partir do opm-simulators"),
    Item(6, "wing3d", "Converter a asa tridimensional (6 conversões, a 1ª)",
         "geometria paramétrica, malha e campo para a asa 3-D — o modelo da Luminary que mais perto está do que já "
         "rodamos",
         "é a conversão que valida o caminho 3-D inteiro; as outras cinco repetem o que ela ensinar",
         "3 a 5 horas de máquina", "caso resolvido, conferido contra a literatura, com o campo guardado",
         depende="5", onde="pinneapple_neural/lpm_families_3d.py"),
    Item(7, "pump", "Converter a bomba (2ª de 6)",
         "o escoamento dentro de uma bomba, com o rotor girando",
         "tem uma conferência limpa (a curva de altura versus vazão), que é o que se cobra de uma máquina hidráulica",
         "4 a 6 horas de máquina", "curva de altura comparada com a do catálogo do fabricante", depende="6",
         onde="pinneapple_neural/lpm_families_3d.py"),
    Item(8, "coldplate", "Converter a placa fria (3ª de 6)",
         "o resfriamento de uma bateria: calor passando do sólido para o líquido",
         "é o caso de dois materiais ao mesmo tempo, e a bateria é um dos nove modelos deles",
         "3 a 5 horas de máquina", "temperatura de parede comparada com a de um ensaio publicado", depende="7",
         onde="pinneapple_neural/lpm_families_3d.py"),
    Item(9, "marine", "Converter o casco (4ª de 6)",
         "o escoamento em volta de um casco de submarino, com a esteira",
         "geometria mais difícil que as anteriores, e a verificação é a resistência medida em tanque",
         "4 a 6 horas de máquina", "resistência comparada com a de um modelo de tanque publicado", depende="8",
         onde="pinneapple_neural/lpm_families_3d.py"),
    Item(10, "aircraft", "Converter a aeronave inteira (5ª de 6)",
         "a aeronave completa, que cobre **dois** dos nove modelos deles: a asa-corporpo e o míssil",
         "entra aqui porque o míssil deles é o mesmo programa com outro corpo — converter esta família resolve dois "
         "nomes da comparação de uma vez",
         "5 a 8 horas de máquina", "campo de pressão conferido contra dado publicado, corpo e asa", depende="9",
         onde="pinneapple_neural/lpm_families_3d.py"),
    Item(11, "carcrash", "Converter a colisão (6ª de 6)",
         "o impacto de um veículo contra uma barreira, com deformação permanente",
         "é o mais caro e o menos parecido com os outros: dinâmica explícita, não escoamento nem estrutura estática",
         "8 a 12 horas de máquina", "deformação e força de impacto comparadas com as de um ensaio publicado",
         depende="10", onde="pinneapple_neural/lpm_families_3d.py"),
    Item(12, "missile", "Criar a família do míssil",
         "corpo esbelto com aletas, em ângulo de ataque alto — a nona família deles, que não temos",
         "depende da família da aeronave (item 10), que empresta a malha e o caso de verificação",
         "1 dia de trabalho + 2 a 6 horas por caso", "família no catálogo com geometria, referência, tolerância e o "
         "campo verificado", depende="10", onde="pinneapple_neural/lpm_roadmap.py (EXTRAS) e lpm_families_3d.py"),
    Item(13, "licenca", "Decidir o que se publica",
         "o acervo de referência é de uso não comercial: serve para medir, não para virar produto",
         "a regra já está no código (um modelo tocado por ele só pode ser declarado `validation-only`); o que falta é "
         "uma decisão de gente, e ela não bloqueia nenhum item acima",
         "uma conversa", "a decisão escrita na página do relatório e no cartão do modelo",
         estado="decisao", onde="docs/campaign/lpm-fila.md"),
)


# ---------------------------------------------------------------------------
# Leitores
# ---------------------------------------------------------------------------

def por_estado(estado: str) -> list[Item]:
    return [i for i in FILA if i.estado == estado]


def resumo() -> dict[str, Any]:
    """Os números do cabeçalho: quantos rodando, quantos esperando e quanto tempo de máquina a fila cobra."""
    import re

    horas = 0.0
    for item in FILA:
        if "hora" not in item.quanto:
            continue
        faixa = re.search(r"(\d+)\s*(?:a|–|-|to)\s*(\d+)\s*horas", item.quanto.replace("–", "–"))
        if faixa:
            horas += float(faixa.group(2))
    return {"n": len(FILA), "rodando": len(por_estado("rodando")), "esperando": len(por_estado("espera")),
            "decisao": len(por_estado("decisao")), "horas_estimadas_no_topo": horas}


def linhas() -> list[dict[str, str]]:
    """A fila em linguagem comum, para a tabela do PDF: ordem, o que é, por quê e quanto custa."""
    simbolo = {"rodando": "agora", "espera": "na fila", "decisao": "decisão"}
    return [{"n": str(i.n), "o_que": i.titulo, "porque": i.porque_aqui, "quanto": i.quanto,
             "estado": simbolo.get(i.estado, i.estado)} for i in FILA]


def markdown() -> str:
    """O documento do repositório, gerado da mesma lista — para o registro e o papel não divergirem."""
    r = resumo()
    partes = [
        "# A fila, em ordem",
        "",
        "Este documento é gerado de `benchmarks/lpm_fila.py`: a lista é o dado, e o texto sai dela. Um item novo entra",
        "na lista e aparece aqui — sem ninguém reescrever o documento à mão.",
        "",
        f"**Hoje:** {r['n']} itens — {r['rodando']} rodando, {r['esperando']} na fila, {r['decisao']} esperando decisão",
        "de gente. A ordem não é a do desejo, é a do custo de esperar: primeiro o que custa minutos e muda a confiança",
        "no que já foi medido, depois o que fecha o único caso tridimensional com dado real, depois o que faz os outros",
        "escopos do gêmeo rodarem, depois a linha longa, e por último o que é decisão, não máquina.",
        "",
        "## O que vai rodar",
        "",
        "| pipeline | para que serve | roda hoje? | tempo por caso |",
        "|---|---|---|---|",
    ]
    for p in PIPELINES:
        partes.append(f"| {p['nome']} | {p['para']} | {p['hoje']} | {p['tempo']} |")
    partes += ["", "## A fila", ""]
    for item in FILA:
        marca = {"rodando": "**rodando agora**", "espera": "na fila", "decisao": "decisão"}[item.estado]
        partes += [
            f"### {item.n}. {item.titulo} — {marca}",
            "",
            f"**O que é.** {item.o_que}",
            "",
            f"**Por que aqui.** {item.porque_aqui}",
            "",
            f"**Quanto custa.** {item.quanto}",
            "",
            f"**Sai da fila quando.** {item.pronto_quando}",
            "",
        ]
        if item.depende:
            partes.append(f"**Depende de.** item {item.depende}")
            partes.append("")
        if item.onde:
            partes.append(f"**Onde.** `{item.onde}`")
            partes.append("")
    partes += [
        "## O que não está nesta fila, e por quê",
        "",
        "- **Ligar o Elmer e o OPM no gêmeo** já está no item 4 e no item 5: a detecção dos dois existe, o que falta é o",
        "  gerador de caso do Elmer e a imagem do OPM.",
        "- **Mais famílias de gêmeo** (novos sistemas com gabarito) não entram antes de os quatro escopos rodarem: um",
        "  gabarito novo sobre um escopo que não roda multiplica promessa, não capacidade.",
        "- **A tela do gêmeo** não tem pendência: ela desenha as quatro fases e escreve os casos do escoamento e da",
        "  estrutura hoje.",
        "",
    ]
    return "\n".join(partes)


if __name__ == "__main__":  # pragma: no cover
    import pathlib
    import sys

    destino = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else None
    texto = markdown()
    if destino:
        destino.write_text(texto, encoding="utf-8")
        print(f"{destino} ({len(texto)} caracteres)")
    else:
        print(texto)
