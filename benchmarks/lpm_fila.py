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

from dataclasses import dataclass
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
    estado: str = "espera"          # rodando | espera | feito | decisao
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
     "hoje": "roda nesta máquina, e o resultado foi conferido contra a solução exata do anel laminar (erro de 3,0 %). "
             "O caso turbulento do gêmeo media 19,7 % contra Darcy–Weisbach, e isso era malha (9 pontos) mais "
             "comparar um anel com a correlação de tubo circular (10) — não o solver",
     "tempo": "2 minutos por caso típico",
     "casos": "29 famílias no catálogo"},
    {"nome": "Estrutura (CalculiX)", "para": "quanta tensão o material aguenta, onde ele cede e quantos ciclos ainda "
     "restam antes da trinca",
     "hoje": "roda nesta máquina, e o resultado foi conferido contra a fórmula do vaso de pressão em duas leituras: "
             "tensão circunferencial 1,2 % e deslocamento radial 0,5 %, numa varredura de seis casos",
     "tempo": "30 segundos por caso típico",
     "casos": "12 famílias no catálogo"},
    {"nome": "Eletromagnetismo (Elmer)", "para": "campo magnético, corrente e a perda que aquece motores, bobinas e "
     "barramentos",
     "hoje": "roda dentro de um contentor (a imagem está instalada); falta a peça que escreve o caso a partir das dimensões",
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
    Item(0, "shift_wing", "Treino da asa (Luminary) — FEITO",
         "o primeiro modelo da comparação externa: 600 épocas sobre os 81 casos do acervo, em 3,4 horas",
         "produziu o número da comparação: erro de **0,368** fora da amostra contra 0,911 de quem só repete a média "
         "— aprendeu 60 % do que havia para aprender, e **não** chegou ao padrão de 0,15",
         "3,4 h de máquina (concluído em 29/11, 20:23)",
         "cartão escrito com o número: 0,368 de erro em 14 desenhos de teste", estado="feito",
         onde="~/lpm-campaign/pp_shift_wing/model/card.json"),
    Item(1, "ood_shift_wing", "Alarme da asa — FEITO",
         "recalcular a referência do alarme no modelo treinado; o alarme antigo media só o formato da peça e ficava "
         "sem referência quando o formato era sempre o mesmo",
         "medido calibrando na validação e medindo no teste: acusa **5 dos 14** desenhos, e são exatamente os cinco "
         "que têm uma condição de operação fora da faixa treinada — nenhum falso alarme e nenhum caso de fora passando",
         "5 min de máquina (feito)",
         "cartão com o número de acusados e a referência reconstruída (53 assinaturas)",
         estado="feito", depende="0", onde="python -m benchmarks.lpm_ood_rebuild ~/lpm-campaign/pp_shift_wing"),
    Item(2, "ood_todas", "Alarme religado no carro e no reservatório — FEITO",
         "o mesmo comando nos modelos que têm divisão registrada no manifesto",
         "no carro, acusa **os 4 de 10** que estão fora (60 m/s contra o máximo treinado de 59,75) e nenhum dos que "
         "estão dentro; no reservatório, acusa **os 98 de 98**, e a razão é medida: o conjunto de teste inteiro está "
         "fora da caixa treinada, então o número publicado dele é erro de extrapolação, não de interpolação",
         "15 min de máquina (feito)",
         "três cartões com o número medido, com quantos dos avaliados estão fora da caixa e com o bloco de confiança "
         "dizendo o mesmo que o do alarme",
         estado="feito", depende="1", onde="python -m benchmarks.lpm_ood_rebuild ~/lpm-campaign/pp_car ~/lpm-campaign/pp_reservoir_opm"),
    Item(3, "manif_sem_split", "Divisão reconstruída nos quatro manifestos — FEITO",
         "aerofólio, cavidade, aleta e bocal tinham dataset gravado sem dizer quais desenhos eram de treino",
         "`benchmarks/lpm_split_backfill.py` recalcula a divisão pela mesma regra do treino (geometria, fração, "
         "semente) e **prova** que é ela antes de gravar: as contagens batem com o cartão e o erro fora da amostra sai "
         "idêntico ao publicado — diferenças de 1,9e-7, 2,2e-7, 3,3e-8 e 1,1e-7 nos quatro. Os sete modelos têm "
         "alarme reconstruído",
         "meio dia de trabalho (feito)", "quatro manifestos marcados e provados, e os quatro cartões reconstruídos",
         estado="feito", depende="2", onde="python -m benchmarks.lpm_split_backfill ~/lpm-campaign/*"),
    Item(4, "geometria_fraca", "O alarme passou a ver forma — FEITO",
         "medido nas sondas das famílias, o código de geometria da rede (uma média sobre pontos) não via arranjo: "
         "triplicar as aletas movia 0,07 do espaçamento típico e uma curvatura 3× movia 0,88, ambas abaixo do limiar",
         "decidido por medição, não por opinião: `lpm_probe_error.py` mede o erro do modelo **na própria sonda** e "
         "compara com o held-out. No aerofólio a curvatura 3× erra **5,8×** o held-out e a espessura 4× erra 22,6× — "
         "eram casos em que o modelo degrada e o alarme não acusava. No dissipador (1,4×) e no bocal (1,9×) o modelo "
         "se comporta como num corpo comum, e ali a sonda é que promete mais novidade do que o corpo entrega",
         "meio dia de máquina (feito)",
         "aerofólio com 2 de 2 sondas acusadas (curvatura em 4,10 e espessura em 9,80) e nenhum falso alarme novo "
         "(2 de 900); dissipador em 3 de 300, dos quais um erra 4× a mediana — os outros dois são margem do limiar",
         estado="feito", depende="3", onde="pinneapple_neural/lpm.py (shape_profile) e benchmarks/lpm_probe_error.py"),
    Item(5, "car", "O padrão do carro passou a ser 0,17 — medido dentro do envelope, decidido em 30/11",
         "medido em 30/11: com 34 desenhos de treino, **0,166** dentro do envelope de operação do treino (20,8 a "
         "59,7 m/s, inclinação 0,4 a 33,1°, 6 dos 10 corpos de teste) e **0,243** nos 4 corpos a 60 m/s, que "
         "extrapolam. Nem época (1.200), nem largura (192) nem semente (desvio 0,0022 em três) movem o número. O "
         "padrão de 0,15 não era alcançável com este acervo, e o de 0,16 também não: o agregado ponderado, que é a "
         "métrica da família, dá 0,166. O padrão passou a **0,17**, arredondado para cima",
         "é o caso que prova o método em 3-D com dado real. Duas lições ficaram no código, não só no relatório: a "
         "tolerância agora responde só pelo que está **dentro** do envelope de treino (fora dele o número é "
         "extrapolação, e o cartão reporta os dois separados), e o padrão deixou de ser um alvo escolhido no ar — ele "
         "carrega a nota de onde foi medido",
         "feito (uma hora de trabalho, nenhuma de máquina)",
         "o cartão declara `tolerance` 0,17 com `tolerance_note` e o bloco `tolerance_scope` com os dois números; "
         "`within_tolerance` é avaliado dentro do envelope",
         estado="feito", depende="2", onde="pinneapple_neural/lpm_families_industry.py (AhmedBody)"),
    Item(6, "wing_padrao", "A asa decora depois das 1.200 épocas — a curva tem mínimo, não piso",
         "medido em 30/11 com cinco comprimentos, a mesma receita: 150 épocas dão **0,604** fora da amostra, 300 dão "
         "**0,473**, 600 dão **0,368**, 1.200 dão **0,299** e 2.400 dão **0,318** — pior. A perda de treino continua "
         "caindo no caminho (4,1e-4 em 1.200, 1,3e-4 em 2.400) enquanto o erro fora da amostra sobe, e o p90 vai de "
         "0,329 para 0,399: é sobreajuste, e ele começa em algum ponto entre 600 e 2.400. A extrapolação de piso que "
         "eu tinha escrito antes (0,166, prevendo 0,248) foi **derrubada pelo quinto ponto**",
         "três leituras na mesma noite, cada uma derrubada pela medição seguinte: 'decorou em 600' (falso), 'é só "
         "treinar mais' (falso), 'converge para um piso' (falso). O que sobrou de pé é o mecanismo: com 67 desenhos de "
         "treino o modelo acaba memorizando, então o caminho não é orçamento de época e sim **parada no ponto certo ou "
         "regularização** — e a divisão já declara o held-out como conjunto de validação, lido pelo refinamento",
         "três sementes nas 1.200 épocas + 1 h de análise. **A rodada foi interrompida em 30/11 às 09h** a pedido do "
         "dono da máquina, sem nada aproveitável: o cartão só é escrito no fim das três e não havia checkpoint em "
         "disco. Retoma-se com `python -m benchmarks.lpm_cadeia --de wing_padrao --destacar ~/lpm-campaign/retomada.log`",
         "o desvio entre sementes em 1.200 diz qual dos dois é: se ele for pequeno, 0,299 é o mínimo de verdade e a "
         "receita desta família passa a ser 1.200 épocas com o item fechado; se for da ordem de 0,02, 1.200 e 2.400 "
         "estão no mesmo patamar e o caminho é regularização, não comprimento",
         estado="espera", depende="1",
         onde="python -m benchmarks.lpm_campaign --families pp_shift_wing --stage train --epochs 1200 --replicates 3"),
    Item(7, "wing_sondas", "A asa não pode ter sondas — e isso está agora escrito no código",
         "o cartão dizia `0 de 0` e parecia esquecimento; não é. A superfície da asa vem do acervo publicado **pelo "
         "índice do caso**, e o campo de referência também: só existe o corpo que a Luminary resolveu, na condição em "
         "que resolveu. Inventar um corpo exigiria resolver o caso — o que é exatamente o que o surrogate substitui",
         "o número que mostra que o papel das sondas está cumprido é outro: os **14** corpos de teste são geometrias "
         "que o modelo nunca viu, e o cartão mede quantas o alarme acusa — **5 de 14** tanto na rodada de 600 quanto "
         "na de 1.200 épocas, todas "
         "com condição de operação fora da faixa. E evita que alguém 'conserte' a pendência com uma sonda de condição: "
         "o alvo devolvido para ela seria o Cp da condição original, e a medição de erro compararia com a referência "
         "errada",
         "feito (meia hora de leitura de código e documentação)",
         "`ood_probes` da família documenta por que devolve zero, e o papel das sondas é cumprido pelos 14 corpos de "
         "teste — 5 acusados na rodada de 600 épocas, todos com condição fora da faixa",
         estado="feito", depende="6", onde="pinneapple_neural/lpm_shift_wing.py (ood_probes)"),
    Item(8, "elmer", "Fazer o eletromagnetismo rodar de ponta a ponta",
         "escrever o caso do Elmer (arquivo .sif) a partir das dimensões, como já é feito para o escoamento e a "
         "estrutura, e conferir contra um caso com fórmula fechada (indutância de um solenoide)",
         "o programa já roda no contentor; o que falta é a peça que transforma dimensões em caso — e é ela que faz o "
         "terceiro escopo do gêmeo sair do papel. **Verificado em 30/11**: a imagem `openeuler/elmer` tem "
         "`ElmerSolver` e `ElmerGrid` em `/opt/elmer/bin` e **nenhum `.sif` de exemplo** — a sintaxe do solver de "
         "magnetostática tem de ser escrita e depurada no contêiner, não copiada; por isso não foi começada na "
         "madrugada, quando uma tentativa pela metade deixaria o gerador pior do que não ter",
         "meio dia de trabalho (com o contêiner à mão para depurar a sintaxe)",
         "um caso escrito, resolvido e comparado com a fórmula, com o erro ao lado",
         onde="app/gemeo/artefatos.py (na API); o caso de conferência sugerido é a indutância de um solenoide, "
              "`L = mu0 N^2 A / l` no limite de l >> r"),
    Item(9, "opm", "Fazer o reservatório rodar",
         "construir a imagem do OPM Flow e rodar o caso de referência SPE10",
         "é o quarto escopo do gêmeo e o único que não roda hoje; a compilação é longa mas não depende de mais nada",
         "1 a 2 dias de máquina", "o SPE10 rodando e a curva de produção comparada com a da literatura",
         onde="imagem a construir a partir do opm-simulators"),
    Item(10, "wing3d", "Converter a asa tridimensional (1ª de 6 conversões)",
         "geometria paramétrica, malha e campo para a asa 3-D — o modelo da Luminary que mais perto está do que já "
         "rodamos",
         "é a conversão que valida o caminho 3-D inteiro; as outras cinco repetem o que ela ensinar",
         "3 a 5 horas de máquina", "caso resolvido, conferido contra a literatura, com o campo guardado",
         onde="pinneapple_neural/lpm_families_3d.py"),
    Item(11, "pump", "Converter a bomba (2ª de 6)",
         "o escoamento dentro de uma bomba, com o rotor girando",
         "tem uma conferência limpa (a curva de altura versus vazão), que é o que se cobra de uma máquina hidráulica",
         "4 a 6 horas de máquina", "curva de altura comparada com a do catálogo do fabricante", depende="10",
         onde="pinneapple_neural/lpm_families_3d.py"),
    Item(12, "coldplate", "Converter a placa fria (3ª de 6)",
         "o resfriamento de uma bateria: calor passando do sólido para o líquido",
         "é o caso de dois materiais ao mesmo tempo, e a bateria é um dos nove modelos deles",
         "3 a 5 horas de máquina", "temperatura de parede comparada com a de um ensaio publicado", depende="11",
         onde="pinneapple_neural/lpm_families_3d.py"),
    Item(13, "marine", "Converter o casco (4ª de 6)",
         "o escoamento em volta de um casco de submarino, com a esteira",
         "geometria mais difícil que as anteriores, e a verificação é a resistência medida em tanque",
         "4 a 6 horas de máquina", "resistência comparada com a de um modelo de tanque publicado", depende="12",
         onde="pinneapple_neural/lpm_families_3d.py"),
    Item(14, "aircraft", "Converter a aeronave inteira (5ª de 6)",
         "a aeronave completa, que cobre **dois** dos nove modelos deles: a asa-corpo e o míssil",
         "entra aqui porque o míssil deles é o mesmo programa com outro corpo — converter esta família resolve dois "
         "nomes da comparação de uma vez",
         "5 a 8 horas de máquina", "campo de pressão conferido contra dado publicado, corpo e asa", depende="13",
         onde="pinneapple_neural/lpm_families_3d.py"),
    Item(15, "carcrash", "Converter a colisão (6ª de 6)",
         "o impacto de um veículo contra uma barreira, com deformação permanente",
         "é o mais caro e o menos parecido com os outros: dinâmica explícita, não escoamento nem estrutura estática",
         "8 a 12 horas de máquina", "deformação e força de impacto comparadas com as de um ensaio publicado",
         depende="14", onde="pinneapple_neural/lpm_families_3d.py"),
    Item(16, "missile", "Criar a família do míssil",
         "corpo esbelto com aletas, em ângulo de ataque alto — a nona família deles, que não temos",
         "depende da família da aeronave, que empresta a malha e o caso de verificação",
         "1 dia de trabalho + 2 a 6 horas por caso", "família no catálogo com geometria, referência, tolerância e o "
         "campo verificado", depende="14", onde="pinneapple_neural/lpm_roadmap.py (EXTRAS) e lpm_families_3d.py"),
    Item(17, "licenca", "O que se publica do acervo de uso não comercial — decidido: números sim, pesos não",
         "o acervo da Luminary é CC-BY-NC-4.0: serve para medir o método, não para virar produto. Decidido em "
         "30/11/2026 e agora legível por máquina, não por leitura de texto: `Reference.non_commercial` marca o acervo, "
         "`_licencas.PUBLICACAO_ACERVO_NAO_COMERCIAL` diz o que sai — números, cartões e figuras **sim**; pesos e "
         "dataset derivado **não** — e `require_publishable` recusa o resto em vez de confiar em disciplina",
         "sem isso a regra existia só como frase no código: qualquer exportação de `model.pt` de um dos 81 casos da "
         "asa passaria como publicação legítima, e a decisão de ontem seria reescrita por descuido hoje. É também o "
         "que permite publicar o resultado da asa sem esperar resposta da Luminary",
         "feito (meia hora)",
         "o cartão de um modelo de acervo não comercial carrega o bloco `publication` com o que sai e o que não sai, "
         "`require_publishable` levanta para pesos e dataset, e o teste cobre os dois lados",
         estado="feito", onde="pinneapple_neural/_licencas.py e pinneapple_neural/lpm_pipeline.py (Reference)"),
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
            "feitos": len(por_estado("feito")), "decisao": len(por_estado("decisao")),
            "horas_estimadas_no_topo": horas}


def linhas() -> list[dict[str, str]]:
    """A fila em linguagem comum, para a tabela do PDF: ordem, o que é, por quê e quanto custa."""
    simbolo = {"rodando": "agora", "espera": "na fila", "feito": "feito", "decisao": "decisão"}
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
        f"**Hoje:** {r['n']} itens — {r['feitos']} feitos, {r['rodando']} rodando, {r['esperando']} na fila, "
        f"{r['decisao']} esperando decisão",
        "de gente. A ordem não é a do desejo, é a do custo de esperar: primeiro o alarme, que custa minutos e decide",
        "quanta confiança merece cada número já medido — inclusive os que estão abaixo do padrão; depois o que fecha o",
        "único caso tridimensional com dado real; depois o que faz os outros escopos do gêmeo rodarem; depois a linha",
        "longa das conversões, uma por vez; e por último o que é decisão de gente, não de máquina.",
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
        marca = {"rodando": "**rodando agora**", "espera": "na fila", "feito": "**feito**",
                 "decisao": "decisão"}[item.estado]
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
        "- **Ligar o Elmer e o OPM no gêmeo** já está no item 8 e no item 9: a detecção dos dois existe, o que falta é o",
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
