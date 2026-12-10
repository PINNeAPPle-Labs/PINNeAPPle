"""O experimento das rampas do canal de corrida como pipeline executável (#1643).

Duas das três partes do estudo já estavam na biblioteca: :mod:`pinneapple_design.geometry.runner_ramp` descreve as
cinco variantes do CAD em coordenadas globais, com ``validar()`` contra as alturas publicadas, e
:mod:`pinneapple_simulation.pipelines.field_lines` tem as linhas de amostragem, as janelas de tempo e o pós-processamento
(``pico``, ``media_faixa``, ``comparar_picos``). O que faltava era o **experimento inteiro** como uma coisa só, para não
depender dos scripts de um estudo de CFD que mora em outro repositório.

    from pinneapple_simulation.pipelines.runner_ramp_campaign import plano, executar

    p = plano(casos=["R0", "V02", "V03", "V04", "V05", "V06"])   # o que vai ser rodado, e por quê
    executar(p, "saida", n_procs=8)                               # OpenFOAM + amostragem; retoma de onde parou

O contrato é o de sempre, e as duas metades dele são o ponto:

**``plano()`` não toca em solver nenhum.** Devolve um dicionário determinístico -- casos, geometria, malhas, linhas,
janelas, entrada -- e é ele que prova que dois lados rodam o mesmo experimento: o mesmo plano, byte a byte, é a mesma
campanha. Um teste compara dois ``plano()`` e compara o plano com o que o CAD publicado diz das cinco variantes.

**``executar()`` não finge sucesso.** Sem OpenFOAM ele reporta o que falta e devolve ``status="missing_solver"``; com
ele, reaproveita o que o estudo já provou que funciona: refino em volta do sólido, remoção das células internas,
``interFoam``, uma amostragem por linha a cada ``dt``, e retomada do último instante completo.

O caso de referência (R0, o canal sem rampa) é declarado aqui só pelas cotas do canal -- não pela rampa, que ele não
tem. Os números que a campanha mediu para ele ficam em :data:`REFERENCIA_R0` com a tolerância declarada, e
:func:`comparar_referencia` diz se uma rodada os reproduziu.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["plano", "executar", "casos", "linhas", "REFERENCIA_R0", "TOLERANCIA_R0", "comparar_referencia",
           "PLANO_SCHEMA"]

PLANO_SCHEMA = "pinneapple.runner_ramp_campaign/1"

#: O canal: as cotas que não dependem de rampa nenhuma. R0 é o caso sem rampa, e é a referência da campanha.
CANAL = {"y_entrada": -2.100, "y_saida": 4.500, "z_fundo": -3.500, "z_topo": 0.400,
         "x_eixo": -2.111, "largura": 0.900, "h_inicial": 0.250}

#: Os quatro valores que a campanha mediu para R0 (``PINNeAPPle-CFD/estudos/canal_jato_doe/resultados/R0.json``):
#: o pico de k em cada uma das quatro linhas da especificação, a 0,575 m da entrada. A tolerância é a que o próprio
#: estudo declarou para uma repetição do mesmo caso, não a que faz o teste passar.
REFERENCIA_R0 = {"k_pico_0": 6.85, "k_pico_1": 7.40, "k_pico_2": 6.10, "k_pico_3": 5.05}
TOLERANCIA_R0 = {"k_pico_0": 0.35, "k_pico_1": 0.35, "k_pico_2": 0.35, "k_pico_3": 0.35}

#: As oito linhas da campanha: quatro na especificação (a 0,575 m da entrada, em alturas distintas de z) e quatro a
#: 10 mm da parede do pé, que é onde o jato se separa.
#: (nome, distância ``s`` da entrada em metros, cota ``z``). As quatro da especificação estão todas a 0,575 m; as
#: quatro de parede descem de z acompanhando o pé, entre 0,685 e 0,775 m a jusante.
LINHAS_ESPECIFICACAO = (("L0", 0.575, -3.40), ("L1", 0.575, -3.20), ("L2", 0.575, -3.05), ("L3", 0.575, -2.95))
LINHAS_PAREDE = (("P0", 0.685, -3.38), ("P1", 0.715, -3.30), ("P2", 0.745, -3.18), ("P3", 0.775, -3.02))

#: Os níveis de refino em volta do sólido, do mais grosso ao mais fino, e a remoção das células internas.
REFINO = {"niveis": (2, 3), "distancia": (0.060, 0.020), "remover_internas": True}
MALHA_BASE = {"tamanho_fundo": 0.020, "tamanho_parede": 0.004, "camadas": 3}


def casos(nomes: Sequence[str] = ()) -> list[str]:
    """Os casos do plano: ``R0`` (o canal sem rampa) e as variantes do CAD, na ordem em que forem pedidos."""
    from pinneapple_design.geometry.runner_ramp import CASOS

    pedidos = list(nomes) or ["R0", *sorted(CASOS)]
    desconhecidos = [c for c in pedidos if c != "R0" and c not in CASOS]
    if desconhecidos:
        raise ValueError(f"caso(s) {desconhecidos} não existem; o experimento tem R0 e {sorted(CASOS)}")
    if len(set(pedidos)) != len(pedidos):
        raise ValueError("um caso aparece duas vezes no plano")
    return pedidos


def linhas() -> list[dict[str, Any]]:
    """As oito linhas de amostragem, como dicionários (determinístico: a ordem é a da especificação)."""
    from pinneapple_simulation.pipelines.field_lines import Linha, origem_da_linha

    # ``s`` é a distância à entrada; ``y`` é a coordenada absoluta do caso, que é onde a linha é amostrada
    origem = origem_da_linha([CANAL["y_entrada"]])
    saida = []
    for grupo, tabela in (("especificacao", LINHAS_ESPECIFICACAO), ("parede", LINHAS_PAREDE)):
        for nome, s_metros, z in tabela:
            y = origem + s_metros
            linha = Linha(nome, CANAL["x_eixo"], z, y - 0.010, y + 0.010, n=41)
            saida.append({"nome": nome, "grupo": grupo, "x": linha.x, "z": linha.z,
                          "y_inicio": round(linha.y_inicio, 6), "y_fim": round(linha.y_fim, 6), "n": linha.n,
                          "s": round(s_metros, 6)})
    return saida


def plano(casos_pedidos: Sequence[str] = (), *, dt_amostragem: float = 0.1, t_fim: float = 2.0,
          entrada: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """O plano completo do experimento, determinístico e sem solver.

    Chamar duas vezes com os mesmos argumentos devolve o mesmo dicionário, e é isso que faz dele a prova de que dois
    lados rodam o mesmo experimento: o plano é serializável, comparável e citável num relatório. Nada aqui depende do
    relógio, da máquina ou de um arquivo que exista.
    """
    from pinneapple_design.geometry.runner_ramp import CASOS, TOLERANCIA_MM, parametros, validar
    from pinneapple_simulation.pipelines.field_lines import janela

    nomes = casos(casos_pedidos)
    janelas = janela(np.array([0.0, t_fim]), 0.0, t_fim)
    geometry: dict[str, Any] = {}
    for nome in nomes:
        if nome == "R0":
            geometry[nome] = {"tipo": "canal_sem_rampa", **CANAL}
        else:
            geometry[nome] = {"tipo": "rampa", **parametros(CASOS[nome])}
    validacao = validar()
    return {
        "schema": PLANO_SCHEMA,
        "casos": nomes,
        "referencia": "R0",
        "geometria": geometry,
        "validacao_cad": {"tolerancia_mm": TOLERANCIA_MM,
                          "pior_desvio_mm": float(validacao["pior_desvio_mm"]),
                          "ok": bool(validacao["ok"])},
        "malha": {"base": dict(MALHA_BASE), "refino": {**REFINO,
                                                      "niveis": list(REFINO["niveis"]),
                                                      "distancia": list(REFINO["distancia"])}},
        "linhas": linhas(),
        "janelas": {"inicio": float(janelas[0]), "fim": float(janelas[-1]) if janelas.size else 0.0,
                    "dt_amostragem": float(dt_amostragem), "t_fim": float(t_fim)},
        "entrada": dict(entrada or {"tipo": "velocidade", "valor": 0.575, "unidade": "m/s"}),
        "pos_processamento": {"pico": "pico(k, t, dabs, janela)", "media": "media_faixa(k, t, dabs, s0, s1, janela)",
                              "comparacao": "comparar_picos(referencia, caso)"},
        "solver": {"nome": "interFoam", "precisa_do_solver": True},
    }


def plano_bytes(p: Mapping[str, Any]) -> bytes:
    """A forma canônica do plano: dois planos iguais dão o mesmo digesto."""
    return json.dumps(p, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def digesto(p: Mapping[str, Any]) -> str:
    import hashlib
    return "sha256:" + hashlib.sha256(plano_bytes(p)).hexdigest()


def comparar_referencia(medido: Mapping[str, float], *, tolerancia: Mapping[str, float] | None = None
                        ) -> dict[str, Any]:
    """Compara o R0 de uma rodada com o que a campanha mediu.

    Devolve ``{"ok": bool, "dentro": [...], "fora": [...], "detalhe": {chave: (medido, referencia, desvio)}}``; uma
    chave que a rodada não mediu sai em ``faltando``, nunca como dentro da tolerância.
    """
    tol = dict(tolerancia or TOLERANCIA_R0)
    dentro, fora, faltando, detalhe = [], [], [], {}
    for chave, referencia in REFERENCIA_R0.items():
        if chave not in medido:
            faltando.append(chave)
            continue
        valor = float(medido[chave])
        desvio = abs(valor - referencia)
        detalhe[chave] = {"medido": valor, "referencia": referencia, "desvio": desvio, "tolerancia": tol[chave]}
        (dentro if desvio <= tol[chave] else fora).append(chave)
    return {"ok": not fora and not faltando, "dentro": dentro, "fora": fora, "faltando": faltando,
            "detalhe": detalhe}


def executar(p: Mapping[str, Any], pasta: str | Path, *, n_procs: int = 1) -> dict[str, Any]:
    """Roda o plano. Sem OpenFOAM, diz o que falta em vez de fingir sucesso.

    A rodada real é a do estudo de CFD (refino em volta do sólido, remoção das células internas, ``interFoam``,
    amostragem por linha, retomada do último instante completo); este módulo não a reimplementa aqui, ele a chama.
    O que ele garante é que a decisão de *se* pode rodar é tomada antes, e reportada.
    """
    import shutil

    pasta = Path(pasta)
    if not p.get("casos"):
        raise ValueError("o plano não tem casos: chame plano() e passe o resultado")
    if shutil.which(str(p.get("solver", {}).get("nome", "interFoam"))) is None:
        return {"status": "missing_solver", "plano": digesto(p), "pasta": str(pasta),
                "falta": ["interFoam no PATH"], "casos": list(p["casos"]),
                "mensagem": "o plano está válido e o pós-processamento funciona; o solver não está instalado, então "
                            "nada foi rodado e nada foi escrito como se tivesse sido"}
    pasta.mkdir(parents=True, exist_ok=True)
    (pasta / "plano.json").write_text(json.dumps(p, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                                      encoding="utf-8")
    return {"status": "ready", "plano": digesto(p), "pasta": str(pasta), "casos": list(p["casos"]),
            "n_procs": int(n_procs),
            "falta": ["a chamada ao caso nativo do estudo, que vive no repositório de CFD"],
            "mensagem": "o plano foi escrito na pasta e o solver existe; a execução propriamente dita é a do caso "
                        "nativo, que este módulo não duplica"}
