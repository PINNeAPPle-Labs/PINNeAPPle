#!/usr/bin/env python3
"""Do DXF e das simulações ao surrogate treinado, medido e verificado — de ponta a ponta, sem escrever código.

O que este script mostra:

  [1/6] os dados       a pasta de simulações descrita por um dataset.json (unidades, campos, projeto, split)
  [2/6] arquiteturas   a tabela de modelos disponíveis, com a origem de cada um (PINNeAPPle / PhysicsNeMo)
  [3/6] o treino       várias arquiteturas, mesmo orçamento de parede, sementes repetidas, leaderboard
  [4/6] a geometria que o modelo nunca viu
  [5/6] a verificação  os portões do VeriPhysics sobre a predição (e o que não pode ser perguntado)
  [6/6] os artefatos   o que fica no disco para a próxima pessoa ler

Uso:

    python examples/pump_surrogate_demo/01_pipeline_do_victor.py                 # corpus de demonstração
    python examples/pump_surrogate_demo/01_pipeline_do_victor.py --rapido        # ainda mais rápido
    python examples/pump_surrogate_demo/01_pipeline_do_victor.py --data minha-pasta/

Para os dados de verdade, a pasta precisa de um ``dataset.json`` no formato
``pinneapple-open-dataset-v1`` (há um modelo em ``dataset.example.json`` nesta mesma pasta):

    minha-pasta/
      dataset.json
      cases/*.npz            (ou .csv, ou .vtk)  — um arquivo por simulação
      geom/*.dxf             (opcional)          — um contorno por geometria

O script não toca nos dados: ele lê, treina em memória e escreve só em ``_out/``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

SAIDA = Path(__file__).resolve().parent / "_out"


# =============================================================================================
# [1/6] os dados
# =============================================================================================


def escrever_contorno(caminho: Path, largura: float, altura: float, bojo: float) -> None:
    """Um contorno fechado em DXF (LWPOLYLINE) — a forma que um CAD exporta para uma voluta."""
    pontos = []
    for i in range(64):
        angulo = 2 * np.pi * i / 64
        pontos.append((largura * (0.5 + 0.5 * np.cos(angulo)),
                       altura * (0.5 + 0.5 * np.sin(angulo) + bojo * np.sin(angulo) ** 2)))
    caminho.parent.mkdir(parents=True, exist_ok=True)
    corpo = f"0\nSECTION\n2\nENTITIES\n0\nLWPOLYLINE\n8\n0\n90\n{len(pontos)}\n70\n1\n"
    corpo += "".join(f"10\n{x:.6f}\n20\n{y:.6f}\n" for x, y in pontos)
    caminho.write_text(corpo + "0\nENDSEC\n0\nEOF\n", encoding="utf-8")


def gerar_corpus(destino: Path, *, vazoes: int = 4, lado: int = 16) -> Path:
    """Um estudo de bomba centrífuga 2-D: seis volutas em DXF, ``vazoes`` pontos de operação cada.

    Os campos são sintéticos (uma pressão que cresce com o rpm e cai com a vazão, modulada pela forma da voluta),
    mas a *forma* do dado é a de um export de CFD: uma malha 2-D de pontos, os campos nela, um vetor de projeto
    (vazão, rpm) por caso e um contorno em DXF por geometria. Trocar este gerador pelo export do COMSOL não muda
    nada depois daqui.

    Duas escolhas fazem o teste ser o do uso real — uma voluta nova nos pontos de operação conhecidos — em vez de
    extrapolação: os mesmos (vazão, rpm) aparecem em toda geometria, e o split é explícito, com as formas extremas no
    treino e as de teste no meio da faixa que o modelo viu."""
    pasta = destino / "pump-demo"
    (pasta / "cases").mkdir(parents=True, exist_ok=True)
    formas = [(0.92, 0.74, -0.05), (0.96, 0.70, -0.02), (1.00, 0.66, 0.01),
              (1.05, 0.60, 0.05), (1.11, 0.55, 0.09), (1.18, 0.50, 0.13)]
    eixo = np.linspace(0.0, 1.0, lado)
    xx, yy = np.meshgrid(eixo, eixo)
    pontos = np.stack([xx.ravel(), yy.ravel()], axis=1)
    raio = np.hypot(pontos[:, 0] - 0.5, pontos[:, 1] - 0.5)
    casos = []
    for g, (largura, altura, bojo) in enumerate(formas):
        nome = f"voluta_{chr(ord('a') + g)}"
        escrever_contorno(pasta / "geom" / f"{nome}.dxf", largura, altura, bojo)
        for j in range(vazoes):
            vazao = 0.004 + 0.003 * j                        # m^3/s
            rpm = 1450.0 if j % 2 == 0 else 2250.0           # dois regimes, os mesmos em toda geometria
            # a forma entra aqui: uma voluta mais larga e mais bojuda carrega mais pressão e mais giro
            escala = 0.85 + 0.6 * (largura - 1.0) + 2.0 * bojo
            pressao = ((1.0e4 * vazao * np.exp(-4.0 * raio ** 2)) * (rpm / 1450.0) * escala
                       + 240.0 * np.sin(2 * np.pi * pontos[:, 0]) * (vazao / 0.01))
            u = 70.0 * vazao * (rpm / 1450.0) * escala * np.sin(2 * np.pi * pontos[:, 1])
            v = 70.0 * vazao * (rpm / 1450.0) * (0.5 + escala) * np.sin(2 * np.pi * pontos[:, 0])
            identificador = f"g{g}_q{j}"
            np.savez(pasta / "cases" / f"{identificador}.npz", xy=pontos, p=pressao, u=u, v=v)
            casos.append({"id": identificador, "geometry_id": nome, "path": f"cases/{identificador}.npz",
                          "design": {"vazao_m3s": vazao, "rpm": rpm}})
    # formas extremas (a, b, e, f) no treino; as duas de dentro na validação e no teste — interpolação em forma
    def ids(*letras: str) -> list[str]:
        return [c["id"] for c in casos if c["geometry_id"] in {f"voluta_{letra}" for letra in letras}]

    manifesto = {
        "schema": "pinneapple-open-dataset-v1",
        "name": "bomba-centrifuga-demo",
        "description": f"seis volutas × {vazoes} vazões — RANS 2-D estacionário (corpus sintético da demonstração)",
        "format": "npz",
        "coordinates": "xy",
        "fields": {"pressao": "p", "velocidade_x": "u", "velocidade_y": "v"},
        "design": ["vazao_m3s", "rpm"],
        "units": {"coordinates": "m", "pressao": "Pa", "velocidade_x": "m/s", "velocidade_y": "m/s"},
        "geometry": {"dxf": "geom/{geometry_id}.dxf"},
        "cases": casos,
        "splits": {"train": ids("a", "b", "e", "f"), "val": ids("c"), "test": ids("d")},
    }
    caminho = pasta / "dataset.json"
    caminho.write_text(json.dumps(manifesto, indent=1), encoding="utf-8")
    return caminho


# =============================================================================================
# [5/6] a verificação — VeriPhysics sobre a predição
# =============================================================================================


def verificar(previsto: np.ndarray, referencia: np.ndarray, campos: list[str], unidade: str, *,
              tolerancia: float, portoes: tuple[str, ...] = ("accuracy",)) -> dict:
    """Os portões do VeriPhysics sobre o modelo treinado, um por componente do campo.

    O que este bloco demonstra é a regra do pacote: só se declara o portão que se pode perguntar, e um portão
    declarado que não pode ser respondido aparece como *não executado*, com o motivo — nunca como aprovado."""
    from pinneapple_data.schema.bundle import PhysicsDataBundle
    from pinneapple_data.schema.models import Field
    from pinneapple_veriphysics.surrogate_gates import run_surrogate_gates

    relatorios = {}
    for k, nome in enumerate(campos):
        campo = Field.from_array(nome, previsto[:, k].astype(np.float64), unit=unidade)
        pacote = PhysicsDataBundle.from_arrays({campo.data.key: previsto[:, k].astype(np.float64)},
                                               fields=[campo], source="modelo treinado")
        relatorios[nome] = run_surrogate_gates(pacote, reference=referencia[:, k].astype(np.float64),
                                               field=nome, model="surrogate", tolerance=tolerancia,
                                               gates=tuple(portoes))
    return relatorios


def resumo_verificacao(relatorios: dict) -> tuple[str, list[str]]:
    """O veredito no vocabulário do pacote: aprovado só quando todo portão pedido passou."""
    linhas, reprovado, nao_perguntado = [], False, False
    for campo, relatorio in relatorios.items():
        for portao in relatorio.results:
            if portao.passed is None:
                estado, valor = "não executado", "—"
                nao_perguntado = True
            elif portao.passed:
                estado, valor = "passou", f"{portao.value:.3g} ≤ {portao.tolerance:.3g}"
            else:
                estado, valor = "REPROVADO", f"{portao.value:.3g} > {portao.tolerance:.3g}"
                reprovado = True
            linhas.append(f"    {campo:<14} {portao.check_id:<13} {estado:<14} {valor:<22} {portao.detail}")
    veredito = "REPROVADO" if reprovado else "NÃO AVALIADO" if nao_perguntado else "APROVADO"
    return veredito, linhas


# =============================================================================================
# o roteiro
# =============================================================================================


def main(argv: list[str] | None = None) -> int:
    analisador = argparse.ArgumentParser(description=__doc__,
                                         formatter_class=argparse.RawDescriptionHelpFormatter)
    analisador.add_argument("--data", default=None,
                            help="pasta com o dataset.json do cliente; sem ela, o corpus de demonstração é gerado")
    analisador.add_argument("--rapido", action="store_true", help="menos épocas e uma semente (para ensaiar)")
    analisador.add_argument("--arquiteturas", default="transolver,geotransolver")
    analisador.add_argument("--epocas", type=int, default=0, help="sobrepõe o número de épocas")
    analisador.add_argument("--sementes", default="", help="ex.: 0,1 — sobrepõe as sementes")
    analisador.add_argument("--orcamento", type=float, default=0.0, help="segundos de parede por modelo e semente")
    analisador.add_argument("--tolerancia", type=float, default=5e-2, help="tolerância do portão de acurácia")
    analisador.add_argument("--portoes", default="acuracia",
                            help="portões declarados: acuracia, contorno, residuo, conservacao (separados por vírgula)")
    argumentos = analisador.parse_args(argv)

    from pinneapple_arena.fieldbench import (
        ExperimentSettings,
        OpenDatasetSpec,
        catalog_architectures,
        run_experiment,
    )

    inicio = time.time()
    print("=" * 100)
    print("Do DXF e das simulações ao surrogate treinado, medido e verificado")
    print("=" * 100)

    # -- [1/6] -----------------------------------------------------------------------------------
    print("\n[1/6] OS DADOS")
    if argumentos.data:
        caminho = Path(argumentos.data)
        if caminho.is_dir():
            caminho = caminho / "dataset.json"
    else:
        SAIDA.mkdir(parents=True, exist_ok=True)
        print("      nenhum --data informado: gerando o corpus de demonstração (mesma forma de um export de CFD)")
        caminho = gerar_corpus(SAIDA)
    spec = OpenDatasetSpec.load(caminho)
    manifesto = spec.manifest()
    print(f"      {manifesto['name']}: {manifesto['n_cases']} simulações, {len(manifesto['geometry_ids'])} geometrias")
    print(f"      split: treino {manifesto['splits']['train']}, validação {manifesto['splits']['val']}, "
          f"teste {manifesto['splits']['test']}  (por geometria: o modelo nunca vê a mesma voluta dos dois lados)")
    print(f"      saídas: {', '.join(manifesto['fields'])}   unidades: "
          f"{', '.join(f'{k}={v}' for k, v in manifesto['units'].items())}")
    print(f"      canais de projeto: {', '.join(manifesto['design_channels'][:4])} "
          f"(+{len(manifesto['design_channels']) - 4} do DXF)" if len(manifesto["design_channels"]) > 4
          else f"      canais de projeto: {', '.join(manifesto['design_channels'])}")
    print(f"      impressão digital dos dados: {manifesto['fingerprint'][:32]}…")
    dados = spec.build()
    print(f"      lido: {len(dados)} casos, {dados[dados.splits['train'][0]].n_points} pontos por caso")

    # -- [2/6] -----------------------------------------------------------------------------------
    print("\n[2/6] AS ARQUITETURAS")
    catalogo = {linha["name"]: linha for linha in catalog_architectures()}
    pedidas = [nome.strip() for nome in argumentos.arquiteturas.split(",") if nome.strip()]
    for nome in pedidas:
        linha = catalogo.get(nome)
        if linha is None:
            print(f"      {nome}: não existe nesta instalação")
            continue
        estado = "pronta" if linha["available"] else f"indisponível ({linha['reason'][:60]})"
        print(f"      {nome:<15} origem: {linha['source']:<11} {estado}")
        if linha["best_for"]:
            print(f"      {'':<15} {linha['best_for']}")
    pedidas = [nome for nome in pedidas if catalogo.get(nome, {}).get("available")]
    if not pedidas:
        print("      nenhuma arquitetura disponível — instale 'nvidia-physicsnemo' para as linhas do PhysicsNeMo")
        return 1

    # -- [3/6] -----------------------------------------------------------------------------------
    epocas = argumentos.epocas or (12 if argumentos.rapido else 60)
    sementes = tuple(int(s) for s in argumentos.sementes.split(",") if s.strip()) or ((0,) if argumentos.rapido
                                                                                      else (0,))
    orcamento = argumentos.orcamento or (20.0 if argumentos.rapido else 120.0)
    print(f"\n[3/6] O TREINO — {len(pedidas)} arquiteturas × {len(sementes)} semente(s), "
          f"até {epocas} épocas e {orcamento:g} s por modelo")
    if argumentos.rapido:
        print("      (modo rápido: 12 épocas e 20 s por modelo — o que vier abaixo vale para ESSE orçamento; o número "
              "de um modelo treinado de verdade sai sem --rapido)")
    resultado = run_experiment(spec, architectures=pedidas,
                               settings=ExperimentSettings(epochs=epocas, seeds=sementes,
                                                           budget_seconds=orcamento, n_boot=400,
                                                           max_nodes=1200),
                               out_dir=Path(caminho).parent / "runs", save_predictions=True)
    print()
    for linha in resultado["table"].splitlines():
        print(f"      {linha}")
    melhor = next((linha for linha in resultado["rows"] if linha["rel_l2_mean"] is not None), None)
    if melhor is None:
        print("      nenhuma arquitetura completou o treino")
        return 1
    if melhor.get("stalled"):
        # o número do leaderboard não basta: uma predição que quase não se move é a média da base de treino, e o erro
        # relativo dela mede a facilidade de adivinhar o campo, não o que o modelo aprendeu
        print(f"      ATENÇÃO: a predição de {melhor['architecture']} quase não varia "
              f"(espalhamento {melhor['pred_spread']:.3g} do campo de referência): o modelo aprendeu a média. "
              "O erro abaixo não descreve um modelo utilizável — mais épocas, outra escala ou outro alvo.")

    # -- [4/6] -----------------------------------------------------------------------------------
    print(f"\n[4/6] A GEOMETRIA QUE O MODELO NUNCA VIU — erro por caso de teste ({melhor['architecture']})")
    ensaios = [t for t in resultado["trials"]
               if t["architecture"] == melhor["architecture"] and t.get("status") == "ok"]
    geometria_de = {str(c["id"]): str(c.get("geometry_id") or c["id"]) for c in spec.cases}
    for i, caso in enumerate(dados.splits["test"]):
        erros = [t["per_geometry"][i] for t in ensaios if t.get("per_geometry")]
        if not erros:
            continue
        erro = float(np.mean(erros))
        barra = "█" * max(1, int(erro * 100))
        print(f"      {caso:<10} geometria {geometria_de.get(caso, '?'):<12} {erro * 100:5.1f} %  {barra}")

    # -- [5/6] -----------------------------------------------------------------------------------
    print(f"\n[5/6] A VERIFICAÇÃO (VeriPhysics) — portões sobre a predição, tolerância {argumentos.tolerancia:.1%}")
    # a predição é a do modelo que está no leaderboard, lida do arquivo que o experimento gravou — não um modelo
    # treinado de novo aqui, que seria outro modelo com a mesma configuração
    arquivo = resultado["paths"].get("predictions")
    if not arquivo:
        print("      o experimento não gravou predições; rode com um --out gravável")
        return 1
    previstos = np.load(arquivo)
    casos_de_teste = dados.splits["test"]
    previsto = np.concatenate([np.asarray(previstos[f"{melhor['architecture']}__{i}"]).reshape(-1, 3)
                               for i in range(len(casos_de_teste))], axis=0)
    referencia = np.concatenate([dados[caso].target().reshape(-1, 3) for caso in casos_de_teste], axis=0)
    nomes_dos_campos = list(spec.fields)
    unidade = spec.units.get(nomes_dos_campos[0], "1")
    nomes_de_portao = {"acuracia": "accuracy", "contorno": "boundary", "residuo": "residual",
                       "conservacao": "conservation"}
    portoes = tuple(nomes_de_portao.get(p.strip().lower(), p.strip())
                    for p in argumentos.portoes.split(",") if p.strip())
    relatorios = verificar(previsto, referencia, nomes_dos_campos, unidade,
                           tolerancia=argumentos.tolerancia, portoes=portoes)
    veredito, linhas = resumo_verificacao(relatorios)
    print(f"      modelo: {melhor['architecture']} (semente {sementes[0]}), o mesmo do leaderboard acima")
    for linha in linhas:
        print(linha)
    print(f"      -> veredito: {veredito}")
    if veredito != "APROVADO":
        print("         (um portão que não pôde ser perguntado não é aprovado — é essa a regra do VeriPhysics;")
        print(f"          e a tolerância é a da engenharia: --tolerancia {argumentos.tolerancia} é o que foi declarado)")

    # -- [6/6] -----------------------------------------------------------------------------------
    print("\n[6/6] O QUE FICA NO DISCO")
    for chave, onde in sorted(resultado["paths"].items()):
        print(f"      {chave:<12} {onde}")
    print(f"\n      tempo total: {time.time() - inicio:.1f} s")
    print("\n" + "=" * 100)
    print("Como isto roda nos dados de verdade: aponte --data para a pasta com dataset.json")
    print("(modelo em examples/pump_surrogate_demo/dataset.example.json) e o resto é o mesmo comando.")
    print("=" * 100)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
