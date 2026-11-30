"""As sondas de alteração: o que uma representação faz quando o corpo muda de forma, e quando muda de topologia.

Um erro de held-out diz que a representação aprendeu o corpo que viu. Ele não diz o que ela faz com um corpo que mudou
um pouco, nem com um que mudou de **estrutura** — e é essa a pergunta de quem põe um modelo em produção: se eu engrossar
a parede, mexer no chanfro, abrir um furo, o modelo devolve um campo que se move na direção certa, ou devolve lixo com a
mesma confiança?

Cada sonda altera **uma coisa** e mede duas respostas:

``código``
    o deslocamento do código de geometria, medido no espaçamento típico **entre os corpos de treino** — sem esse divisor
    um deslocamento de 0,3 não quer dizer nada, e com ele quer dizer "isto é um terço do que separa dois corpos".
``campo``
    o erro relativo L2 da previsão contra a previsão no corpo original. Uma representação estável devolve um campo que
    se move pouco para uma alteração pequena; uma representação frágil devolve um campo que salta.

As quatro geométricas são suaves (escala, giro, ruído, chanfro na espessura) e as duas topológicas mudam a
conectividade (um furo, uma peça separada). A distinção é o ponto: um método que só olha agregados globais — histograma
de distâncias, espectro do grafo — reage ao furo de um jeito; um que olha vizinhança local reage de outro, e um que não
vê topologia nenhuma não reage de jeito algum.

    python -m benchmarks.lpm_encoder_probes --runs ~/lpm-encoders/pp_car --family pp_car
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

__all__ = ["PROBE_SCHEMA", "PROBES", "probe"]

PROBE_SCHEMA = "pinneapple.lpm.encoder_probes/1"


def _centroide(pontos: Any) -> Any:
    return pontos.mean(0, keepdim=True)


def escala(pontos: Any, normais: Any, fator: float = 1.05) -> tuple[Any, Any]:
    """O corpo 5 % maior, no lugar: a alteração geométrica mais suave que existe."""
    c = _centroide(pontos)
    return c + (pontos - c) * fator, normais


def giro(pontos: Any, normais: Any, graus: float = 5.0) -> tuple[Any, Any]:
    """Giro de 5° em torno do eixo z, com as normais girando junto."""
    import math

    import torch

    if pontos.shape[-1] < 2:
        return pontos, normais
    a = math.radians(graus)
    c, s = math.cos(a), math.sin(a)
    r = torch.tensor([[c, -s], [s, c]], dtype=pontos.dtype, device=pontos.device)
    c = _centroide(pontos)
    girados = (pontos[..., :2] - c[..., :2]) @ r.T + c[..., :2]
    novos = torch.cat([girados, pontos[..., 2:]], -1) if pontos.shape[-1] > 2 else girados
    n = torch.cat([normais[..., :2] @ r.T, normais[..., 2:]], -1) if normais.shape[-1] > 2 \
        else normais[..., :2] @ r.T
    return novos, n


def ruido(pontos: Any, normais: Any, fracao: float = 0.01, seed: int = 0) -> tuple[Any, Any]:
    """Ruído de 1 % do espaçamento típico: a rugosidade que a malha tem e a parametrização não."""
    import torch

    gerador = torch.Generator(device="cpu").manual_seed(seed)
    if pontos.shape[0] < 2:
        return pontos, normais
    passo = torch.cdist(pontos[:1], pontos).median().clamp_min(1e-9)
    desvio = float(passo) * fracao
    return pontos + torch.randn(pontos.shape, generator=gerador).to(pontos.dtype) * desvio, normais


def chanfro(pontos: Any, normais: Any, fracao: float = 0.10) -> tuple[Any, Any]:
    """Uma feição achatada: os 10 % de pontos mais próximos de um canto vão para o plano do centróide.

    É a alteração que uma parametrização faz de verdade — arredondar uma aresta, chanfrar uma quina — e é local: uma
    representação que só vê histograma global quase não a registra.
    """
    import torch

    canto = pontos.max(0).values
    dist = torch.linalg.vector_norm(pontos - canto, dim=-1)
    n = max(1, int(fracao * pontos.shape[0]))
    escolhidos = dist.topk(n, largest=False).indices
    novos = pontos.clone()
    centro = _centroide(pontos)
    novos[escolhidos] = 0.5 * (novos[escolhidos] + centro)
    return novos, normais


def furo(pontos: Any, normais: Any, fracao: float = 0.08) -> tuple[Any, Any]:
    """Um furo: os ``fracao`` de pontos mais próximos de um ponto da superfície **somem**.

    Tirar pontos não é o mesmo que abrir um furo numa malha, mas é o que a nuvem pode dizer: a vizinhança daquele lugar
    fica rarefeita, o grafo ganha uma fronteira, e o histograma de distâncias encurta. É a sonda **topológica** — muda o
    que está conectado a quê, não o tamanho do corpo.
    """
    import torch

    meio = pontos[pontos.shape[0] // 2]
    dist = torch.linalg.vector_norm(pontos - meio, dim=-1)
    n = max(1, int(fracao * pontos.shape[0]))
    fora = dist.topk(n, largest=True).indices           # ficam os mais distantes: o furo é em volta do meio
    return pontos[fora], normais[fora]


def separacao(pontos: Any, normais: Any, deslocamento: float = 2.0) -> tuple[Any, Any]:
    """Duas peças: metade do corpo anda para o lado, e o grafo passa a ter duas componentes."""
    import torch

    meio = pontos.shape[0] // 2
    novos = pontos.clone()
    direcao = torch.zeros(pontos.shape[-1], dtype=pontos.dtype, device=pontos.device)
    direcao[0] = deslocamento
    novos[meio:] = novos[meio:] + direcao
    return novos, normais


#: nome -> (função, se a alteração é topológica, o que ela representa)
PROBES: dict[str, tuple[Callable[..., tuple[Any, Any]], bool, str]] = {
    "escala": (escala, False, "o corpo 5 % maior"),
    "giro": (giro, False, "5° em torno de z"),
    "ruido": (ruido, False, "1 % do espaçamento típico em ruído"),
    "chanfro": (chanfro, False, "uma quina arredondada em 10 % dos pontos"),
    "furo": (furo, True, "8 % dos pontos removidos em volta de um lugar"),
    "separacao": (separacao, True, "metade do corpo deslocada: duas componentes"),
}


def probe(run_dir: str | Path, family_name: str, *, design_index: int = 0) -> dict[str, Any]:
    """Uma rodada ajustada, todas as sondas: o deslocamento do código e o do campo, em unidades comparáveis."""
    import torch

    from pinneapple_neural.lpm import Design
    from pinneapple_neural.lpm_pipeline import _family_by_name
    from pinneapple_neural.lpm_stages.dataset import load_dataset
    from pinneapple_neural.lpm_stages.fit import load_model

    root = Path(run_dir)
    dataset = root / "dataset" if (root / "dataset").is_dir() else root.parent / "dataset"
    designs, manifest = load_dataset(dataset)
    familia = _family_by_name(manifest["family"]["name"] if family_name in ("", None) else family_name)
    modelo = load_model(root, device="cpu").eval()
    treino = [designs[i] for i, r in enumerate(manifest["designs"]) if r.get("split") == "train"]
    if not treino:
        # uma família analítica não escreve marcas de divisão no manifesto, e a régua do código é o espaçamento
        # **entre os corpos que o modelo viu**: sem marcadores, todos os desenhos do manifesto o são
        treino = list(designs)
    if not treino:
        return {"run": str(root), "error": "sem desenhos no manifesto"}
    escala_campo = torch.tensor(familia.scales, dtype=torch.float32)

    with torch.no_grad():
        codigos = torch.stack([modelo.geo(d.points, d.normals) for d in treino])
        base = treino[min(design_index, len(treino) - 1)]
        codigo_base = modelo.geo(base.points, base.normals)
        campo_base = modelo.predict(base)["mean"] * escala_campo
    # o espaçamento típico entre corpos: a régua do deslocamento do código
    norma_base = float(torch.linalg.vector_norm(codigo_base)) or 1.0
    if codigos.shape[0] > 1:
        # em dupla precisão: em simples, o ruído de arredondamento de dois códigos iguais é da ordem de 1e-5, que
        # passaria por "espaçamento entre corpos" e voltaria a inflar todos os deslocamentos
        distancias = torch.cdist(codigos.double(), codigos.double())
        fora_diagonal = distancias[~torch.eye(codigos.shape[0], dtype=torch.bool)]
        espacamento = float(fora_diagonal.median())
    else:
        espacamento = norma_base
    # num acervo onde todos os corpos têm a mesma malha — o carro —, o código de geometria é o mesmo para todos e o
    # espaçamento entre corpos é ruído numérico: dividir por ele dá números na casa do milhão. A régua passa a ser a
    # norma do próprio código, e o fato de a régua ser degenerada é ele mesmo um resultado: aquela representação não
    # distingue os corpos daquele acervo, e tudo o que o modelo sabe do corpo vem do condicionamento
    # um milésimo da norma: o que separa dois corpos distintos é muito mais que isso, e o que é menos é ruído
    degenerada = espacamento < 1e-3 * norma_base
    regua = norma_base if degenerada else espacamento

    linhas = []
    with torch.no_grad():
        for nome, (funcao, topologica, descricao) in PROBES.items():
            pontos, normais = funcao(base.points, base.normals)
            alterado = Design(points=pontos, normals=normais, query=base.query, params=base.params,
                              target=base.target, local=None)
            codigo = modelo.geo(alterado.points, alterado.normals)
            campo = modelo.predict(alterado)["mean"] * escala_campo
            d_codigo = float(torch.linalg.vector_norm(codigo - codigo_base)) / max(regua, 1e-9)
            d_campo = float(torch.linalg.vector_norm(campo - campo_base)) / max(
                float(torch.linalg.vector_norm(campo_base)), 1e-9)
            linhas.append({"probe": nome, "topological": topologica, "what": descricao,
                           "code_shift_over_typical": d_codigo, "field_relative_change": d_campo,
                           "n_points": int(pontos.shape[0])})

    return {"run": str(root), "family": familia.name, "encoder": getattr(modelo, "encoder", "deepsets"),
            "typical_code_spacing": espacamento, "code_norm": norma_base,
            "spacing_degenerate": degenerada, "ruler": regua, "probes": linhas}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="sondas geométricas e topológicas nas representações ajustadas")
    parser.add_argument("--runs", nargs="+", required=True, help="diretórios de modelo (um por representação)")
    parser.add_argument("--family", default="", help="nome da família (padrão: o do manifesto)")
    parser.add_argument("--design", type=int, default=0)
    parser.add_argument("--json", type=Path, default=None)
    a = parser.parse_args(argv)

    resultado = {"schema": PROBE_SCHEMA, "runs": {}}
    for run in a.runs:
        try:
            resultado["runs"][run] = probe(run, a.family, design_index=a.design)
        except Exception as exc:                                   # noqa: BLE001 - uma rodada não derruba a tabela
            resultado["runs"][run] = {"run": run, "error": f"{type(exc).__name__}: {exc}"}

    print(f"{'rodada':28s}{'representação':14s}{'sonda':12s}{'tipo':10s}{'Δcódigo':>9s}{'Δcampo':>9s}")
    for run, linha in resultado["runs"].items():
        if "error" in linha:
            print(f"{Path(run).name:28s}  {linha['error'][:60]}")
            continue
        if linha.get("spacing_degenerate"):
            print(f"{Path(run).name:28s}  régua degenerada: o código é o mesmo para todos os corpos de treino "
                  f"(espaçamento {linha['typical_code_spacing']:.2e} contra norma {linha['code_norm']:.2f}); "
                  f"a régua passa a ser a norma")
        for p in linha["probes"]:
            print(f"{Path(run).name:28s}{linha['encoder']:14s}{p['probe']:12s}"
                  f"{('topológica' if p['topological'] else 'geométrica'):10s}"
                  f"{p['code_shift_over_typical']:>9.3f}{p['field_relative_change']:>9.3f}")

    destino = a.json or (Path(a.runs[0]).parent / "report" / "sondas.json")
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(resultado, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n{destino}")
    return 0


if __name__ == "__main__":  # pragma: no cover - command line
    sys.exit(main())
