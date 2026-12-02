"""Qual representação de geometria serve: as quatro, no mesmo dado, no mesmo orçamento e na mesma divisão.

O modelo condiciona o campo no corpo, e o corpo chega por uma nuvem de pontos. A escolha de como ler essa nuvem é uma
decisão de representação, e a campanha a tomou por herança: ``deepsets`` desde a primeira versão. Este módulo mede as
candidatas de :mod:`pinneapple_neural.lpm_encoders` — ``deepsets``, ``profile``, ``spectral`` e ``graph`` — e publica o
que cada uma custa e o que entrega.

O que se compara, e por quê:

``held_out``
    o erro relativo L2 nos corpos que o treino não viu — a mesma régua do cartão de produção.
``extra``
    a distância ao baseline de campo constante, em unidades do erro do modelo. Um erro de 0,13 é bom ou ruim conforme
    o baseline esteja em 0,14 ou em 0,90, e sem esse número a comparação entre representações é entre números soltos.
``inferência``
    milissegundos por corpo. ``graph`` custa O(n²) no grafo e ``deepsets`` é a mais barata; uma representação que
    melhora o erro em 5 % e custa 10× a consulta é uma decisão, não um ganho.
``parâmetros``
    o tamanho do codificador. Um erro melhor com quatro vezes mais parâmetros é capacidade, não representação.

O orçamento é **curto de propósito** (``--epochs``, 150 por padrão): a pergunta aqui é a *direção* de cada decisão, e
uma tela que roda em minutos é uma tela que se repete quando a receita mudar. O número que vale para 2027 é o do
cartão de produção, com o orçamento dele.

Três sementes, e o critério do protocolo
----------------------------------------
A primeira tela rodou com **uma semente**, e uma semente é um número sem barra de erro: o ``deepsets`` 0,198 e o
``spectral`` 0,203 do ``pp_fin`` estão a 2,5 % um do outro, e ninguém sabia se 2,5 % era a representação ou a
inicialização. ``--replicates`` refaz a mesma divisão com as sementes ``seed, seed+1, …`` (o ``train`` já sabe fazer
isso) e este módulo aplica o critério que o ``docs/campaign/protocolo-2027.md`` travou: **uma diferença menor que o
desvio entre sementes não é uma diferença**. Cada par contra a representação de produção sai com o veredicto escrito —
``separável`` ou ``dentro do ruído`` —, e o resumo diz quantos dos pares a tela consegue de fato ordenar. Um ranking
sem essa coluna é uma ordem inventada sobre números que não se distinguem.

    python -m benchmarks.lpm_encoder_compare --out ~/lpm-encoders --families pp_fin --epochs 120 --replicates 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

__all__ = ["COMPARE_SCHEMA", "criterion", "compare", "main"]

COMPARE_SCHEMA = "pinneapple.lpm.encoder_compare/2"

#: A representação que está em produção. O critério compara cada candidata **contra ela**, porque a pergunta da tela
#: não é "qual é a melhor das quatro" e sim "alguma delas justifica trocar o que já roda".
REFERENCE_ENCODER = "deepsets"


def criterion(linhas: dict[str, Any], *, reference: str = REFERENCE_ENCODER) -> dict[str, Any]:
    """Quais diferenças entre representações sobrevivem ao desvio entre sementes.

    O protocolo de 2027 é literal: *uma diferença menor que o desvio entre sementes não é uma diferença*. Com uma
    semente só, o desvio é desconhecido e nenhuma diferença é afirmável — o que a função diz em vez de inventar uma
    ordem. A barra é o **maior** dos dois desvios (um sigma): comparar médias de três sementes com o erro padrão da
    diferença seria mais fino e mais frágil, porque o erro padrão de três amostras não é uma estimativa em que se
    confie, e a campanha não quer um ranking que só existe na terceira casa decimal.

    Devolve o par a par contra a referência, com a diferença, a barra e o veredicto, e o resumo de quantos pares a
    tela consegue separar.
    """
    def _ok(nome: str) -> bool:
        linha = linhas.get(nome) or {}
        return "error" not in linha and linha.get("held_out_relative_l2") is not None

    pares: list[dict[str, Any]] = []
    if not _ok(reference):
        return {"reference": reference, "pairs": [], "separable": 0, "compared": 0,
                "note": f"{reference} não mediu: sem a representação de produção não há contra o que comparar"}
    base = float(linhas[reference]["held_out_relative_l2"])
    sd_base = linhas[reference].get("replicates_sd")
    for nome, linha in linhas.items():
        if nome == reference or not _ok(nome):
            continue
        valor = float(linha["held_out_relative_l2"])
        sd = linha.get("replicates_sd")
        if sd_base is None or sd is None:
            pares.append({"against": nome, "difference": base - valor, "threshold": None, "separable": None,
                          "note": "uma semente: o desvio entre sementes não foi medido, e sem ele a diferença não é "
                                  "afirmável"})
            continue
        barra = max(float(sd_base), float(sd))
        pares.append({"against": nome, "difference": base - valor, "difference_relative": (base - valor) / base,
                      "threshold": barra, "separable": abs(base - valor) > barra})
    comparaveis = [p for p in pares if p["separable"] is not None]
    separaveis = [p for p in comparaveis if p["separable"]]
    if not comparaveis:
        leitura = ("uma semente: a tela mede a direção e não ordena as representações — a diferença entre elas não é "
                   "separável do desvio entre sementes porque esse desvio não foi medido")
    elif not separaveis:
        leitura = ("nenhum par se separa do desvio entre sementes: as representações empatam nesta família, e a "
                   "decisão volta a ser de custo")
    else:
        leitura = (f"{len(separaveis)} de {len(comparaveis)} pares se separam do desvio entre sementes: "
                   f"{', '.join(p['against'] for p in separaveis)} diferem de {reference} além do ruído")
    return {"reference": reference, "rule": ("uma diferença entre duas representações só é diferença quando passa do "
                                             "desvio entre sementes (o maior dos dois, um sigma)"),
            "pairs": pares, "separable": len(separaveis), "compared": len(comparaveis), "reading": leitura}


def _inference_ms(model: Any, design: Any, repeats: int = 5) -> float | None:
    """Milissegundos por corpo, com o modelo em ``eval`` e sem gradiente."""
    import torch

    try:
        with torch.no_grad():
            model.predict(design)                                  # uma passada de aquecimento
            start = time.monotonic()
            for _ in range(repeats):
                model.predict(design)
            return (time.monotonic() - start) / repeats * 1000.0
    except Exception:                                              # noqa: BLE001 - um caso que não prevê não derruba a tela
        return None


def compare(family: str, encoders: tuple[str, ...], out: Path, *, epochs: int = 150, seed: int = 0,
            device: str | None = None, rebuild: bool = False, replicates: int = 3) -> dict[str, Any]:
    """Uma família, todas as representações; devolve o que cada uma mediu."""
    from pinneapple_neural.lpm_pipeline import _family_by_name, generate_dataset, train
    from pinneapple_neural.lpm_stages.dataset import load_dataset

    out = Path(out)
    dataset = out / family / "dataset"
    if rebuild or not (dataset / "manifest.json").is_file():
        generate_dataset(_family_by_name(family), dataset, seed=seed)
    designs, manifest = load_dataset(dataset)
    hold = [designs[i] for i, r in enumerate(manifest["designs"]) if r.get("split") == "test"]
    linhas: dict[str, Any] = {}
    for encoder in encoders:
        destino = out / family / f"encoder-{encoder}"
        try:
            summary = train(dataset, destino, epochs=epochs, seed=seed, encoder=encoder, device=device,
                            replicates=replicates, progress_every_s=30.0)
        except Exception as exc:                                   # noqa: BLE001 - uma representação não derruba a tela
            # o erro vai para o log na hora, e não só para o JSON do fim: uma tela que falha em silêncio fica com
            # diretórios de modelo sem cartão e ninguém sabe por quê, que foi o que aconteceu na primeira rodada
            linhas[encoder] = {"error": f"{type(exc).__name__}: {exc}"}
            _log(f"{family}/{encoder}: FALHOU — {type(exc).__name__}: {exc}")
            continue
        from pinneapple_neural.lpm_stages.fit import load_model

        modelo = load_model(destino, device="cpu")
        cartao = json.loads((destino / "model" / "card.json").read_text(encoding="utf-8"))
        repeticoes = cartao.get("repetitions") or {}
        codificador = sum(p.numel() for p in modelo.geo.parameters())
        ms = _inference_ms(modelo, hold[0]) if hold else None
        erro = summary.get("held_out_relative_l2")
        baseline = summary.get("constant_field_baseline_relative_l2")
        linhas[encoder] = {
            "held_out_relative_l2": erro,
            "constant_field_baseline_relative_l2": baseline,
            "extra_over_constant_field": (None if erro is None or not baseline else 1.0 - float(erro) / float(baseline)),
            "encoder_parameters": codificador,
            "total_parameters": sum(p.numel() for p in modelo.parameters()),
            "inference_ms_per_design": ms,
            "seconds": summary.get("seconds"),
            "device": str(summary.get("device")),
            "epochs": epochs,
            "within_tolerance": summary.get("within_tolerance"),
            "tolerance": (cartao.get("held_out") or {}).get("tolerance"),
            "tolerance_basis": (cartao.get("held_out") or {}).get("tolerance_basis"),
            # a barra de erro: as sementes, o erro de cada uma e o desvio entre elas. O número da linha é a primeira
            # semente (o da receita); sem esta lista ele é um número solto, e a comparação entre representações passa a
            # ser entre quatro números soltos
            "replicates": int(replicates),
            "replicates_seeds": repeticoes.get("seeds"),
            "replicates_held_out": repeticoes.get("held_out"),
            "replicates_mean": repeticoes.get("mean"),
            "replicates_sd": summary.get("replicates_sd"),
        }
        desvio = summary.get("replicates_sd")
        quantas = len(repeticoes.get("seeds") or [])
        barra = "" if desvio is None else f" ± {float(desvio):.4f} ({quantas} sementes)"
        _log(f"{family}/{encoder}: held-out {erro if erro is None else round(float(erro), 4)}{barra} "
             f"({ms if ms is None else round(ms, 1)} ms por corpo)")
    return {"family": family, "epochs": epochs, "seed": seed, "replicates": int(replicates), "encoders": linhas,
            "criterion": criterion(linhas)}


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main(argv: list[str] | None = None) -> int:
    from pinneapple_neural.lpm_encoders import ENCODERS

    parser = argparse.ArgumentParser(description="compara as representações de geometria na mesma divisão")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--families", nargs="+", required=True)
    parser.add_argument("--encoders", nargs="+", default=list(ENCODERS), choices=list(ENCODERS))
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--replicates", type=int, default=3, metavar="K",
                        help="sementes por representação: o protocolo de 2027 pede três, e uma semente não tem barra")
    parser.add_argument("--device", default=None)
    parser.add_argument("--rebuild", action="store_true", help="regera o dataset mesmo que já exista")
    parser.add_argument("--json", type=Path, default=None)
    a = parser.parse_args(argv)

    resultado: dict[str, Any] = {"schema": COMPARE_SCHEMA, "out": str(a.out), "families": {}}
    for family in a.families:
        resultado["families"][family] = compare(family, tuple(a.encoders), a.out, epochs=a.epochs, seed=a.seed,
                                                device=a.device, rebuild=a.rebuild, replicates=a.replicates)

    print(f"\n{'família':16s}{'representação':14s}{'held-out':>9s}{'± sementes':>12s}{'vs const.':>10s}"
          f"{'ms/corpo':>10s}{'params':>8s}{'codif.':>8s}")
    for family, bloco in resultado["families"].items():
        for encoder, linha in bloco["encoders"].items():
            if "error" in linha:
                print(f"{family:16s}{encoder:14s}  {linha['error'][:60]}")
                continue
            erro = linha["held_out_relative_l2"]
            print(f"{family:16s}{encoder:14s}{_fmt(erro):>9s}{_fmt(linha['replicates_sd']):>12s}"
                  f"{_fmt(linha['extra_over_constant_field']):>10s}"
                  f"{_fmt(linha['inference_ms_per_design']):>10s}{linha['total_parameters']:>8d}"
                  f"{linha['encoder_parameters']:>8d}")
        veredicto = bloco["criterion"]
        print(f"  {veredicto.get('reading', '')}")
        for par in veredicto.get("pairs") or []:
            marca = "—" if par["separable"] is None else ("separa" if par["separable"] else "no ruído")
            barra = "—" if par["threshold"] is None else f"{par['threshold']:.4f}"
            print(f"    {par['against']:12s} diferença {par['difference']:+.4f} · barra {barra} · {marca}")

    destino = a.json or (a.out / "report" / "representacoes.json")
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(resultado, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n{destino}")
    return 0


def _fmt(value: Any) -> str:
    return f"{value:.3f}" if isinstance(value, (int, float)) else "—"


if __name__ == "__main__":  # pragma: no cover - command line
    sys.exit(main())
