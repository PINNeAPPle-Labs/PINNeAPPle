"""Reescreve o bloco de tolerância de um cartão já treinado, medindo de novo em vez de editar o número.

Por que existe
--------------
A tolerância de uma família é uma decisão, e decisões mudam quando a medição muda. Refazer o treino para isso seria
pagar 25 minutos de máquina por uma linha de cartão; editar o JSON à mão seria pior — o número deixaria de ter sido
medido. Esta ferramenta faz o que :mod:`benchmarks.lpm_ood_rebuild` faz para o alarme: carrega o modelo salvo, mede o
erro fora da amostra no conjunto de teste do manifesto, separa dentro e fora do envelope de treino, e **só então**
reescreve ``tolerance``, ``within_tolerance``, ``tolerance_scope`` e o bloco ``publication``.

O que ela não faz: não toca nos pesos, não muda a divisão, e não inventa número — se a família não bate com o cartão,
ela levanta em vez de gravar.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

__all__ = ["rebuild"]


def rebuild(run_dir: str | Path, *, dry_run: bool = False) -> dict[str, Any]:
    """Recalcula o bloco de tolerância do cartão em ``run_dir`` a partir do modelo salvo."""
    import torch

    from benchmarks.lpm_split_backfill import _familia
    from pinneapple_neural._licencas import bloco_de_publicacao
    from pinneapple_neural.lpm_stages.dataset import load_dataset
    from pinneapple_neural.lpm_stages.fit import evaluate, load_model, tolerance_record

    raiz = Path(run_dir)
    caminho = raiz / "model" / "card.json"
    cartao = json.loads(caminho.read_text(encoding="utf-8"))
    registros = json.loads((raiz / "dataset" / "manifest.json").read_text(encoding="utf-8"))["designs"]
    familia = _familia(str(cartao["family"]["name"]))
    designs, _ = load_dataset(raiz / "dataset")

    treino = [designs[i] for i, r in enumerate(registros) if r.get("split") == "train"]
    teste = [designs[i] for i, r in enumerate(registros) if r.get("split") == "test"]
    if not treino or not teste:
        raise ValueError(f"{raiz}: o manifesto não tem as duas metades (treino {len(treino)}, teste {len(teste)})")

    modelo = load_model(raiz).to("cpu").eval()
    with torch.no_grad():
        medido = evaluate(modelo, familia, teste, treino)

    publicado = float(cartao["held_out"]["relative_l2"])
    if abs(medido["relative_l2"] - publicado) > 1e-6:
        raise ValueError(f"{raiz}: o modelo salvo mede {medido['relative_l2']:.6f} e o cartão diz {publicado:.6f} — "
                         f"o cartão é de outro modelo, e reescrever a tolerância nele seria mentir")

    escopo = medido["tolerance_scope"]
    antes = {"tolerance": cartao["held_out"].get("tolerance"), "within_tolerance": cartao["held_out"].get("within_tolerance"),
             "scope": cartao["held_out"].get("tolerance_scope")}

    cartao["family"]["tolerance"] = familia.tolerance
    cartao["family"]["tolerance_note"] = familia.tolerance_note
    cartao["held_out"]["tolerance"] = familia.tolerance
    veredicto = tolerance_record(medido, familia.tolerance)
    cartao["held_out"].update(veredicto)
    cartao["held_out"]["tolerance_scope"] = escopo
    # as duas leituras da cauda que um cartão recém-treinado já traz, e sem as quais a nota da tolerância não é
    # conferível: a cauda na escala do conjunto e o erro absoluto. Um cartão reconstruído tem de ficar com a mesma
    # forma de um cartão treinado hoje, senão a reconstrução publica um registro mais pobre do que o do treino
    for campo in ("relative_l2_p90_shared_scale", "absolute_error_p90"):
        if medido.get(campo) is not None:
            cartao["held_out"][campo] = medido[campo]
    cartao["publication"] = bloco_de_publicacao(familia.reference.non_commercial)

    # o texto de confiança é reescrito para não sobrar no cartão a frase do padrão anterior
    medidos = [t for t in cartao["trust"]["measured_here"]
               if not t.startswith("held-out relative L2") and not t.startswith("the tolerance is claimed")]
    cabeca = (f"held-out relative L2 {medido['relative_l2']:.4g} on {medido['n_designs']} designs of "
              f"{medido['n_points']} points, tolerance {familia.tolerance:g}")
    linha_escopo = ([f"the tolerance is claimed inside the training envelope: {escopo['relative_l2_inside']:.4g} on "
                     f"{escopo['n_inside']} of {escopo['n_inside'] + escopo['n_outside']} designs; the other "
                     f"{escopo['n_outside']} extrapolate and give {escopo['relative_l2_outside']:.4g}"]
                    if escopo else [])
    cartao["trust"]["measured_here"] = [cabeca, *linha_escopo, *medidos]

    if not dry_run:
        caminho.write_text(json.dumps(cartao, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"run": str(raiz), "family": cartao["family"]["name"], "dry_run": dry_run,
            "before": antes, "after": {"tolerance": familia.tolerance,
                                       "within_tolerance": veredicto["within_tolerance"],
                                       "within_tolerance_aggregate": veredicto["within_tolerance_aggregate"],
                                       "basis": veredicto["tolerance_basis"],
                                       "error_in_scope": veredicto["relative_l2_within_basis"], "scope": escopo},
            "publication": cartao["publication"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recalcula o bloco de tolerância de um cartão já treinado")
    parser.add_argument("runs", nargs="+", help="diretórios de rodada (com model/card.json e dataset/manifest.json)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    for run in args.runs:
        resultado = rebuild(run, dry_run=args.dry_run)
        depois = resultado["after"]
        print(f"{resultado['family']:<20} tolerância {resultado['before']['tolerance']} → {depois['tolerance']}, "
              f"erro dentro do envelope {depois['error_in_scope']:.4g}, "
              f"passa: {depois['within_tolerance']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
