"""Reconstrói no manifesto a divisão que o treino usou — e **prova** que é ela.

O problema que este módulo conserta
-----------------------------------
Quatro rodadas (`pp_airfoil`, `pp_cavity_ghia`, `pp_fin`, `pp_nozzle`) foram gravadas antes de o manifesto registrar
em que lado da divisão cada desenho ficou: os 3.600, 320, 1.200 e 1.600 registros não têm `split`. Sem isso não há como
recalibrar o alarme de fora da faixa (`benchmarks/lpm_ood_rebuild.py` precisa saber quais desenhos eram de treino para
reconstruir a referência) — e a alternativa seria refazer o dataset, refazer o dataset não é barato e não muda nada.

A divisão, porém, é determinística: `_split_by_geometry(manifesto, fração, semente)` sorteia **geometrias** com
`semente` e a fração que o cartão registra. Então ela pode ser recalculada do que está no disco. O que este módulo não
aceita é gravar um palpite: antes de escrever, ele confere duas coisas que só batem se a divisão for a mesma —

1. **as contagens** que o cartão registra (`n_train_geometries`, `n_holdout_geometries`, desenhos de cada lado);
2. **o erro**: reconstrói o conjunto de teste, mede o erro fora da amostra com o modelo salvo e compara com o número
   que o cartão publica. Se a divisão fosse outra, esse número seria outro.

O que ele **não** faz
---------------------
Não treina nada, não toca nos pesos e não inventa uma divisão de validação que nunca existiu: o conjunto de teste
vira `"test"` e o cartão passa a declarar que a calibração do alarme caiu no próprio conjunto medido.
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = ["backfill", "main"]


def _familia(nome: str) -> Any:
    from pinneapple_neural.lpm_families_3d import families_3d
    from pinneapple_neural.lpm_pipeline import families

    conhecidas = {**families(), **families_3d()}
    if nome not in conhecidas:
        raise KeyError(f"família {nome!r} não está no catálogo instalado")
    return conhecidas[nome]


def backfill(run_dir: str | Path, *, dry_run: bool = False, tolerance: float = 1e-3) -> dict[str, Any]:
    """Escreve ``split`` nos registros de um manifesto e devolve a prova de que a divisão é a do treino."""
    from pinneapple_neural.lpm_stages.dataset import load_dataset
    from pinneapple_neural.lpm_stages.fit import _split_by_geometry, evaluate, load_model

    raiz = Path(run_dir)
    cartao = json.loads((raiz / "model" / "card.json").read_text(encoding="utf-8"))
    manifesto_path = raiz / "dataset" / "manifest.json"
    manifesto = json.loads(manifesto_path.read_text(encoding="utf-8"))
    registros = manifesto["designs"]
    marcados = sum(1 for r in registros if r.get("split"))
    if marcados:
        return {"run": str(raiz), "family": cartao["family"]["name"], "skipped": f"{marcados} registros já marcados"}

    familia = _familia(str(cartao["family"]["name"]))
    declarada = familia.published_split(registros) if hasattr(familia, "published_split") else None
    if declarada is not None:
        treino_idx, teste_idx = declarada
        regra = "a divisão publicada pela própria família"
    else:
        semente = int(cartao["split"]["seed"])
        fracao = float(cartao["split"]["holdout_fraction"])
        treino_idx, teste_idx = _split_by_geometry(manifesto, fracao, semente)
        regra = f"a mesma regra do treino: por geometria, fração {fracao}, semente {semente}"

    # 1) as contagens do cartão: se não baterem, a divisão não é a que treinou e nada é escrito
    geo_treino = {registros[i]["geometry_id"] for i in treino_idx}
    geo_teste = {registros[i]["geometry_id"] for i in teste_idx}
    esperado = {"n_train_designs": len(treino_idx), "n_holdout_designs": len(teste_idx),
                "n_train_geometries": len(geo_treino), "n_holdout_geometries": len(geo_teste)}
    divergencias = {k: (esperado[k], cartao["split"].get(k)) for k in esperado if cartao["split"].get(k) != esperado[k]}
    if divergencias:
        raise ValueError(f"{raiz}: a divisão recalculada não bate com o cartão em {divergencias}")

    # 2) o erro: só a divisão certa reproduz o número publicado
    designs, _ = load_dataset(raiz / "dataset")
    import torch

    modelo = load_model(raiz).to("cpu").eval()
    with torch.no_grad():
        medido = evaluate(modelo, familia, [designs[i] for i in teste_idx], [designs[i] for i in treino_idx])
    publicado = float(cartao["held_out"]["relative_l2"])
    relativo = abs(medido["relative_l2"] - publicado) / max(abs(publicado), 1e-12)
    if relativo > tolerance:
        raise ValueError(f"{raiz}: o erro medido na divisão recalculada ({medido['relative_l2']:.6f}) não reproduz o "
                         f"publicado ({publicado:.6f}); a divisão não é a do treino")

    for i in treino_idx:
        registros[i]["split"] = "train"
    for i in teste_idx:
        registros[i]["split"] = "test"
    manifesto["split_backfill"] = {
        "when": datetime.now(UTC).isoformat(timespec="seconds"),
        "why": "o manifesto foi gravado antes de registrar as divisões; sem elas não se recalibra o alarme de fora da "
               "faixa sem refazer o dataset",
        "rule": regra,
        "proof": {"counts": esperado, "held_out_recomputed": medido["relative_l2"], "held_out_on_card": publicado,
                  "relative_difference": relativo},
        "note": "o conjunto de teste vira 'test' e o de treino 'train'; não havia validação separada nesta rodada, "
                "então a recalibragem do alarme calibra no próprio conjunto que mede e o cartão declara isso",
    }
    if not dry_run:
        shutil.copy2(manifesto_path, manifesto_path.with_suffix(".json.antes-do-split"))
        manifesto_path.write_text(json.dumps(manifesto, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"run": str(raiz), "family": cartao["family"]["name"], "dry_run": dry_run,
            "split": {"train": len(treino_idx), "test": len(teste_idx)},
            "proof": {"held_out_recomputed": medido["relative_l2"], "held_out_on_card": publicado,
                      "relative_difference": relativo}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="reconstrói no manifesto a divisão que o treino usou")
    ap.add_argument("run", nargs="+", help="diretório da rodada (o que tem dataset/ e model/)")
    ap.add_argument("--dry-run", action="store_true", help="verifica e não grava")
    args = ap.parse_args(argv)
    codigo = 0
    for caminho in args.run:
        try:
            r = backfill(caminho, dry_run=args.dry_run)
        except ValueError as erro:
            print(f"{caminho}: RECUSADO — {erro}")
            codigo = 1
            continue
        if "skipped" in r:
            print(f"{r['family']:<20} nada a fazer ({r['skipped']})")
            continue
        s, p = r["split"], r["proof"]
        print(f"{r['family']:<20} treino {s['train']:>4} teste {s['test']:>4} | erro recalculado {p['held_out_recomputed']:.6f} "
              f"contra o publicado {p['held_out_on_card']:.6f} (diferença {p['relative_difference']:.2e})")
    return codigo


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
