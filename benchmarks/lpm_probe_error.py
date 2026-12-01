"""Quanto o modelo erra **nas próprias sondas de fora** que cada família declara.

A pergunta que este módulo responde
-----------------------------------
Uma família declara sondas que deveriam estar fora da distribuição — "uma seção ''4x'' mais espessa", "um bocal com razão
de área 2,4x a treinada" — e o alarme é acusado de não as pegar. Mas há duas leituras possíveis para uma sonda que
passa, e elas pedem decisões opostas:

- o **alarme** está cego, e o modelo responde com confiança a um caso que não conhece;
- a **sonda** não é novidade de campo, e o número de sondas acusadas mede o contrato da família, não o risco.

Este módulo separa as duas: para cada sonda ele mede o erro do modelo contra a referência da própria família, e compara
com o erro fora da amostra. Sonda com erro da mesma ordem do held-out não é risco — é uma sonda que promete mais
novidade do que o corpo entrega. Sonda com erro muito acima é o alarme devendo.

A regra prática, escrita para quem lê o resultado
-------------------------------------------------
- erro na sonda **até ~1,5x** o held-out: o modelo se comporta como num corpo comum; a sonda é fraca, e derrubar o
  alarme por causa dela seria calibrar para o nome da sonda;
- erro **acima de ~2x**: o modelo degrada de verdade ali, e o alarme precisa ver esse corpo.

O que este módulo **não** faz
-----------------------------
Não decide sozinho: o fator é uma medida, e o limite de 1,5–2x é convenção declarada aqui, não um número que a
biblioteca impõe. Também não roda solver nenhum — a referência já vem calculada pelo ``build`` da família.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

__all__ = ["medir", "PORTAS"]

#: Acima deste fator o modelo degrada de verdade na sonda, e o alarme tem de vê-la.
PORTAS = 2.0


def _familia(nome: str) -> Any:
    from pinneapple_neural.lpm_families_3d import families_3d
    from pinneapple_neural.lpm_pipeline import families

    conhecidas = {**families(), **families_3d()}
    if nome not in conhecidas:
        raise KeyError(f"família {nome!r} não está no catálogo instalado")
    return conhecidas[nome]


def _erro(modelo: Any, design: Any) -> float:
    import torch

    with torch.no_grad():
        predito = modelo.predict(design)["mean"]
    alvo = design.target
    return float(torch.linalg.vector_norm(predito - alvo) / torch.linalg.vector_norm(alvo).clamp_min(1e-12))


def medir(run_dir: str | Path) -> dict[str, Any]:
    """Erro do modelo em cada sonda da família, ao lado do erro fora da amostra do cartão."""

    from pinneapple_neural.lpm_pipeline import build
    from pinneapple_neural.lpm_stages.fit import load_model

    raiz = Path(run_dir)
    cartao = json.loads((raiz / "model" / "card.json").read_text(encoding="utf-8"))
    familia = _familia(str(cartao["family"]["name"]))
    modelo = load_model(raiz).to("cpu").eval()
    held_out = float(cartao["held_out"]["relative_l2"])
    notificado = {p["name"]: p["ood"] for p in cartao["ood"].get("probes", [])}
    linhas = []
    for nome, spec in familia.ood_probes():
        design = build(familia, spec)
        erro = _erro(modelo, design)
        fator = erro / held_out if held_out > 0 else float("inf")
        linhas.append({"probe": nome, "error": erro, "factor": fator, "ood": bool(notificado.get(nome)),
                       "verdict": ("o alarme acusa" if notificado.get(nome) else
                                   "o modelo degrada e o alarme NÃO acusa" if fator > PORTAS else
                                   "o modelo se comporta como num corpo comum: sonda fraca")})
    return {"run": str(raiz), "family": cartao["family"]["name"], "held_out": held_out,
            "tolerance": cartao["held_out"].get("tolerance"), "probes": linhas,
            "needs_descriptor": [linha for linha in linhas if linha["factor"] > PORTAS and not linha["ood"]]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="erro do modelo nas sondas de fora de cada família")
    ap.add_argument("run", nargs="+", help="diretório da rodada (o que tem model/card.json)")
    args = ap.parse_args(argv)
    for caminho in args.run:
        try:
            r = medir(caminho)
        except (KeyError, FileNotFoundError) as erro:
            print(f"{caminho}: {erro}")
            continue
        print(f"\n{r['family']}  (held-out {r['held_out']:.3f}, tolerância {r['tolerance']})")
        if not r["probes"]:
            print("   a família não declara sondas")
        for linha in r["probes"]:
            print(f"   erro {linha['error']:7.2f}  ({linha['factor']:5.1f}x o held-out)  "
                  f"{'ACUSA' if linha['ood'] else 'passa'}  {linha['probe'][:52]:<54} {linha['verdict']}")
        if r["needs_descriptor"]:
            print(f"   -> {len(r['needs_descriptor'])} sonda(s) em que o modelo degrada e o alarme não acusa: o "
                  f"descritor é que precisa enxergar")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
