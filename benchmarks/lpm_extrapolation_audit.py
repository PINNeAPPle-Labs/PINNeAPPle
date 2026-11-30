"""Interpolação contra extrapolação, medido separado: os dois erros, e a matriz de confusão do alarme.

O cartão de uma família já diz o erro do held-out e, quando parte do teste extrapola, separa os dois erros. O que ele
não diz — e este módulo mede — é **quanta confiança merece o alarme**: ele acusa os desenhos que extrapolam, os de
dentro, ou nenhum dos dois?

A conta é a de qualquer detector, contra o rótulo que o próprio treino define:

===============  ==================================  ==================================
                 fora da caixa do treino (extrapola)  dentro dela (interpola)
acusado          verdadeiro positivo                 **falso positivo**
não acusado      **falso negativo**                   verdadeiro negativo
===============  ==================================  ==================================

O falso negativo é a falha cara: o modelo foi perguntado sobre um regime que o treino não cobriu e ninguém avisou. O
falso positivo custa confiança: acusar um desenho que estava coberto ensina quem usa o alarme a ignorá-lo.

O rótulo é reconstruído do manifesto e do modelo, nunca lido do cartão: a caixa é o mínimo e o máximo de cada
parâmetro **sobre os desenhos de treino**, que é a mesma regra de :meth:`LargePhysicsModel.remember_training_set`.

A segunda metade é a cobertura do espaço de projeto: quanto da caixa declarada pela família os desenhos de treino
efetivamente cobrem, parâmetro por parâmetro, com atenção aos de **pressão e vazão** — um modelo treinado sobre 20 %
da faixa de vazão não pode ser anunciado como modelo daquela família.

    python -m benchmarks.lpm_extrapolation_audit --out ~/lpm-campaign --json ~/lpm-campaign/report/extrapolacao.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

__all__ = ["AUDIT_SCHEMA", "audit_family", "coverage", "main"]

AUDIT_SCHEMA = "pinneapple.lpm.extrapolation_audit/1"

#: nomes que interessam à pergunta "o modelo cobre a faixa de pressão e de vazão" — em português e em inglês
PRESSAO = re.compile(r"(press|dp_|delta_p|cp\b|head)", re.IGNORECASE)
VAZAO = re.compile(r"(flow|vaz|q_|mdot|m_dot|mass|veloc|speed|rpm|discharge|capacity)", re.IGNORECASE)


def _envelope(train: list[Any]) -> tuple[Any, Any] | None:
    import torch

    params = [d.params for d in train if getattr(d, "params", None) is not None and d.params.numel()]
    if not params:
        return None
    stacked = torch.stack([p.detach().cpu() for p in params])
    return stacked.min(0).values, stacked.max(0).values


def coverage(family: Any, train: list[Any], declared: dict[str, list[float]]) -> dict[str, Any]:
    """Quanto da caixa declarada os desenhos de treino cobrem, parâmetro por parâmetro.

    A cobertura é a razão entre o vão coberto e o vão declarado. Um modelo cujo treino cobre 20 % da faixa de um
    parâmetro não é o modelo daquela caixa, e a diferença entre "o erro é 0,05" e "o erro é 0,05 onde eu olhei" é a
    diferença entre uma medida e uma promessa.

    O condicionamento gravado no dataset é **normalizado** pela caixa declarada (0 no limite inferior, 1 no superior),
    então o vão coberto é medido nessa mesma escala — comparar o número normalizado com o limite físico daria uma
    cobertura de 2 % para um parâmetro coberto de ponta a ponta.
    """
    envelope = _envelope(train)
    nomes = list(declared)
    if envelope is None or not nomes:
        return {"parameters": {}, "note": "sem parâmetros no treino ou sem caixa declarada"}
    lo, hi = envelope
    tabela: dict[str, Any] = {}
    for i, nome in enumerate(nomes):
        if i >= len(lo):
            break
        fisico = [float(v) for v in declared[nome]]
        vao = fisico[1] - fisico[0]
        norm_lo, norm_hi = float(lo[i]), float(hi[i])
        treinado = [fisico[0] + norm_lo * vao, fisico[0] + norm_hi * vao]
        coberto = max(0.0, min(1.0, norm_hi - norm_lo))
        tabela[nome] = {"declared": fisico, "trained": treinado,
                        "covered_fraction": coberto if vao > 0 else None,
                        "above_declared_max": norm_hi > 1.0 + 1e-6,
                        "below_declared_min": norm_lo < -1e-6}
    fracoes = [v["covered_fraction"] for v in tabela.values() if v["covered_fraction"] is not None]
    volume = 1.0
    for fracao in fracoes:
        volume *= max(0.0, min(1.0, fracao))
    return {
        "parameters": tabela,
        "box_fraction": volume if fracoes else None,
        "pressure_and_flow": {
            nome: valores for nome, valores in tabela.items()
            if PRESSAO.search(nome) or VAZAO.search(nome)},
        "note": "covered_fraction é o vão que o treino cobriu sobre o vão que a família declara; box_fraction é o "
                "produto, ou seja, a fração do volume da caixa",
    }


def _fora_do_envelope(params: Any, envelope: tuple[Any, Any], margem: float) -> bool:
    """O desenho está fora do mínimo/máximo do treino por mais de ``margem`` do vão de cada parâmetro?

    A margem existe porque "fora do envelope" sem ela conta casos que estão **no fio**: no `pp_shift_wing` os cinco
    desenhos rotulados como extrapolação saem por 0,5 %, 2,1 % e 2,3 % da faixa de `sweep_c4_deg` — três quartos de
    um por cento de coeficiente não é um regime novo que o treino não viu, é o caso vizinho que a divisão sistemática
    deixou de fora. Com 5 % de margem sobra um desenho fora, e ele é o que está 10 % além em `span_over_mac`.
    """
    lo, hi = envelope
    vao = (hi - lo).clamp_min(1e-9)
    return bool(((params < lo - margem * vao) | (params > hi + margem * vao)).any())


def _excedente(params: Any, envelope: tuple[Any, Any]) -> float:
    """Quanto o desenho passa do envelope, em fração do vão do parâmetro que mais passa (0 quando está dentro).

    O rótulo binário "extrapola / não extrapola" esconde a diferença entre sair do envelope por meio por cento e sair
    por cinquenta: no `pp_shift_wing`, três dos cinco desenhos rotulados saem por 0,5 %, 2,1 % e 2,3 % da faixa de
    `sweep_c4_deg`. Guardar a distância permite ler o alarme sem escolher uma margem arbitrária — e mostra que o
    silêncio dele nesses casos é defensável.
    """
    import torch

    lo, hi = envelope
    vao = (hi - lo).clamp_min(1e-9)
    acima = ((params - hi) / vao).clamp_min(0.0)
    abaixo = ((lo - params) / vao).clamp_min(0.0)
    return float(torch.maximum(acima, abaixo).max())


def audit_family(run_dir: str | Path, margin: float = 0.0) -> dict[str, Any]:
    """Uma família: os dois erros, a matriz de confusão do alarme e a cobertura da caixa."""
    import torch

    from pinneapple_neural.lpm_pipeline import _family_by_name
    from pinneapple_neural.lpm_stages.dataset import load_dataset
    from pinneapple_neural.lpm_stages.fit import load_model

    root = Path(run_dir)
    designs, manifest = load_dataset(root / "dataset" if (root / "dataset").is_dir() else root)
    records = manifest["designs"]
    train = [designs[i] for i, r in enumerate(records) if r.get("split") == "train"]
    hold = [designs[i] for i, r in enumerate(records) if r.get("split") == "test"]
    if not train or not hold:
        return {"run": str(root), "error": "o manifesto não tem treino e teste"}
    family = _family_by_name(manifest["family"]["name"])
    model = load_model(root).to("cpu").eval()

    envelope = _envelope(train)
    escala = torch.tensor(family.scales, dtype=torch.float32)
    linhas = []
    with torch.no_grad():
        for design in hold:
            relato = model.predict(design)
            previsao = relato["mean"].detach().cpu() * escala
            alvo = design.target * escala
            erro = float(torch.linalg.vector_norm(previsao - alvo))
            norma = float(torch.linalg.vector_norm(alvo))
            dentro = envelope is None or not _fora_do_envelope(design.params, envelope, margin)
            excedente = 0.0 if envelope is None else _excedente(design.params, envelope)
            linhas.append({"extrapolates": not dentro, "max_exceedance": excedente,
                           "relative_l2": erro / norma if norma > 0 else None,
                           "pooled_error": erro, "pooled_target": norma,
                           "flagged": bool(relato["ood"]), "ood_score": float(relato["ood_score"])})

    def _resumo(parcelas: list[dict[str, Any]]) -> dict[str, Any]:
        """Os dois erros: a média dos erros por desenho **e** o L2 agrupado, que é o do cartão.

        Não são o mesmo número e a diferença não é arredondamento. O cartão publica
        ``sqrt(Σ erro² / Σ norma²)`` — um L2 agrupado, com cada desenho pesado pelo tamanho do próprio alvo — e a média
        por desenho dá o mesmo peso a um corpo de alvo pequeno, onde qualquer desvio é um erro relativo grande. No
        `pp_airfoil`, para o mesmo modelo: **0,108** no cartão contra **0,258** na média por desenho. Publicar só uma
        das duas sem dizer qual é publicar um número que ninguém consegue comparar com o do cartão.
        """
        import math

        valores = [p["relative_l2"] for p in parcelas if p["relative_l2"] is not None]
        erro2 = sum(p["pooled_error"] ** 2 for p in parcelas)
        norma2 = sum(p["pooled_target"] ** 2 for p in parcelas)
        ordenados = sorted(valores)
        p90 = ordenados[min(len(ordenados) - 1, int(round(0.9 * (len(ordenados) - 1))))] if ordenados else None
        return {"n": len(parcelas),
                "mean_relative_l2": (sum(valores) / len(valores)) if valores else None,
                "pooled_relative_l2": (math.sqrt(erro2 / norma2)) if norma2 > 0 else None,
                "p90_relative_l2": p90,
                "note": "mean_relative_l2 é a média dos erros por desenho; pooled_relative_l2 é "
                        "sqrt(Σ erro² / Σ norma²), a mesma conta de `evaluate`, e é o número do cartão"}

    dentro = [linha for linha in linhas if not linha["extrapolates"]]
    fora = [linha for linha in linhas if linha["extrapolates"]]
    confusao = {
        "true_positive": sum(1 for linha in linhas if linha["extrapolates"] and linha["flagged"]),
        "false_negative": sum(1 for linha in linhas if linha["extrapolates"] and not linha["flagged"]),
        "false_positive": sum(1 for linha in linhas if not linha["extrapolates"] and linha["flagged"]),
        "true_negative": sum(1 for linha in linhas if not linha["extrapolates"] and not linha["flagged"]),
    }
    total_fora = confusao["true_positive"] + confusao["false_negative"]
    total_dentro = confusao["false_positive"] + confusao["true_negative"]
    return {
        "run": str(root), "family": family.name,
        "extrapolation_margin": margin,
        "exceedance": _exceedance_summary(fora),
        "interpolation": _resumo(dentro),
        "extrapolation": _resumo(fora),
        "alarm": {**confusao,
                  "recall": (confusao["true_positive"] / total_fora) if total_fora else None,
                  "false_positive_rate": (confusao["false_positive"] / total_dentro) if total_dentro else None},
        "coverage": coverage(family, train, dict(manifest["family"].get("conditioning_params")
                                                 or {**manifest["family"].get("operating_params", {}),
                                                     **manifest["family"].get("geometry_features", {})})),
        "designs": linhas,
    }


def _exceedance_summary(fora: list[dict[str, Any]]) -> dict[str, Any]:
    """Quanto os desenhos rotulados como extrapolação realmente saem do envelope, em fração do vão."""
    valores = sorted(x["max_exceedance"] for x in fora)
    if not valores:
        return {"n": 0, "note": "nenhum desenho fora do envelope"}
    meio = valores[len(valores) // 2]
    return {"n": len(valores), "median": meio, "max": valores[-1],
            "share_under_5pct": sum(1 for v in valores if v < 0.05) / len(valores),
            "note": "fração do vão do parâmetro que mais passa; share_under_5pct diz quantos saem por menos de 5 %"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="erros separados, matriz de confusão do alarme e cobertura da caixa")
    parser.add_argument("--out", type=Path, required=True, help="diretório de campanha (um subdiretório por família)")
    parser.add_argument("--families", nargs="*", help="nomes (padrão: todas as que têm cartão)")
    parser.add_argument("--margin", type=float, default=0.0, metavar="FRACTION",
                        help="quanto além do envelope do treino conta como extrapolação, em fração do vão de cada "
                             "parâmetro (0 = qualquer excesso; 0.05 = 5 %%)")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)
    a = args

    rows: dict[str, Any] = {}
    for root in sorted(p for p in args.out.iterdir() if (p / "model" / "card.json").is_file()):
        if args.families and root.name not in args.families:
            continue
        try:
            rows[root.name] = audit_family(root, margin=a.margin)
        except Exception as exc:                                  # noqa: BLE001 - uma família não derruba a tabela
            rows[root.name] = {"run": str(root), "error": f"{type(exc).__name__}: {exc}"}

    print(f"{'família':22s}{'interp':>8s}{'extrap':>8s}{'TP':>4s}{'FN':>4s}{'FP':>4s}{'recall':>8s}{'cobertura':>11s}"
          "   (erro agrupado, o do cartão)")
    for nome, linha in rows.items():
        if "error" in linha:
            print(f"{nome:22s}  {linha['error'][:60]}")
            continue
        alarme = linha["alarm"]
        cobertura = linha["coverage"].get("box_fraction")
        print(f"{nome:22s}{_fmt(linha['interpolation']['pooled_relative_l2']):>8s}"
              f"{_fmt(linha['extrapolation']['pooled_relative_l2']):>8s}"
              f"{alarme['true_positive']:>4d}{alarme['false_negative']:>4d}{alarme['false_positive']:>4d}"
              f"{_fmt(alarme['recall']):>8s}{(_fmt(cobertura) if cobertura is not None else '—'):>11s}")

    destino = args.json or (args.out / "report" / "extrapolacao.json")
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps({"schema": AUDIT_SCHEMA, "out": str(args.out), "families": rows},
                                  indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n{destino}")
    return 0


def _fmt(value: Any) -> str:
    return f"{value:.3f}" if isinstance(value, (int, float)) else "—"


if __name__ == "__main__":  # pragma: no cover - command line
    sys.exit(main())
