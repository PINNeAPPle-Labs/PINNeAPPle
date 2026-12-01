"""Profundidade: o que quatro vezes mais corpos compram, medido em vez de suposto.

A revisão externa apontou que quase nenhuma família chega à tolerância que ela mesma declarou, e a pergunta que sobra
tem duas respostas possíveis e opostas: **faltam dados** ou **falta arquitetura**. As duas custam dinheiro diferente —
uma é orçamento de simulação, a outra é pesquisa —, então a decisão não pode sair de uma opinião.

Este módulo compara a mesma família em duas escalas de dataset, com o mesmo split, o mesmo modelo e a mesma semente, e
mede o expoente:

    erro(n) ∝ n^(-p)

``p ≈ 0,5`` é o que se espera de um problema suave e um ajuste de viés dominado por cobertura: quadruplicar os corpos
divide o erro por dois. ``p ≈ 0`` é um platô: mais dados não compram nada, e o gargalo está no modelo, na
representação ou na própria referência — e é aí que o próximo esforço tem de ir.

    python -m benchmarks.lpm_depth --shallow ~/lpm-campaign --deep ~/lpm-depth --json report/depth.json

O que ele **não** faz: corrigir a tolerância depois de medir. A tolerância de cada família foi declarada antes da
primeira medição e continua a mesma; o que muda é o número ao lado dela.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

__all__ = ["SCHEMA", "compare", "slope", "table", "main"]

SCHEMA = "pinneapple.lpm.depth/1"


def _card(root: Path, family: str) -> dict[str, Any] | None:
    path = root / family / "model" / "card.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _summary(card: dict[str, Any] | None) -> dict[str, Any] | None:
    """O que se compara entre as duas escalas: o número, com quantos corpos, e com que tolerância."""
    if card is None:
        return None
    held = card.get("held_out") or {}
    if held.get("relative_l2") is None:
        return None
    return {"relative_l2": float(held["relative_l2"]),
            "baseline": None if held.get("constant_field_baseline_relative_l2") is None
            else float(held["constant_field_baseline_relative_l2"]),
            "tolerance": None if held.get("tolerance") is None else float(held["tolerance"]),
            "n_geometries": int((card.get("dataset") or {}).get("n_geometries") or 0),
            "n_designs": int((card.get("dataset") or {}).get("n_designs") or 0),
            "locked": None if (card.get("locked_test") or {}).get("relative_l2") is None
            else float(card["locked_test"]["relative_l2"])}


def slope(shallow: dict[str, Any], deep: dict[str, Any]) -> float | None:
    """O expoente ``p`` de ``erro ∝ n^(-p)`` entre duas escalas. ``None`` quando as duas não são comparáveis.

    Duas amostras e um expoente é o mínimo que se pode chamar de medida — e é honesto: com duas escalas, o número é
    uma taxa média entre elas, não um ajuste. Ele serve para separar "cai" de "não cai", que é a decisão em jogo.
    """
    if not shallow or not deep:
        return None
    n1, n2 = shallow["n_geometries"], deep["n_geometries"]
    e1, e2 = shallow["relative_l2"], deep["relative_l2"]
    if min(n1, n2) <= 0 or max(n1, n2) == min(n1, n2) or min(e1, e2) <= 0.0:
        return None
    return float(-(math.log(e2 / e1) / math.log(n2 / n1)))


def compare(shallow_root: Path, deep_root: Path, families: list[str] | None = None) -> dict[str, Any]:
    """Uma linha por família medida nas duas escalas, com o expoente e o veredito da tolerância."""
    names = families or sorted({path.parent.parent.name for path in deep_root.glob("*/model/card.json")})
    rows: list[dict[str, Any]] = []
    for name in names:
        shallow = _summary(_card(shallow_root, name))
        deep = _summary(_card(deep_root, name))
        if deep is None:
            continue
        rows.append({"family": name, "shallow": shallow, "deep": deep, "exponent": slope(shallow, deep),
                     "within_tolerance": (None if deep.get("tolerance") is None
                                          else deep["relative_l2"] <= deep["tolerance"])})
    exponents = [row["exponent"] for row in rows if row["exponent"] is not None]
    return {"schema": SCHEMA, "rows": rows,
            "median_exponent": (float(sorted(exponents)[len(exponents) // 2]) if exponents else None),
            "note": ("p = 0,5: quatro vezes mais corpos dividem o erro por dois. p ≈ 0: mais dados não compram nada, e "
                     "o gargalo não é orçamento de simulação")}


def curve(roots: list[Path], families: list[str] | None = None) -> dict[str, Any]:
    """A curva de uma família em **três ou mais** escalas: os pontos e o expoente entre cada par vizinho.

    Duas escalas dizem se o erro cai; três dizem se ele para de cair. Com dois pontos, um expoente de 0,21 tanto pode
    ser a inclinação de uma reta quanto a média de uma curva que já achatou — e a diferença entre as duas decide se vale
    gerar mais corpos ou se o próximo esforço é noutro lugar.
    """
    names = families or sorted({path.parent.parent.name for path in roots[-1].glob("*/model/card.json")})
    out: dict[str, Any] = {}
    for name in names:
        points = []
        for root in roots:
            summary = _summary(_card(root, name))
            if summary is None:
                continue
            points.append({"n_geometries": summary["n_geometries"], "relative_l2": summary["relative_l2"],
                           "tolerance": summary["tolerance"]})
        if len(points) < 3:
            continue
        points.sort(key=lambda p: p["n_geometries"])
        steps = [{"from": a["n_geometries"], "to": b["n_geometries"],
                  "exponent": slope({"n_geometries": a["n_geometries"], "relative_l2": a["relative_l2"]},
                                    {"n_geometries": b["n_geometries"], "relative_l2": b["relative_l2"]})}
                 for a, b in zip(points, points[1:], strict=False)]
        out[name] = {"points": points, "steps": steps}
    return out


def table(document: dict[str, Any]) -> str:
    """Uma tabela de terminal: as duas escalas, o expoente e se a tolerância foi atingida."""
    rows = document.get("rows") or []
    if not rows:
        return "nenhuma família medida nas duas escalas"
    head = (f"{'família':17s} {'corpos':>12s} {'held-out':>18s} {'p':>6s} {'tolerância':>10s}  dentro")
    lines = [head, "-" * len(head)]
    for row in rows:
        shallow, deep = row.get("shallow") or {}, row["deep"]
        bodies = f"{shallow.get('n_geometries', '—')} → {deep.get('n_geometries', '—')}"
        error = (f"{shallow.get('relative_l2', float('nan')):.4f} → {deep['relative_l2']:.4f}")
        exponent = "  —   " if row["exponent"] is None else f"{row['exponent']:6.2f}"
        tolerance = "     —    " if deep.get("tolerance") is None else f"{deep['tolerance']:10.3f}"
        verdict = "sim" if row["within_tolerance"] else ("—" if row["within_tolerance"] is None else "não")
        lines.append(f"{row['family']:17s} {bodies:>12s} {error:>18s} {exponent} {tolerance}  {verdict}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="O que quatro vezes mais corpos compram, medido nas duas escalas")
    parser.add_argument("--shallow", type=Path, required=True, help="a campanha de base (a que já tem cartões)")
    parser.add_argument("--deep", type=Path, required=True, help="a campanha com mais corpos")
    parser.add_argument("--families", nargs="*", default=None, help="só estas (padrão: as que têm cartão no deep)")
    parser.add_argument("--json", type=Path, default=None, help="grava a comparação aqui")
    args = parser.parse_args(argv)

    document = compare(args.shallow.expanduser(), args.deep.expanduser(), args.families)
    if args.also:
        roots = [args.shallow.expanduser(), args.deep.expanduser(), *[p.expanduser() for p in args.also]]
        curves = curve(roots, args.families)             # ``curve`` ordena os pontos por número de corpos
        if curves:
            document["curves"] = curves
            for name, entry in curves.items():
                points = " -> ".join(f"{p['n_geometries']}:{p['relative_l2']:.4f}" for p in entry["points"])
                steps = ", ".join(f"{s['exponent']:.2f}" for s in entry["steps"] if s["exponent"] is not None)
                print(f"  curva {name}: {points} (expoentes {steps})")
    print(table(document))
    if document.get("median_exponent") is not None:
        print(f"\nexpoente mediano: p = {document['median_exponent']:.2f} "
              f"({'cai com dados' if document['median_exponent'] > 0.25 else 'platô: mais dados não compram'})")
    print(document["note"])
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(document, indent=1), encoding="utf-8")
        print(f"{args.json}: {len(document['rows'])} famílias")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
