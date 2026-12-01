"""O índice da evidência: cada cartão que existe em disco, virado em tabela dentro do repositório.

O problema que este módulo resolve é o de quem clona o repositório em 2027 e encontra o guia citando 0,088 no canal,
0,168 no contato e o expoente 0,04 da profundidade — e nenhum arquivo que prove. Os cartões existem, mas moram em
``~/lpm-campaign`` e ``~/lpm-archive/<data>/``, fora do git, porque ao lado deles estão os pesos e os datasets que a
licença de um acervo não comercial não deixa publicar.

O que este módulo publica é a parte que a licença deixa: os **números medidos**, a configuração que os produziu e a
procedência de cada linha. Não publica peso, nem ``model.pt``, nem dataset — e não é uma escolha editorial: é a
política de :mod:`pinneapple_neural._licencas`, que :func:`pinneapple_neural._licencas.require_publishable` recusa
quando alguém tenta.

    python -m benchmarks.lpm_evidencia --from ~/lpm-campaign --from ~/lpm-archive/2026-11-29 \\
        --out docs/campaign

Escreve ``evidencia-lpm.json`` (a tabela como dado, para outro programa ler) e ``evidencia-lpm.md`` (a mesma tabela
como texto, gerada — ninguém reescreve o Markdown à mão). Um cartão que não pode ser lido é uma linha com o motivo,
nunca uma linha a menos: uma família que some do índice parece uma família que não foi medida.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = ["INDEX_SCHEMA", "linhas", "markdown", "main"]

INDEX_SCHEMA = "pinneapple.lpm.evidence/1"

#: o que um cartão de acervo não comercial não pode virar arquivo versionado (a regra vive em _licencas)
NUNCA_PUBLICADO = ("model.pt", "dataset", "field.npy")


def _number(value: Any, digits: int = 4) -> str:
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) else "—"


def _one(path: Path) -> dict[str, Any]:
    """Uma linha do índice: o cartão lido, ou o motivo de não ter sido."""
    try:
        card = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"card": str(path), "error": f"{type(exc).__name__}: {exc}"}

    family = card.get("family", {}) or {}
    held = card.get("held_out", {}) or {}
    locked = card.get("locked_test", {}) or {}
    split = card.get("split", {}) or {}
    dataset = card.get("dataset", {}) or {}
    training = card.get("training", {}) or {}
    evidence = card.get("evidence", {}) or {}
    gates = {name: (result or {}).get("status") for name, result in (evidence.get("gates") or {}).items()}
    engineering = sorted(evidence.get("engineering") or {})
    reference = family.get("reference", {}) or {}
    repetitions = card.get("repetitions") or {}
    seeds = repetitions.get("seeds") if isinstance(repetitions, dict) else None

    return {
        "card": str(path),
        "family": family.get("name"),
        "created_at": card.get("created_at"),
        "title": family.get("title"),
        "tier": None,                       # preenchido por `linhas` a partir das rotas, quando importável
        "reference": reference.get("name"),
        "implements": reference.get("implements"),
        "licence": reference.get("licence"),
        "non_commercial": reference.get("non_commercial"),
        "n_geometries": dataset.get("n_geometries"),
        "n_designs": dataset.get("n_designs"),
        "conditions_per_geometry": dataset.get("conditions_per_geometry"),
        "seed": dataset.get("seed", training.get("seed")),
        "epochs": training.get("epochs"),
        "seconds": training.get("seconds"),
        "device": training.get("device"),
        "loss_first": training.get("loss_first"),
        "loss_last": training.get("loss_last"),
        "holdout_fraction": split.get("holdout_fraction"),
        "locked_fraction": split.get("locked_fraction"),
        "n_train_designs": split.get("n_train_designs"),
        "n_holdout_designs": split.get("n_holdout_designs"),
        "held_out_relative_l2": held.get("relative_l2"),
        "held_out_p90": held.get("relative_l2_p90"),
        "baseline_relative_l2": held.get("constant_field_baseline_relative_l2"),
        "tolerance": held.get("tolerance") or family.get("tolerance"),
        # o veredicto e a base que o sustenta: `within_tolerance` responde pelo número em `tolerance_basis`, que é o
        # agregado ou o subconjunto dentro do envelope de treino. Um cartão antigo não tem os campos e o índice diz
        # isso em vez de supor que o veredicto é sobre o agregado ao lado dele.
        "within_tolerance": held.get("within_tolerance"),
        "tolerance_basis": held.get("tolerance_basis"),
        "relative_l2_within_basis": held.get("relative_l2_within_basis"),
        "within_tolerance_aggregate": held.get("within_tolerance_aggregate"),
        "locked_test_relative_l2": locked.get("relative_l2"),
        "replicate_seeds": seeds,
        "replicate_sd": (repetitions or {}).get("sd") if isinstance(repetitions, dict) else None,
        "gates": gates,
        "engineering_metrics": engineering,
        "trust": (card.get("trust", {}) or {}).get("decision"),
    }


def _tier(family: str) -> str:
    try:
        from pinneapple_neural.lpm_routes import catalogue

        return (catalogue()["families"].get(family) or {}).get("tier") or ""
    except Exception:                                                          # noqa: BLE001 - índice não depende disso
        return ""


def linhas(sources: list[Path]) -> list[dict[str, Any]]:
    """Todos os cartões das campanhas dadas, com a origem ao lado — a mesma família aparece uma vez por rodada."""
    rows: list[dict[str, Any]] = []
    for source in sources:
        source = Path(source).expanduser()
        if not source.is_dir():
            rows.append({"card": str(source), "error": "o diretório não existe"})
            continue
        found = sorted(source.rglob("model/card.json")) + sorted(source.glob("*/model-*/card.json"))
        if not found:
            rows.append({"card": str(source), "error": "nenhum model/card.json sob este diretório"})
        for path in found:
            row = _one(path)
            row["source"] = str(source)
            row["tier"] = _tier(row.get("family", "")) if row.get("family") else ""
            rows.append(row)
    return rows


def _table(rows: list[dict[str, Any]]) -> list[str]:
    header = ("| família | origem | corpos | épocas | held-out | baseline | tolerância | confere | base | travado | "
              "semente | portões | engenharia |")
    rule = "|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    out = [header, rule]
    for row in sorted(rows, key=lambda r: (r.get("family") or "~", r.get("held_out_relative_l2") or 9)):
        if row.get("family") is None:
            out.append(f"| **{row.get('card')}** | erro | — | — | — | — | — | — | — | — | — | — | "
                       f"{row.get('error')} |")
            continue
        ok = {True: "sim", False: "não", None: "—"}.get(row.get("within_tolerance"), "—")
        # quando os dois veredictos discordam, a tabela mostra os dois: o agregado não passa e o envelope passa (ou o
        # contrário), e esconder um dos dois é o que fazia o cartão do carro parecer contraditório
        base = row.get("tolerance_basis") or "não declarada"
        if row.get("tolerance_basis") == "inside_envelope":
            base = f"envelope ({_number(row.get('relative_l2_within_basis'))})"
            if row.get("within_tolerance_aggregate") is False:
                base += " · agregado não"
        gates = ", ".join(f"{name}:{status}" for name, status in sorted((row.get("gates") or {}).items())) or "—"
        locked = row.get("locked_fraction")
        out.append(
            f"| `{row['family']}` | {Path(row.get('source', '')).name} | {row.get('n_geometries') or '—'} | "
            f"{row.get('epochs') or '—'} | {_number(row.get('held_out_relative_l2'))} | "
            f"{_number(row.get('baseline_relative_l2'), 3)} | {_number(row.get('tolerance'), 2)} | {ok} | {base} | "
            f"{_number(locked, 2) if isinstance(locked, (int, float)) else '—'} | {row.get('seed') or '—'} | "
            f"{gates} | {len(row.get('engineering_metrics') or [])} |")
    return out


def markdown(rows: list[dict[str, Any]], sources: list[Path]) -> str:
    """O documento: o que o índice cobre, a tabela, e o que ele não publica — com a razão."""
    families = sorted({r["family"] for r in rows if r.get("family")})
    within = [r for r in rows if r.get("within_tolerance")]
    beat = [r for r in rows if isinstance(r.get("held_out_relative_l2"), (int, float))
            and isinstance(r.get("baseline_relative_l2"), (int, float))
            and r["held_out_relative_l2"] < r["baseline_relative_l2"]]
    best: dict[str, dict[str, Any]] = {}
    for row in rows:
        family = row.get("family")
        if not family or not isinstance(row.get("held_out_relative_l2"), (int, float)):
            continue
        if family not in best or row["held_out_relative_l2"] < best[family]["held_out_relative_l2"]:
            best[family] = row
    passing = sorted((r for r in best.values() if r.get("within_tolerance")),
                     key=lambda r: r["held_out_relative_l2"])
    # quantos desses passam também pelo agregado, e quantos passam só dentro do envelope: a diferença é exatamente o
    # erro de extrapolação, e a tabela antiga somava os dois num número só
    pelo_envelope = [r for r in passing if r.get("tolerance_basis") == "inside_envelope"]
    sem_base = [r for r in best.values() if not r.get("tolerance_basis")]

    lines = [
        "# A evidência da campanha, no repositório",
        "",
        "Este documento é **gerado** de `benchmarks/lpm_evidencia.py`: os cartões que estão em disco viram tabela, e",
        "a tabela vira texto. Um cartão novo entra na lista e aparece aqui sem ninguém reescrever o Markdown.",
        "",
        f"**Corte:** {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} · **fontes:** "
        + ", ".join(f"`{Path(s).name}`" for s in sources),
        "",
        f"**{len(rows)} cartões**, de **{len(families)} famílias**. O melhor cartão de cada família fica dentro da",
        f"tolerância dela em **{len(passing)}** caso(s)"
        + ((f", e {len(pelo_envelope)} deles responde pelo subconjunto **dentro do envelope** de treino"
            if len(pelo_envelope) == 1 else
            f", e {len(pelo_envelope)} deles respondem pelo subconjunto **dentro do envelope** de treino")
           if pelo_envelope else "")
        + f"; **{len(within)}** cartões (de qualquer família e de qualquer rodada) passam, e **{len(beat)}** batem o",
        "campo constante — que é a conta que separa \"o modelo aprendeu\" de \"o modelo existe\".",
        "",
    ]
    if sem_base:
        lines += [
            f"**{len(sem_base)} família(s) têm cartão anterior ao registro da base** (`tolerance_basis`): nele o",
            "veredicto não diz sobre qual número responde. Para esses, `python -m benchmarks.lpm_tolerance_rebuild`",
            "recalcula o bloco a partir do modelo salvo, sem retreinar.",
            "",
        ]
    lines += [
        "## O que este índice **não** publica, e por quê",
        "",
        "Pesos (`model.pt`), datasets e campos `.npy` **não** entram no repositório para acervo de uso não comercial",
        "(o SHIFT-Wing da Luminary é CC-BY-NC-4.0). Números, cartões e figuras entram. A regra é executável, não",
        "editorial: `pinneapple_neural/_licencas.py` recusa o resto, e `tests/test_lpm_licencas.py` cobre os dois",
        "lados. Quem quiser o peso de um modelo de acervo livre treina de novo — a receita está em",
        "`benchmarks/lpm_recipes.json` e o cartão diz a semente.",
        "",
        "## Todas as rodadas",
        "",
        *_table(rows),
        "",
        "## Quem cumpre a própria tolerância",
        "",
    ]
    if passing:
        for row in passing:
            lines.append(f"- `{row['family']}` — held-out **{_number(row['held_out_relative_l2'])}** contra "
                         f"tolerância {_number(row['tolerance'], 2)}, baseline "
                         f"{_number(row['baseline_relative_l2'], 3)}, {row.get('n_geometries')} corpos, "
                         f"{row.get('epochs')} épocas")
    else:
        lines.append("- nenhuma família: o índice está vazio ou nenhum cartão foi lido")
    lines += [
        "",
        "## Como regenerar",
        "",
        "```",
        "python -m benchmarks.lpm_evidencia --from ~/lpm-campaign --from ~/lpm-archive/2026-11-29 --out docs/campaign",
        "```",
        "",
        "O índice é dado: `evidencia-lpm.json` carrega as mesmas linhas, com o caminho do cartão de origem, para",
        "outro programa conferir sem reler este texto.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="indexa os cartões de uma campanha dentro do repositório")
    parser.add_argument("--from", dest="sources", type=Path, action="append", required=True,
                        help="diretório de campanha (pode repetir); procura model/card.json e model-*/card.json")
    parser.add_argument("--out", type=Path, default=Path("docs/campaign"), help="onde escrever o índice")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    rows = linhas(args.sources)
    args.out.mkdir(parents=True, exist_ok=True)
    document = {"schema": INDEX_SCHEMA, "generated_at": datetime.now(UTC).isoformat(),
                "sources": [str(Path(s).expanduser()) for s in args.sources],
                "n_cards": len([r for r in rows if r.get("family")]),
                "n_families": len({r["family"] for r in rows if r.get("family")}),
                "never_published": list(NUNCA_PUBLICADO),
                "rows": rows}
    (args.out / "evidencia-lpm.json").write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n",
                                                 encoding="utf-8")
    (args.out / "evidencia-lpm.md").write_text(markdown(rows, args.sources), encoding="utf-8")
    if not args.quiet:
        print(f"{document['n_cards']} cartões de {document['n_families']} famílias → "
              f"{args.out / 'evidencia-lpm.json'} e {args.out / 'evidencia-lpm.md'}")
    return 0


if __name__ == "__main__":  # pragma: no cover - command line
    sys.exit(main())
