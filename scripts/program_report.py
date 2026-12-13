#!/usr/bin/env python3
"""Render ``docs/program/status.json`` as a PDF report, using the library's own paper builder.

The status file is the source of truth and it is JSON, which is right for a gate and wrong for the
person who has to read it. This script is the readable form: the 44 phases with their progress, the
criteria that are still open per phase, and the numbers the gate computed — rendered through
``pinneapple_tools.reporting.paperkit``, so the program's own report is produced by the library it is
about rather than by a second document pipeline.

Every number in the PDF is read from the status file or counted from it; nothing is typed here. A
report that can disagree with the file it summarises is worse than no report.

    python scripts/program_report.py                       # docs/program/status.pdf
    python scripts/program_report.py --out ~/Downloads/x.pdf
    python scripts/program_report.py --publish ../PINNeAPPle-Labs.github.io
    python scripts/program_report.py --json                # the same numbers on stdout

``--publish`` copies the same PDF to ``<site>/programa/status.pdf``, which is the URL to open from a phone.
That directory is deliberately outside the site's report library and disallowed in ``robots.txt``: the
program's status is an internal audit, not a client deliverable, and a link that is easy to reach is not the
same thing as a page that should be indexed.

Exit codes: 0 written, 1 the status file is not valid, 2 reportlab or paperkit is missing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATUS = ROOT / "docs" / "program" / "status.json"
DEFAULT_OUT = ROOT / "docs" / "program" / "status.pdf"

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))  # the checkout, so the script runs without an installed package
from program_status import check, load, overall, phases, progress  # noqa: E402

STATUS_LABEL = {
    "complete": "completo",
    "partially_complete": "parcial",
    "in_progress": "em andamento",
    "blocked": "bloqueado",
    "not_started": "não iniciado",
}


def _totals(document: dict) -> dict:
    verified = recorded = tests = 0
    for phase in phases(document):
        v, r = progress(phase)
        verified += v
        recorded += r
        stats = phase.get("tests") or {}
        tests += int(stats.get("executed", 0))
    return {
        "phases": len(phases(document)),
        "criteria_verified": verified,
        "criteria_recorded": recorded,
        "overall": overall(document),
        "started": sum(1 for p in phases(document) if p.get("status") != "not_started"),
        "complete": sum(1 for p in phases(document) if p.get("status") == "complete"),
        "tests_executed": tests,
    }


def _rows(document: dict) -> list[list[str]]:
    rows = [["#", "fase", "status", "critérios", "depende de"]]
    for phase in phases(document):
        v, r = progress(phase)
        rows.append([
            phase.get("id", ""),
            phase.get("title", "")[:44],
            STATUS_LABEL.get(phase.get("status"), phase.get("status", "")),
            f"{v}/{r}" if r else "0/0",
            ",".join(phase.get("dependencies", [])) or "—",
        ])
    return rows


def render(document: dict, out: Path) -> Path:
    from pinneapple_tools.reporting.paperkit import Paper

    totals = _totals(document)
    baseline = document.get("baseline", {})

    paper = Paper(
        title="Programa de 44 fases — PINNeAPPle",
        subtitle="Plataforma unificada de engenharia computacional e Physics AI",
        report_id="PROGRAM-44",
        footer="PINNeAPPle Labs · acompanhamento do programa de 44 fases",
    )

    paper.abstract(
        f"{totals['started']} das {totals['phases']} fases iniciadas e {totals['complete']} completas. "
        f"{totals['criteria_verified']} de {totals['criteria_recorded']} critérios de aceite verificados "
        f"({totals['overall']:.1%}). Progresso é critério verificado com evidência, nunca linha de código "
        f"nem existência de classe."
    )

    paper.section("Como ler este relatório")
    paper.p(
        "A fonte de verdade é <b>docs/program/status.json</b>, verificado por "
        "<b>scripts/program_status.py --check</b>. Este PDF é a leitura: cada número aqui é lido ou "
        "contado do arquivo, e o portão recusa uma fase que diga <i>completa</i> com critério sem "
        "evidência, com critério verificado sem fonte, ou sobre dependência que não começou."
    )
    paper.bullets([
        f"Pacotes <b>{baseline.get('packages', '?')}</b>, {baseline.get('library_loc', 0):,} linhas de biblioteca, "
        f"{baseline.get('test_files', '?')} arquivos de teste.",
        f"Métodos que o catálogo chama de validados: <b>{baseline.get('validated_methods', '?')}</b>.",
        "Gate local: <b>scripts/local_gate.sh</b> (ruff no diff, testes dos arquivos tocados, checagens "
        "estruturais). GitHub Actions não é usado neste repositório.",
    ])

    paper.section("Quadro das 44 fases")
    paper.table(_rows(document), caption="As 44 fases, o status, os critérios e as dependências",
                col_widths_cm=[0.9, 5.6, 2.1, 1.5, 1.9])

    paper.pagebreak()
    paper.section("O que está aberto, fase por fase")
    for phase in phases(document):
        if phase.get("status") == "not_started":
            continue
        v, r = progress(phase)
        paper.subsection(f"{phase.get('id')} · {phase.get('title')} — {v}/{r}")
        remaining = phase.get("remaining") or []
        blockers = phase.get("blockers") or []
        if remaining:
            paper.bullets([f"falta: {item}" for item in remaining])
        if blockers:
            paper.bullets([f"bloqueio: {item}" for item in blockers])

    lines = baseline.get("must_pass_core", "")
    if lines:
        paper.section("Linha de base medida")
        paper.code(lines)
        for key in ("full_suite_collection", "public_namespace_test", "generated_gate"):
            if baseline.get(key):
                paper.p(f"<b>{key}:</b> {baseline[key]}")

    out.parent.mkdir(parents=True, exist_ok=True)
    paper.build(str(out))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--status", type=Path, default=STATUS)
    parser.add_argument("--json", action="store_true", help="print the numbers instead of writing the PDF")
    parser.add_argument(
        "--publish", type=Path, default=None,
        help="also copy the PDF to <site>/programa/status.pdf, the URL to open from anywhere",
    )
    args = parser.parse_args(argv)

    document = load(args.status)
    problems = check(document)
    if problems:
        for problem in problems:
            print(f"  x {problem}", file=sys.stderr)
        print("the status file is not valid; fix it before rendering", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(_totals(document), indent=2))
        return 0

    try:
        import reportlab  # noqa: F401
    except ImportError:
        print("reportlab is not installed: pip install reportlab", file=sys.stderr)
        return 2

    written = render(document, args.out)
    print(f"wrote {written}")

    if args.publish is not None:
        import shutil

        target = args.publish / "programa" / "status.pdf"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(written, target)
        print(f"published {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
