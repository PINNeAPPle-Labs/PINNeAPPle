"""O portão da geometria, rodado sobre os datasets que já estão no disco — a auditoria do que a campanha escreveu.

O portão de :mod:`pinneapple_neural.lpm_stages.validity` roda **enquanto** um dataset é gerado. Este módulo o roda
**depois**, sobre cada projeto já escrito: uma campanha que começou antes do portão existir (ou uma que rodou numa
máquina onde ele não estava) tem datasets sem o veredito, e um dataset sem veredito é um dataset que ninguém conferiu.
A auditoria reconstroi o projeto a partir do registro do manifesto, pede a geometria à família de novo — a nuvem é
função do projeto, não do arquivo — e escreve ``gate_audit.json`` ao lado do manifesto.

O que ela não faz: não resolve o campo de novo (o campo é caro, e o que se está conferindo é a geometria), e não
substitui o portão do momento da escrita — aquele recusa, este relata. Um projeto recusado aqui já está no dataset, e o
relatório diz quantos são.

    python -m benchmarks.lpm_audit --out ~/lpm-campaign            # todos os datasets de uma campanha
    python -m benchmarks.lpm_audit --out ~/lpm-campaign --rejected  # só os recusados, com a razão
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

AUDIT_SCHEMA = "pinneapple.lpm.gate_audit/1"


def _family(name: str) -> Any:
    from pinneapple_neural.lpm_pipeline import _family_by_name

    return _family_by_name(name)


def audit_dataset(directory: Path, *, echo=print) -> dict[str, Any]:
    """Confere cada projeto de um dataset contra o portão da geometria e escreve o veredito ao lado do manifesto."""
    from pinneapple_neural.lpm_pipeline import DesignSpec
    from pinneapple_neural.lpm_stages.validity import check_design

    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    name = (manifest.get("family") or {}).get("name") or directory.name
    family = _family(name)
    started = time.monotonic()
    rejected: list[dict[str, Any]] = []
    notes: dict[str, int] = {}
    checked = 0
    for record in manifest.get("designs") or []:
        spec = DesignSpec(geometry=dict(record["geometry"]), operating=dict(record["operating"]),
                          geometry_id=int(record.get("geometry_id") or 0), label=str(record.get("label") or ""),
                          split=str(record.get("split") or ""))
        reason = family.validate(spec)
        if reason:                                       # um projeto que a referência não resolve não tem geometria
            rejected.append({"label": spec.label, "gate": "reference", "reason": reason})
            continue
        points, normals = family.points_and_normals(spec)
        report = check_design(family, spec, np.asarray(points, dtype=float), np.asarray(normals, dtype=float))
        checked += 1
        for note in report.get("notes") or []:
            key = note.split(":")[0]
            notes[key] = notes.get(key, 0) + 1
        if not report["ok"]:
            rejected.append({"label": spec.label, "gate": "geometry", "reason": "; ".join(report["reasons"])})
    payload = {"schema": AUDIT_SCHEMA, "family": name, "dataset": str(directory),
               "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
               "n_designs": int(manifest.get("n_designs") or 0), "n_checked": checked,
               "n_rejected": len(rejected), "rejected": rejected[:200],
               "n_rejected_total": len(rejected), "notes": notes, "seconds": round(time.monotonic() - started, 2)}
    (directory / "gate_audit.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    echo(f"{name:24s} {checked:5d} projetos  {len(rejected):4d} recusados  {payload['seconds']:6.2f}s"
         + (f"  notas: {', '.join(f'{k} x{v}' for k, v in sorted(notes.items()))}" if notes else ""))
    return payload


def audit_campaign(out: Path, *, echo=print, show_rejected: bool = False) -> list[dict[str, Any]]:
    """Every dataset under a campaign directory: the ones with a manifest, in the order the campaign made them."""
    reports = []
    for directory in sorted(Path(out).glob("*/dataset")):
        if not (directory / "manifest.json").is_file():
            continue
        report = audit_dataset(directory, echo=echo)
        reports.append(report)
        if show_rejected:
            for item in report["rejected"]:
                echo(f"    {item['label']}: [{item['gate']}] {item['reason']}")
    if reports:
        total = sum(item["n_checked"] for item in reports)
        bad = sum(item["n_rejected_total"] for item in reports)
        echo(f"\n{len(reports)} dataset(s), {total} projetos conferidos, {bad} recusados")
    return reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Roda o portão da geometria sobre os datasets já escritos.")
    parser.add_argument("--out", type=Path, default=Path("benchmarks/_out/lpm_campaign"),
                        help="o diretório da campanha (o mesmo --out do lpm_campaign)")
    parser.add_argument("--dataset", type=Path, help="um dataset em vez de todos: o diretório que tem manifest.json")
    parser.add_argument("--rejected", action="store_true", help="imprime cada projeto recusado com a razão")
    a = parser.parse_args(argv)
    if a.dataset:
        report = audit_dataset(a.dataset)
        if a.rejected:
            for item in report["rejected"]:
                print(f"  {item['label']}: [{item['gate']}] {item['reason']}")
        return 0 if report["n_rejected_total"] == 0 else 1
    reports = audit_campaign(a.out, show_rejected=a.rejected)
    return 0 if reports and all(item["n_rejected_total"] == 0 for item in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
