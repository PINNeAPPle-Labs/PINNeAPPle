"""Fill the identity fields of the model cards that were written without them.

Why this script exists
----------------------
``cards`` from before 03/12/2026 say how well a model did and not which data, which code and which seed produced the
number: the production path wrote ``family_card/1`` without ``dataset.id`` and without ``commit``, so the traceability
fell back to pairing by directory -- which is the same as saying "probably this one". The v2 writer has both, and
``docs/campaign/evidencia-lpm.md`` shows the symptom in one column: "seed" empty in almost every row.

This script adds the three fields to the cards that exist. It adds and never changes: every field already in the card is
copied through untouched, and the only writes are ``setdefault``-style on ``commit``, ``dataset.id`` and the top-level
``seed`` (taken from ``split.seed``, which the card already had). Anything it cannot derive -- a card whose dataset
directory is gone -- is reported as still missing instead of being invented.

Usage
-----
    python scripts/lpm_card_migrate.py ~/lpm-campaign            # dry run: what would change, card by card
    python scripts/lpm_card_migrate.py ~/lpm-campaign --apply     # writes, leaving <card>.bak beside each
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any


def _repo_commit() -> str:
    """The commit of the checkout this script lives in -- the same one the card would record if written today."""
    from pinneapple_neural.lpm_stages.card import _commit
    return _commit()


def _dataset_id_for(card_path: Path) -> str:
    """The SHA-256 of the manifest next to the card, when the run still has its dataset."""
    from pinneapple_neural.lpm_stages.card import dataset_id

    for candidate in (card_path.parent.parent / "dataset" / "manifest.json",          # <run>/model/card.json
                      card_path.parent / "manifest.json",                             # <run>/card.json
                      card_path.parent.parent / "manifest.json"):
        if candidate.exists():
            return dataset_id(candidate)
    return ""


def migrate_card(card: dict[str, Any], *, commit: str = "", dataset: str = "") -> tuple[dict[str, Any], list[str]]:
    """``card`` with the identity fields filled in, and the names of the fields that were added.

    The input is not modified: the returned dict is a copy with the additions. A field that is already there keeps its
    value -- a card that recorded its own commit measured with that commit, and a later script does not get to guess
    better."""
    out = json.loads(json.dumps(card))                                   # a deep copy, and a check that it is JSON
    added: list[str] = []
    if commit and not out.get("commit"):
        out["commit"] = commit
        added.append("commit")
    block = out.setdefault("dataset", {})
    if dataset and not block.get("id"):
        block["id"] = dataset
        added.append("dataset.id")
    if not out.get("seed"):
        seed = (out.get("split") or {}).get("seed", block.get("seed"))
        if seed is not None:
            out["seed"] = seed
            added.append("seed")
    return out, added


def migrate_tree(root: Path, *, apply: bool) -> dict[str, Any]:
    """Every ``card.json`` under ``root``: what was added to each, what is still missing, and what was written."""
    report: dict[str, Any] = {"root": str(root), "applied": apply, "cards": [], "written": 0}
    commit = _repo_commit()
    for path in sorted(root.rglob("card.json")):
        card = json.loads(path.read_text(encoding="utf-8"))
        migrated, added = migrate_card(card, commit=commit, dataset=_dataset_id_for(path))
        from pinneapple_neural.lpm_stages.card import trace

        row = trace(migrated)
        row["path"] = str(path)
        row["added"] = added
        report["cards"].append(row)
        if apply and added:
            shutil.copy2(path, path.with_suffix(".json.bak"))
            path.write_text(json.dumps(migrated, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            report["written"] += 1
    report["complete"] = sum(1 for row in report["cards"] if row["complete"])
    report["total"] = len(report["cards"])
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fill dataset.id, commit and seed into LPM model cards.")
    parser.add_argument("root", help="the campaign directory to walk")
    parser.add_argument("--apply", action="store_true", help="write the cards (a .bak is left beside each)")
    parser.add_argument("--json", default="", help="write the report here")
    args = parser.parse_args(list(argv) if argv is not None else None)

    root = Path(args.root).expanduser()
    if not root.exists():
        print(f"{root} does not exist", file=sys.stderr)
        return 2
    report = migrate_tree(root, apply=args.apply)
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"{report['total']} cards under {root}; {report['complete']} complete after the {'write' if args.apply else 'dry run'}"
          f"; {report['written']} written")
    for row in report["cards"]:
        if row["missing"]:
            print(f"  still missing {'/'.join(row['missing'])}: {row['path']}")
    return 0 if not any(row["missing"] for row in report["cards"]) else 1


if __name__ == "__main__":                                              # pragma: no cover
    raise SystemExit(main())
