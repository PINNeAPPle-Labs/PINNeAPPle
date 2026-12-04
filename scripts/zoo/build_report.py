"""Write the repository's model and dataset report: one card per item, plus the summary tables.

    python scripts/zoo/build_report.py            # writes docs/MODELS_AND_DATASETS.md
    python scripts/zoo/build_report.py --check    # exit 1 when the committed file is out of date

Everything is read from the zoo -- the manifest, the model cards and the dataset cards -- so the report cannot drift
from what ships. The page is the same content as ``pp.zoo.catalogue()`` plus each item's full card, which is what a
reader needs to decide whether a model applies to their problem, and what a reviewer needs to check that it was made
and measured the way it claims.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

TARGET = ROOT / "docs" / "MODELS_AND_DATASETS.md"


def _fmt(v: float) -> str:
    return f"{v:.4g}" if abs(v) < 1e4 else f"{v:.3e}"


def report() -> str:
    import pinneapple as pp
    from pinneapple_hub.zoo import _artifacts as art

    art.manifest()
    lines = [
        "# Models and datasets",
        "",
        "Every pre-trained model and every dataset the PINNeAPPle library ships, with what each one does, the numbers it",
        "was measured at, and how it was generated or trained. This page is generated from the zoo by",
        "`scripts/zoo/build_report.py` -- the manifest, the model cards and the dataset cards -- so it cannot drift from",
        "what `pp.zoo.load` and `pp.datasets.load` actually return. The usage guide is",
        "[the model library](guides/model_library.md); the one-line catalogue is [the zoo catalogue]",
        "(guides/zoo_catalogue.md).",
        "",
        "**Two tiers.** *verified* means the card metrics reproduce on an independent reference and the trust report is",
        "APPROVED. *experimental* means a reproducible base -- weights, card, held-out sample, fine-tuning hook -- whose",
        "own gate is not met or not yet reviewed outside this repository; its card prints the measured number and the",
        "verdict verbatim.",
        "",
        "## Models at a glance",
        "",
        "| Model | Tier | Group | What it does | Headline metric | Verdict |",
        "|---|---|---|---|---|---|",
    ]
    for name in pp.zoo.list():
        e = art.entry("models", name)
        card = pp.zoo.info(name)
        tier = e.get("tier") or ("verified" if card.trust_decision == "APPROVED" else "experimental")
        from pinneapple_hub.zoo import _group_of
        group = _group_of(name, e)
        head = [f"{k} = {_fmt(card.validation_metrics[k])}" for k in e.get("guard_metrics", [])
                if k in card.validation_metrics]
        lines.append(f"| [`{name}`](#{name.replace('_', '-')}) | {tier} | {group} | {card.task} | "
                     f"{'; '.join(head) or '-'} | {card.trust_decision or '-'} |")
    lines += ["", "## Datasets at a glance", "",
              "| Dataset | What it contains | Where it came from | Splits |", "|---|---|---|---|"]
    for name in pp.datasets.list():
        e = art.entry("datasets", name)
        info = pp.datasets.info(name)
        splits = ", ".join(f"{s} {v['n']}" for s, v in info.splits.items())
        lines.append(f"| [`{name}`](#{name.replace('_', '-')}) | {info.title} | {e.get('solver', '') or e.get('source', '')[:60]} | {splits} |")
    lines += ["", "---", "", "## The cards", "",
              "Each section below is the item's own card, rendered from what ships with it.", ""]
    for name in pp.zoo.list():
        card = pp.zoo.info(name)
        lines += [f"<a id=\"{name.replace('_', '-')}\"></a>", "", f"### {name}", "",
                  f"`pp.zoo.load(\"{name}\")` · `pp.zoo.info(\"{name}\")` · `pp.zoo.evaluate(\"{name}\")`", "",
                  card.to_markdown(), ""]
    for name in pp.datasets.list():
        info = pp.datasets.info(name)
        lines += [f"<a id=\"{name.replace('_', '-')}\"></a>", "", f"### {name}", "",
                  f"`pp.datasets.load(\"{name}\")` · `pp.datasets.info(\"{name}\")`", "",
                  info.to_markdown(), ""]
    return "\n".join(lines).rstrip() + "\n"


def main(check: bool) -> int:
    text = report()
    if check:
        current = TARGET.read_text() if TARGET.exists() else ""
        if current.strip() != text.strip():
            print(f"{TARGET} is out of date: run python scripts/zoo/build_report.py")
            return 1
        print(f"{TARGET} is up to date")
        return 0
    TARGET.write_text(text)
    print(f"wrote {TARGET} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    sys.exit(main(ap.parse_args().check))
