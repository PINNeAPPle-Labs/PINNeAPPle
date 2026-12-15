#!/usr/bin/env python3
"""Build the usage guide from ``docs/program/usage/``: a README in the repository and a PDF to hand out.

The templates are the source: one markdown file per phase, each with code that ``scripts/program/usage_check.py``
actually runs. This script renders them twice from the same parse — ``docs/program/usage/README.md``, the guide as a
page someone reads in the repository, and a PDF (``~/Downloads`` by default) for the same content to leave in someone
else's hands — so neither can drift from the templates, and the templates cannot drift from the code without the
checker failing.

    python scripts/program/usage_guide.py --readme                 # docs/program/usage/README.md
    python scripts/program/usage_guide.py [--out path.pdf]         # the PDF
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:                # the report builder lives in the repository, not in site-packages
    sys.path.insert(0, str(ROOT))
USAGE = ROOT / "docs" / "program" / "usage"

TITLE = re.compile(r"^#\s+(\d+)\s+—\s+(.+)$", re.M)
BLOCK = re.compile(r"```python\n(.*?)```", re.S)
REQUIRES = re.compile(r"<!--\s*requires:\s*([^>]+?)\s*-->")
EXPECT = re.compile(r"\*\*What to expect\.\*\*\s*(.+?)(?=\n\n|\n#)", re.S)
LIVES = re.compile(r"## Where it lives\n(.*?)(?=\n## |\Z)", re.S)

#: One line per phase for the guide's index and its section headings. The templates, the code and this guide are all
#: in English, so a reader never switches language halfway through a sentence.
SUMMARY = {
    "01": "the state of the program as a file that is checked, not as memory",
    "02": "the domain, the coordinate systems and the interface between subdomains, in one place",
    "03": "CAD geometry with a drawing check: closed contours, dimensions and a STEP round trip",
    "04": "meshing: the container and gmsh behind one name, with quality and conversion between formats",
    "05": "the problem specification, refused before it runs when it contradicts itself or is underdetermined",
    "06": "one result contract for a classical, a neural and an external solver, with cancel and checkpoint",
    "07": "OpenFOAM, FEniCSx and CalculiX end to end, and BLOCKED when the backend is not installed",
    "08": "linear algebra and numerical families: LU, QR, Cholesky, CG, GMRES, BiCGSTAB, and what each requires",
    "09": "solver selection from the specification and from what this machine actually has",
    "10": "the physical dataset as a schema, with its seven gates and the formats this installation reads",
    "11": "the parametric factory: DOE to solver to study dataset, with a measured budget",
    "12": "one doorway to 107 architectures: build, train, predict, evaluate, save, load, export",
    "13": "the capability registry: what each architecture accepts, measured rather than declared",
    "14": "comparing architectures with seeds and verification gates",
    "15": "automatic search over architecture and hyperparameters inside a declared budget",
    "16": "the loss factory: PDE, boundary, energy and symmetry terms, and the balancer",
    "17": "data splits without leakage: by parameter, by time, by fidelity, and the operating domain",
    "18": "VeriPhysics: numerical verification, model validation and application acceptance, stage by stage",
    "19": "a universal adapter for an external model, and the interface it has to meet",
    "20": "uncertainty quantification: ensembles, MC dropout, conformal",
    "21": "calibrating and propagating uncertainty up to the quantity the client reads",
    "22": "parameter and field inversion behind one API",
    "23": "automatic choice of the inverse method, with the reason for each candidate",
    "24": "inverse design and optimization over the surrogate",
    "25": "the digital twin: state, prediction and assimilation in one object",
    "26": "data and sensor assimilation, including a sensor that arrives out of order",
    "27": "hierarchical and multiphysics twins",
    "28": "visualisation: the field, a solution comparison, and what this installation can render",
    "29": "Blender and Three.js from the same scene",
    "30": "the report with its evidence: every number traceable to its source",
    "31": "the model registry and the inference API",
    "32": "PINNeAPPle Studio consuming the library without reimplementing anything",
    "33": "multiphysics coupling: ports, components and the system that closes them",
    "34": "the engineering knowledge engine: what the library knows about the case",
    "35": "design-space exploration",
    "36": "active learning and multifidelity",
    "37": "workflow orchestration",
    "38": "distributed compute: local, shell and ssh targets, with availability measured before use",
    "39": "continual learning and the model lifecycle",
    "40": "serving: the input schema, a wrong unit refused, and the four answers of a boundary",
    "41": "the engineering asset registry",
    "42": "the engineering component library (pipe, exchanger, pressure profile)",
    "43": "experimental validation and metrology",
    "44": "scientific discovery: EDL, SINDy, PDE-FIND and the dimensional test",
}


def parse(path: Path) -> dict:
    """One template file, as the pieces the guide needs."""
    text = path.read_text()
    header = TITLE.search(text)
    if not header:
        raise SystemExit(f"{path.name} has no '# NN — Title' heading; the guide cannot index it")
    body = text[header.end():]
    purpose = _paragraph(body)
    blocks = []
    for match in BLOCK.finditer(text):
        needs = REQUIRES.findall(text[: match.start()])
        blocks.append({"code": match.group(1).rstrip(), "needs": needs[-1] if needs else ""})
    expect = EXPECT.search(text)
    lives = LIVES.search(text)
    return {
        "id": header.group(1),
        "title": header.group(2).strip(),
        "summary": SUMMARY.get(header.group(1), ""),
        "purpose": purpose,
        "blocks": blocks,
        # the lines are joined, the spacing inside a line is kept: the quoted output has two spaces in it, and a guide
        # that claims exactness cannot quietly reformat what it quotes
        "expect": " ".join(line.strip() for line in expect.group(1).splitlines() if line.strip()) if expect else "",
        "lives": _bullets(lives.group(1) if lives else ""),
        "file": path.name,
    }


def markdown_to_markup(text: str) -> str:
    """Markdown inline formatting as the report builder's markup, with the characters reportlab reserves escaped.

    The templates are markdown because they are read on a screen; the PDF is not, and a literal ``**`` in a technical
    guide is the markdown leaking through. Escaping comes first, so a bolded ``a < b`` stays a comparison.
    """
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text, flags=re.S)
    text = re.sub(r"`([^`]+)`", r'<font face="Courier" size="8">\1</font>', text, flags=re.S)
    # a template that quoted a long output with a double-backtick fence leaves one backtick on each side; the PDF has
    # no markdown to honour, and a stray backtick reads as a typo
    return text.replace("`", "")


def wrap_code(code: str, width: int = 92) -> str:
    """Break code lines that would overflow the page, keeping the continuation distinguishable."""
    lines = []
    for line in code.splitlines():
        while len(line) > width:
            cut = line.rfind(" ", 0, width)
            cut = cut if cut > width // 2 else width
            lines.append(line[:cut].rstrip())
            line = "    " + line[cut:].lstrip()
        lines.append(line)
    return "\n".join(lines)


def _bullets(section: str) -> list[str]:
    """The bullet list of a section, with a wrapped bullet joined back into one line."""
    items: list[str] = []
    for line in section.splitlines():
        if not line.strip():
            continue
        if line.lstrip().startswith("- "):
            items.append(line.lstrip()[2:].strip())
        elif items:
            items[-1] = f"{items[-1]} {line.strip()}"
    return items


def _paragraph(body: str) -> str:
    """The first prose paragraph of the file, with its line breaks joined."""
    for chunk in body.split("\n\n"):
        stripped = chunk.strip()
        if stripped and not stripped.startswith(("#", "```", "<!--", "**What")):
            return re.sub(r"\s+", " ", stripped)
    return ""


def module_map() -> dict:
    """The nine folders, read from the canonical map so the guide cannot show a different library.

    ``docs/architecture/module_map.md`` holds the tree; ``tests/test_module_map.py`` keeps it identical to the one on
    the repository's front page. The guide embeds that tree in the README and, for the PDF, the same folders as a
    table -- the box-drawing characters are not in the fonts a PDF can rely on.
    """
    text = (ROOT / "docs" / "architecture" / "module_map.md").read_text(encoding="utf-8")
    opening = text.index("```")
    closing = text.index("```", opening + 3)
    tree = text[opening + 3: closing].strip("\n")
    groups: dict[str, list[str]] = {}
    current = None
    for line in tree.splitlines():
        top = re.match(r"^[├└]── (.+?)\s*$", line)
        if top:
            current = top.group(1)
            groups[current] = []
            continue
        child = re.match(r"^[│ ]*[├└]── (pinneapple_[a-z0-9_]+)", line)
        if child and current:
            groups[current].append(child.group(1))
    return {"tree": tree, "groups": groups}


_LAYOUT = module_map()


def write_readme(phases: list[dict]) -> Path:
    """``docs/program/usage/README.md`` — the guide itself, built from the template files so it cannot go stale."""
    executable = sum(1 for phase in phases for block in phase["blocks"] if not block["needs"])
    declared = sum(1 for phase in phases for block in phase["blocks"] if block["needs"])
    lines = [
        "# PINNeAPPle, one use case at a time",
        "",
        "A usage guide for the whole library: one case per page, the code that uses it, the output you should see, and",
        "where the code lives. Every Python block here was **executed** before it was written down — the checker in",
        "`scripts/program/usage_check.py` runs all of them and fails when the code moves and the documentation does not.",
        "",
        f"{len(phases)} use cases · {executable} blocks run on this machine · "
        + (f"{declared} declare software this machine does not have" if declared
           else "none declares software this machine does not have"),
        "",
        "The templates are the source: one file per phase in this directory. This README and the PDF are both built",
        "from them, so an edit to a template reaches all three.",
        "",
        "```bash",
        "python scripts/program/usage_check.py                   # run every template",
        "python scripts/program/usage_check.py --list            # what each one needs",
        "python scripts/program/usage_guide.py --readme          # rebuild this file",
        "python scripts/program/usage_guide.py --out guide.pdf   # the whole set as one document",
        "```",
        "",
        "A block that declares software — OpenFOAM, FEniCSx, CalculiX, Blender, a GPU — is marked with",
        "`<!-- requires: … -->` above itself and is reported as not run rather than as a pass.",
        "",
        "## How the library is laid out",
        "",
        "The 48 packages, in nine folders: the same tree the repository's front page shows and",
        "`docs/architecture/module_map.md` holds, with the rules behind the grouping. A module's folder is where a",
        "reader looks first; the import path does not change, and `pp.advanced.<alias>` reaches every one of them",
        "from the top-level package.",
        "",
        "```",
        _LAYOUT["tree"],
        "```",
        "",
        "`pinneapple_models`, `pinneapple_solvers` and `pinneapple_train` are compatibility aliases of the modules",
        "above. Each use case below ends with **Where it lives**, which gives the module and the file its code is in.",
        "",
        "## Contents",
        "",
        "| Phase | Use case | What it answers |",
        "| --- | --- | --- |",
    ]
    for phase in phases:
        lines.append(f"| [{phase['id']}](#{phase['id']}--{_slug(phase['title'])}) | {phase['title']} | {phase['summary']} |")
    for phase in phases:
        lines += ["", f"## {phase['id']} · {phase['title']}", ""]
        if phase["summary"]:
            lines += [f"**What it answers.** {_sentence(phase['summary'])}", ""]
        if phase["purpose"]:
            lines += [phase["purpose"], ""]
        for block in phase["blocks"]:
            if block["needs"]:
                lines += [f"*Needs: {block['needs']} — it does not run on this machine, so it is not measured here.*", ""]
            lines += ["```python", block["code"], "```", ""]
        if phase["expect"]:
            lines += [f"**What to expect.** {phase['expect']}", ""]
        if phase["lives"]:
            lines += ["**Where it lives**", ""] + [f"- {line}" for line in phase["lives"]] + [""]
        lines.append(f"*Template: [{phase['file']}]({phase['file']})*")
    lines.append("")
    target = USAGE / "README.md"
    target.write_text("\n".join(lines))
    return target


def _sentence(summary: str) -> str:
    """A one-line summary as a sentence: the table shows a fragment, the prose around it needs a capital and a stop."""
    if not summary:
        return ""
    return summary[0].upper() + summary[1:] + ("" if summary.endswith(".") else ".")


def _slug(title: str) -> str:
    """The anchor GitHub gives a ``## NN · Title`` heading: lower case, punctuation dropped, spaces to hyphens."""
    cleaned = re.sub(r"[^a-z0-9 -]", "", title.lower())
    return cleaned.replace(" ", "-")


def render(phases: list[dict], out: Path) -> Path:
    from pinneapple_tools.reporting.paperkit import Paper

    paper = Paper(
        title="PINNeAPPle — one use case at a time",
        subtitle="44 executable templates, one per phase of the program",
        report_id="PINNEAPPLE-USAGE",
        footer="PINNeAPPle Labs · usage guide · code in docs/program/usage/",
    )
    executable = sum(1 for phase in phases for block in phase["blocks"] if not block["needs"])
    declared = sum(1 for phase in phases for block in phase["blocks"] if block["needs"])
    paper.abstract(
        f"Forty-four use cases, one template each, every one <b>executed</b> before it appears here. "
        f"{executable} blocks run on this machine and "
        + (f"{declared} declare software this machine does not have, and say so instead of pretending a run."
           if declared else "none declares software this machine does not have.")
        + " The template is the source — <b>docs/program/usage/</b> — and "
        "<b>scripts/program/usage_check.py</b> runs all of them and fails when the code moves and the documentation "
        "does not."
    )

    paper.section("How to read this guide")
    paper.p(
        "Each section is one use case: what the phase delivers, the code that uses it, the output you should see and "
        "where the code lives. Copy the block and run it from the repository root. If a block declares software — "
        "OpenFOAM, FEniCSx, CalculiX, Blender, a GPU — it is marked, and the text says what to install.",
    )
    paper.p(
        "The guide is not a summary of what exists: it is what was <b>measured</b>. Where a phase has a limit, the "
        "limit appears in the text instead of disappearing — a wrapper blocked on a dependency, an export the tracer "
        "cannot see, a method that holds only under the hypothesis it declares for itself.",
    )
    paper.table(
        [["Phase", "Use case", "What it answers"]]
        + [[phase["id"], phase["title"], markdown_to_markup(phase["summary"])] for phase in phases],
        caption=f"The {len(phases)} use cases",
        col_widths_cm=[1.1, 5.2, 9.7],
    )

    paper.section("How the library is laid out")
    paper.p(
        "The forty-eight packages, in nine folders. The folder is where a reader looks first; the import path does not "
        "change, and <b>pp.advanced.&lt;alias&gt;</b> reaches every one of them from the top-level package. The full "
        "tree, with the rules behind the grouping, is <b>docs/architecture/module_map.md</b>.",
    )
    paper.table(
        [["Folder", "Modules"]]
        + [[name, ", ".join(module.replace("pinneapple_", "") for module in modules)]
           for name, modules in _LAYOUT["groups"].items()],
        caption="Nine folders, none of them holding a single module",
        col_widths_cm=[5.0, 11.0],
    )
    paper.p(
        "<b>pinneapple_models</b>, <b>pinneapple_solvers</b> and <b>pinneapple_train</b> are compatibility aliases of "
        "modules in this table, not packages of their own.",
    )

    for phase in phases:
        paper.pagebreak()
        paper.section(f"{phase['id']} · {phase['title']}")
        if phase["summary"]:
            paper.p(f"<b>What it answers:</b> {_sentence(phase['summary'])}")
        paper.p(markdown_to_markup(phase["purpose"]))
        for index, block in enumerate(phase["blocks"]):
            if index:
                # two code blocks in a row read as one; the rule keeps "the first example" and "the second" apart
                paper.p("<font size=7 color='#8a8a8a'>· · ·</font>")
            if block["needs"]:
                paper.p(f"<i>Needs: {block['needs']} — it does not run on this machine, so it is not measured here.</i>")
            paper.code(wrap_code(block["code"]))
        if phase["expect"]:
            paper.p(f"<b>What to expect:</b> {markdown_to_markup(phase['expect'])}")
        if phase["lives"]:
            paper.bullets([markdown_to_markup(line) for line in phase["lives"]])

    paper.section("Reproducing it")
    paper.p("The same templates, run as a gate:")
    paper.code("python scripts/program/usage_check.py            # all of them\n"
               "python scripts/program/usage_check.py --only 12 40  # one at a time\n"
               "python scripts/program/usage_guide.py --out guide.pdf  # rebuild this document")
    paper.p(
        "The state of the program these phases come from is in <b>docs/program/status.json</b>, checked by "
        "<b>scripts/program_status.py --check</b> and published as <b>programa/status.pdf</b>.",
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    paper.build(str(out))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None, help="where to write the PDF (default: ~/Downloads)")
    parser.add_argument("--publish", type=Path, default=None, help="site checkout to copy the PDF into")
    parser.add_argument("--only", nargs="*", default=[])
    parser.add_argument("--readme", action="store_true", help="rewrite docs/program/usage/README.md and exit")
    parser.add_argument("--index", action="store_true", help="the old name for --readme")
    arguments = parser.parse_args(argv)
    if arguments.out is None:
        arguments.out = Path.home() / "Downloads" / "PINNeAPPle-usage-guide.pdf"

    files = sorted(path for path in USAGE.glob("*.md") if TITLE.search(path.read_text()))
    if arguments.only:
        wanted = set(arguments.only)
        files = [path for path in files if TITLE.search(path.read_text()).group(1) in wanted]
    if not files:
        print("no usage templates found in docs/program/usage/")
        return 1

    phases = [parse(path) for path in files]
    if arguments.readme or arguments.index:
        print(f"wrote {write_readme(phases)} — {len(phases)} use cases")
        return 0
    target = render(phases, arguments.out)
    print(f"wrote {target} — {len(phases)} use cases, {sum(len(p['blocks']) for p in phases)} code blocks")
    if arguments.publish:
        destination = arguments.publish / "programa" / "guia-de-uso.pdf"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target, destination)
        print(f"published {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
