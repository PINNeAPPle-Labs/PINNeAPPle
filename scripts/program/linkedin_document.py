#!/usr/bin/env python3
"""Build the short technical document: nine things the library does, with the code and the output it prints.

The long guide (``docs/program/usage/README.md``) is a reference: 44 use cases in reading order. This is the same
material cut down to nine chapters for someone who has thirty seconds to decide whether to read further, in the
colours and type of the project site. Nothing here is written for the occasion -- every block is lifted from a
template that ``scripts/program/usage_check.py`` executes, and the output under it is what that block prints.

    python scripts/program/linkedin_document.py [--out path.pdf]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:                 # ``parse`` and ``wrap_code`` live beside this file
    sys.path.insert(0, str(HERE))

from usage_guide import USAGE, markdown_to_markup, parse, wrap_code  # noqa: E402 -- the path above has to exist

#: The site palette (``--ink``, ``--accent``, ``--accent-2`` in its CSS), so the document and the page it points at
#: look like the same project.
INK = "#262626"
MUTED = "#8b8b8b"
PAPER = "#f1f1f1"
BLUE = "#3fa9dc"
BLUE_DEEP = "#005e8b"
ORANGE = "#e07a3c"
ORANGE_DEEP = "#a23a00"

#: ``(template id, chapter title, block index, the sentence that earns the chapter)``. The block index picks which
#: example a chapter shows; the templates carry more than one.
CHAPTERS: list[tuple[str, str, int, str]] = [
    ("03", "Start with the geometry",
     0, "A parametric drawing that checks itself: contours closed end to end, dimensions compared with the distance "
        "they annotate, and a STEP round trip that must measure the same."),
    ("03", "Read a drawing that arrived from somewhere else",
     1, "The same check the other way round: the DXF arrives with a contour that never closes and the answer names "
        "the entity, instead of a mesher failing an hour later."),
    ("04", "Mesh it, and read the mesh back",
     0, "The container and gmsh behind one name, with quality and conversion between formats, so a case does not "
        "depend on which mesher the machine happens to have."),
    ("07", "Run the case, and read what the solver wrote",
     1, "OpenFOAM, CalculiX and FEniCSx behind one contract of six methods, with the fields coming back in one "
        "schema and provenance naming the backend. A solver that is not installed reports blocked, never a run."),
    ("12", "Train the surrogate on that data",
     0, "One doorway to every registered architecture: build, train, predict, evaluate, save, load, export — the "
        "same six verbs whether the model is a Fourier operator or a graph network, and a refusal when the model "
        "cannot take your data."),
    ("20", "Put an uncertainty on the prediction",
     2, "A model someone else trained — no dataset, no wrapper, no record — behind the same framework: conformal "
        "intervals, coverage measured, and a verdict that refuses when the lower bound is under the level asked."),
    ("18", "Verify before you sign",
     0, "Verification, validation and application acceptance, stage by stage, each stage reporting what it could and "
        "could not decide. A check that did not run is NOT RUN, never a pass."),
    ("25", "Keep it alive as a digital twin",
     0, "The state, the prediction and the assimilation in one object: observations arrive, the state moves, and the "
        "history it keeps is what the next step reads."),
    ("40", "Put it behind a boundary, then deploy it",
     0, "A request is checked against the fields, their units and the fitted envelope, and comes back as one of four "
        "outcomes — answered, fallback to the solver, abstained, rejected. A wrong unit is refused, never converted "
        "quietly, and an abstention cannot carry a number."),
    ("29", "Show the result: Blender, a browser, or Unity",
     0, "Ways out of the library into a viewer — a Blender scene, a self-contained Three.js page and a Unity project "
        "— carrying the field and the palette, so a figure is a file someone else can open rather than a screenshot."),
]


#: Which figure goes with which chapter when the two orders differ: the deployment log is figure 10 and the Unity
#: export is figure 9, and the deployment chapter comes first.
FIGURE_ORDER = {9: "10", 10: "09"}

#: What each figure is, said in one line under it. The figure is drawn by ``walkthrough_figures`` from an object the
#: library returned; the caption says which object.
CAPTIONS = {
    "01": "The plate as the geometry API left it: two surfaces, coloured by the field they carry.",
    "02": "check_dxf reading a drawing that arrived with a gap: the contour and the verdict are the library's.",
    "03": "The mesh the mesh API built: every cell, coloured by the area it measured, with the quality report.",
    "04": "What the run wrote: the temperature field after the solve and its centreline, read back from the result.",
    "05": "A surrogate trained here: the loss `train` reported per epoch, and what it predicts against the target.",
    "06": "A conformal interval on a model this package did not train, with the coverage it delivered.",
    "07": "VeriPhysics on an external model: one row per check, in the status it returned.",
    "08": "A twin assimilating: prediction, observations, correction — the history it keeps.",
    "09": "The Unity export's own log, captured while it ran.",
    "10": "The serving boundary's own log: answered, fallback, rejected, abstained.",
}


def chapter_source(phase_id: str) -> dict:
    """The parsed template with this id, from ``docs/program/usage/``."""
    for path in sorted(USAGE.glob(f"{phase_id}-*.md")):
        return parse(path)
    raise SystemExit(f"no template for phase {phase_id} in {USAGE}")


def blocks_with_output(phase_id: str) -> list[tuple[str, str]]:
    """Every code block of a template with the output *that block* prints, not the first one in the file.

    The template holds them in order: a fence, then the paragraph that says what it printed. Pairing them here is
    what keeps a chapter honest, because a document that shows block three beside block one's output is worse than
    no document at all.
    """
    path = next(iter(sorted(USAGE.glob(f"{phase_id}-*.md"))), None)
    if path is None:
        raise SystemExit(f"no template for phase {phase_id} in {USAGE}")
    text = path.read_text()
    pairs: list[tuple[str, str]] = []
    for match in re.finditer(r"```python\n(.*?)```(.*?)(?=```python|\Z)", text, re.S):
        code, tail = match.group(1).rstrip(), match.group(2)
        found = re.search(r"\*\*What to expect\.\*\*\s*(.+?)(?=\n## |\Z)", tail, re.S)
        pairs.append((code, _prose(found.group(1)) if found else ""))
    return pairs


def _prose(text: str) -> str:
    """The expectation as one sentence of prose: a quoted output fence becomes its lines, joined."""
    text = re.sub(r"```[a-z]*\n(.*?)```", lambda m: m.group(1).strip(), text, flags=re.S)
    return " ".join(line.strip() for line in text.splitlines() if line.strip())


def render(out: Path) -> Path:
    import tempfile

    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import HRFlowable, Paragraph, Spacer, Table, TableStyle
    from walkthrough_figures import build as build_figures

    from pinneapple_tools.reporting.paperkit import Paper

    paper = Paper(
        title="PINNeAPPle — a guide to start",
        subtitle="From a drawing to a digital twin: nine steps, each with the code that runs it",
        authors="PINNeAPPle Labs",
        report_id="PINNEAPPLE-WALKTHROUGH",
        footer="PINNeAPPle Labs · pinneapple-labs.github.io",
    )

    ink, blue, orange, muted = (colors.HexColor(c) for c in (INK, BLUE, ORANGE, MUTED))
    for name in ("h1", "h2"):
        if name in paper.S:
            paper.S[name].textColor = ink
    if "h1" in paper.S:
        paper.S["h1"].fontSize = 15.5
        paper.S["h1"].spaceBefore = 4
        paper.S["h1"].spaceAfter = 8

    def masthead() -> list:
        """The dark band the site opens with: the title in white on ink, and the accent rule under it."""
        white = ParagraphStyle("mw", parent=paper.S["title"], textColor=colors.white, alignment=0, fontSize=19,
                               leading=23, spaceAfter=2)
        pale = ParagraphStyle("mp", parent=white, fontName="STIX-I", fontSize=10.5, leading=14,
                              textColor=colors.HexColor("#d9d9d9"), spaceAfter=0)
        band = Table([[Paragraph(paper.title, white)], [Paragraph(paper.subtitle, pale)]],
                     colWidths=[16.4 * cm])
        band.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), ink),
            ("LEFTPADDING", (0, 0), (-1, -1), 14), ("RIGHTPADDING", (0, 0), (-1, -1), 14),
            ("TOPPADDING", (0, 0), (0, 0), 14), ("BOTTOMPADDING", (0, 0), (0, 0), 2),
            ("TOPPADDING", (0, 1), (0, 1), 0), ("BOTTOMPADDING", (0, 1), (0, 1), 12),
        ]))
        meta = [Paragraph(paper.authors, paper.S["meta"]), Paragraph(paper.affiliation, paper.S["meta"]),
                Paragraph(f"{paper.date} · {paper.report_id}", paper.S["meta"])]
        return [band, HRFlowable(width="100%", thickness=3, color=orange, spaceBefore=0, spaceAfter=8), *meta,
                Spacer(1, 0.25 * cm)]

    # the cover paperkit writes is replaced by the band above; the rest of the front matter stays as it is
    paper.story[0:6] = masthead()

    # code sits on the site's paper colour, with a hairline rule, so a long block reads as one object
    paper.S["code"].fontName = "Courier"   # a standard font: no subsetting, renders everywhere the PDF is opened
    paper.S["code"].fontSize = 8.4
    paper.S["code"].leading = 10.6
    paper.S["code"].backColor = colors.HexColor(PAPER)
    paper.S["code"].borderColor = colors.HexColor("#dcdcdc")
    paper.S["code"].borderWidth = 0.4
    paper.S["code"].borderPadding = 6
    paper.S["code"].leftIndent = 4

    def rule(colour, thickness: float = 2.0, before: float = 2, after: float = 12) -> None:
        paper.story.append(HRFlowable(width="100%", thickness=thickness, color=colour,
                                      spaceBefore=before, spaceAfter=after))

    paper.abstract(
        "A guide to start: ten steps from a drawing to a digital twin, in the order a case actually goes — geometry, "
        "mesh, the solver's output, the surrogate, its uncertainty, the verification, the twin, the boundary in front "
        "of it and the viewer at the end. Every block is executed by <b>scripts/program/usage_check.py</b> before it "
        "is allowed into a template, and every figure is drawn from an object the library returned, so what follows "
        "is measured rather than illustrated. The full reference — 44 use cases — is the README of "
        "<b>docs/program/usage/</b>."
    )

    paper.story.append(Paragraph("What this is", paper.S["h1"]))   # unnumbered: the chapters start at one
    paper.p(
        "A physics-AI library is easy to describe and hard to evaluate: the interesting part is not the list of "
        "architectures but whether a case survives contact with a real one. So each chapter below is a use case with "
        "the code that runs it and the exact output it produced here — including the refusals, which are the part "
        "that tells you the library is doing something rather than agreeing with you."
    )
    paper.p(
        f"The palette and the type follow <b>pinneapple-labs.github.io</b>: ink <font color='{INK}'>#262626</font>, the "
        f"blue <font color='{BLUE}'>#3fa9dc</font> for what runs, the orange <font color='{ORANGE}'>#e07a3c</font> "
        "for what refuses. Code is set in monospace, one block per chapter, and every figure is a file the library "
        "wrote."
    )
    paper.table(
        [["#", "Chapter", "What it answers"]]
        + [[str(i), title, phase["summary"]] for i, (phase_id, title, _, _) in
           enumerate(CHAPTERS, start=1) for phase in [chapter_source(phase_id)]],
        caption="The path: ten steps, in the order a case goes",
        col_widths_cm=[0.9, 6.0, 9.1],
    )

    figures = build_figures(Path(tempfile.mkdtemp()) / "figures")

    for number, (phase_id, title, block_index, hook) in enumerate(CHAPTERS, start=1):
        phase = chapter_source(phase_id)
        pairs = blocks_with_output(phase_id)
        code, printed = pairs[min(block_index, len(pairs) - 1)]
        # no forced page break: a chapter that is shorter than a page would leave the rest of it blank, and this is
        # read as a document, not as slides. The coloured rule and the eyebrow are the break.
        rule(orange if number % 2 == 0 else blue, thickness=2.2, before=16, after=10)
        paper.story.append(Paragraph(
            f'<font color="{ORANGE if number % 2 == 0 else BLUE}"><b>CHAPTER {paper.n_sec + 1}</b></font>',
            ParagraphStyle("eyebrow", parent=paper.S["cap"], fontSize=8.5, spaceBefore=0, spaceAfter=2)))
        paper.section(title)
        paper.p(f"<b>{hook}</b>")
        figure = figures.get(FIGURE_ORDER.get(number, f"{number:02d}"))
        if figure is not None:
            paper.figure(str(figure), CAPTIONS.get(FIGURE_ORDER.get(number, f"{number:02d}"), ""), width_cm=15.8)
        paper.code(wrap_code(code))
        Spacer(1, 0.2 * cm)
        rule(muted, thickness=0.6, before=2, after=6)
        paper.p(f"<b>What it printed.</b> {markdown_to_markup(printed) or 'the block runs without output.'}")
        if phase["lives"]:
            paper.bullets([markdown_to_markup(line) for line in phase["lives"]][:2])

    paper.pagebreak()
    rule(blue, thickness=2.2, before=0, after=10)
    paper.section("Where this comes from")
    paper.p(
        "The code above is in <b>github.com/PINNeAPPle-Labs/PINNeAPPle</b>, and the guide it is cut from — 44 use "
        "cases, one per phase of the program, every block executed — is <b>docs/program/usage/README.md</b>. The "
        "project site is <b>pinneapple-labs.github.io</b>. Reproduce any chapter with:"
    )
    paper.code("python scripts/program/usage_check.py --only 12 07 20\n"
               "python scripts/program/usage_guide.py --readme      # the full guide\n"
               "python scripts/program/linkedin_document.py        # this document")
    paper.p(
        "Nothing in this document is a projection. Where a chapter has a limit, the limit is in the text — a backend "
        "that is not installed, a tracer that cannot see a computation, an interval whose coverage bound sits under "
        "the level asked for. That is the product: a library that says what it did."
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    paper.build(str(out))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None,
                        help="where to write the PDF (default: ~/Downloads/PINNeAPPle-walkthrough.pdf)")
    arguments = parser.parse_args(argv)
    out = arguments.out or Path.home() / "Downloads" / "PINNeAPPle-walkthrough.pdf"
    target = render(out)
    print(f"wrote {target} — {len(CHAPTERS)} chapters")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
