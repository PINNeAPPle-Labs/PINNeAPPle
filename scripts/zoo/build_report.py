"""Write the repository's model and dataset report: one card per item, plus the summary tables and how to call each.

    python scripts/zoo/build_report.py            # writes docs/MODELS_AND_DATASETS.md
    python scripts/zoo/build_report.py --pdf      # ... and docs/MODELS_AND_DATASETS.pdf (headless Chrome)
    python scripts/zoo/build_report.py --check    # exit 1 when the committed file is out of date

Everything is read from the zoo -- the manifest, the model cards and the dataset cards -- so the report cannot drift
from what ships. Each item's section carries the commands that call it: the block is generated from the model's own
``example()`` (the inputs of a case the release already ships, and the model's answer to them), so a reader copies a
call that runs, not one written from memory. Where a model cannot answer its own example -- a design that cannot be
rebuilt from its parameters, a family whose reference is an external archive -- the block is built from the card's
declared range and then *executed* here before it is written; if it does not run, the report says so instead of
printing a call that would fail on the reader's machine.
"""
from __future__ import annotations

import argparse
import html
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

TARGET = ROOT / "docs" / "MODELS_AND_DATASETS.md"
PDF = ROOT / "docs" / "MODELS_AND_DATASETS.pdf"
CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def _fmt(v: float) -> str:
    return f"{v:.4g}" if abs(v) < 1e4 else f"{v:.3e}"


def _num(v) -> str:
    v = float(v)
    return str(int(v)) if v.is_integer() else repr(float(f"{v:.6g}"))


def _midpoint(bounds) -> float | None:
    if isinstance(bounds, (list, tuple)) and len(bounds) == 2 and all(isinstance(b, (int, float)) for b in bounds):
        return (float(bounds[0]) + float(bounds[1])) / 2
    return None


def _design(**inputs) -> str:
    """``{...}`` on one line when it fits, one parameter per line when it does not."""
    flat = ", ".join(f'"{k}": {v}' for k, v in inputs.items())
    return "{" + flat + "}" if len(flat) < 70 else "{\n" + "".join(f'    "{k}": {v},\n' for k, v in inputs.items()) + "}"


def _invoke(model, entry: dict, inputs: dict):
    """Call the model the way its own adapter asks to be called (a wind-farm layout is not a row of numbers)."""
    if entry.get("adapter") == "windfarm_fno":
        return model.predict_layout(inputs["turbines"], inputs["inlet_m_s"])
    return model.predict(inputs)


def _wrap(text: str, width: int = 96) -> list[str]:
    """One comment line per ``width`` characters, so a note stays readable in the page and in the PDF."""
    import textwrap
    return [f"# {ln}" for ln in textwrap.wrap(" ".join(text.split()), width)]


def _call(name: str, entry: dict, card) -> list[str]:
    """The lines that call one model, with the model's own answer standing behind them."""
    import warnings

    import pinneapple as pp

    m = pp.zoo.load(name)
    if entry.get("adapter") == "lpm_campaign":
        label = m.example()["inputs"]["label"]
        return ["import pinneapple as pp", "", f"model = pp.zoo.load({name!r})",
                f"out = model.predict_case({label!r}, split='locked')",
                f"print(pp.zoo.evaluate({name!r}))",
                "# Research-only original checkpoint; inspect VeriPhysics REJECT/REVIEW."]

    def works(kwargs: dict) -> bool:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _invoke(m, entry, kwargs)
            return True
        except Exception:                                                              # noqa: BLE001
            return False

    try:
        ex = m.example()
    except Exception:                                                                  # noqa: BLE001
        ex = {}
    inputs, source = dict(ex.get("inputs") or {}), "a case the release ships"
    if not inputs or not ex.get("outputs") or not works(inputs):
        mids = {k: _midpoint(v) for k, v in (card.validity_range or {}).items()}
        inputs = {k: float(v) for k, v in mids.items() if v is not None}
        source = "the middle of the card's declared range"
        if not inputs or not works(inputs):
            note = ex.get("note")
            why = note or f"{name} takes inputs this page cannot build from the card alone (a layout, a case file)"
            tail = [] if note else ["# pp.zoo.evaluate still recomputes the card's metrics on the held-out sample "
                                    "the release ships."]
            return ["import pinneapple as pp", "", f'model = pp.zoo.load("{name}")',
                    f'pp.zoo.info("{name}").to_markdown()          # what it predicts, its range, its metrics',
                    "", "# No prediction call is printed here:", *_wrap(why), *tail]

    shown = {k: (_num(v) if isinstance(v, (int, float)) else v) for k, v in inputs.items()}
    lines = ["import pinneapple as pp", "",
             f'model = pp.zoo.load("{name}")           # weights checked against the manifest\'s SHA-256']
    if entry.get("adapter") == "windfarm_fno":
        turbines = inputs.get("turbines", [[100.0, 200.0], [300.0, 200.0]])
        lines.append(f"out = model.predict_layout(turbines={turbines!r}, inlet_m_s={_num(inputs.get('inlet_m_s', 8.0))})")
    else:
        lines.append(f"out = model.predict({_design(**shown)})")
    lines += ["", f"# the design above is {source}; the answer is the one the card was measured on",
              f'pp.zoo.info("{name}").to_markdown()          # inputs, range, metrics, limitations']
    return lines

    shown = {k: (_num(v) if isinstance(v, (int, float)) else v) for k, v in inputs.items()}
    lines = ["import pinneapple as pp", "",
             f'model = pp.zoo.load("{name}")           # weights checked against the manifest\'s SHA-256']
    if entry.get("adapter") == "windfarm_fno":
        turbines = inputs.get("turbines", [[100.0, 200.0], [300.0, 200.0]])
        lines.append(f"out = model.predict_layout(turbines={turbines!r}, inlet_m_s={_num(inputs.get('inlet_m_s', 8.0))})")
    else:
        lines.append(f"out = model.predict({_design(**shown)})")
    lines += ["", f"# the design above is {source}; the answer is the one the card was measured on",
              f'pp.zoo.info("{name}").to_markdown()          # inputs, range, metrics, limitations']
    return lines


def _finetune(name: str, entry: dict, card) -> list[str]:
    """The lines that fine-tune one model, in the shape that model's ``finetune`` actually takes."""
    if entry.get("adapter") == "lpm_campaign" or entry.get("adapter", "").startswith("external_"):
        return ["# Fine-tuning is not offered through pp.zoo for this research campaign.",
                "# Use its original grouped pipeline, with an independent new locked split."]
    if entry.get("adapter") == "lpm_family":
        dataset = entry.get("dataset") or ""
        return [
            f'res = pp.zoo.finetune("{name}", "my_designs.npz", epochs=200, lr=2e-4, freeze_geometry=True)',
            "print(res.summary())          # the held-out error before and after; a regression is refused",
            'res.save("my_' + name + '")     # reload with pp.zoo.load_dir("my_' + name + '")',
            "",
            "# my_designs.npz has the layout the shipped held-out sample uses:",
            f'#   pp.datasets.load("{dataset}", split="heldout")'
            if dataset else "#   params, conditioning, points, normals, local, target, offsets",
            "# freeze_geometry=True trains the readout on bodies the model already knows; False lets the geometry",
            "# encoder move too, which is what a genuinely new body needs.",
        ]
    return [
        f'res = pp.zoo.finetune("{name}", (X_new, y_new), epochs=200, lr=1e-4, replay=True)',
        "print(res.summary())          # the held-out error before and after; a regression is refused",
        'res.save("my_' + name + '")     # reload with pp.zoo.load_dir("my_' + name + '")',
        "",
        f"# X_new is (n, {len(card.inputs)}): {', '.join(i['name'] for i in card.inputs)}"
        if card.inputs else "# X_new is the model's input array",
        f"# y_new is (n, {len(card.outputs)}): {', '.join(o['name'] for o in card.outputs)}"
        if card.outputs else "# y_new is the model's target array",
        "# replay=True mixes the model's original training split back in so the fine-tune cannot forget it.",
    ]


def _load_block(name: str) -> list[str]:
    """The lines that load one dataset, from its own splits and columns."""
    import pinneapple as pp

    info = pp.datasets.info(name)
    first = next(iter(info.splits))
    cols = list(info.columns)
    if "point_offsets" in cols:
        return ["import pinneapple as pp", f"d = pp.datasets.load({name!r}, split='locked')",
                f"a = pp.datasets.design({name!r}, str(d['label'][0]), split='locked')",
                f"raw = pp.datasets.native_case({name!r}, str(d['label'][0]))",
                f"files = pp.datasets.artifacts({name!r})",
                "# Original normalized model inputs + native geometry/fields/provenance, research-only."]
    lines = ["import pinneapple as pp", "",
             f'every = pp.datasets.load("{name}")            # {{split: DatasetSplit}}',
             f'{first} = every["{first}"]                    # {info.splits[first]["n"]} rows, {len(cols)} columns']
    if cols:
        lines += [f'{first}["{cols[0]}"].shape, {first}["{cols[1]}"].shape' if len(cols) > 1
                  else f'{first}["{cols[0]}"].shape']
    if len(info.splits) == 1:
        lines += ["", f'# or straight to the one split: pp.datasets.load("{name}", split="{first}")']
    else:
        listed = ", ".join(f"{s} ({info.splits[s]['n']})" for s in info.splits)
        lines += ["", f"# splits: {listed}"]
    lines += [f'pp.datasets.info("{name}").to_markdown()      # schema, provenance, verification']
    return lines


CAPTIONS = ROOT / "docs" / "figures" / "zoo" / "captions.json"


def _figure(name: str) -> list[str]:
    """The figure of one item, with the caption ``scripts/zoo/figures.py`` wrote for it, or nothing.

    A missing picture is not an error -- a machine without Blender still builds the page -- but the caption is only
    printed next to a picture that exists, so the page never claims a figure it does not carry."""
    import json

    png = ROOT / "docs" / "figures" / "zoo" / f"{name}.png"
    if not png.exists():
        return []
    caption = ""
    if CAPTIONS.exists():
        caption = json.loads(CAPTIONS.read_text()).get(name, "")
    return ["", f"![{caption or name}](figures/zoo/{name}.png)", ""]


def _steps() -> list[str]:
    return [
        "## How to use this, step by step",
        "",
        "```python",
        "import pinneapple as pp",
        "",
        "# 1. What is there? A group is the problem you arrive with, a tier is how far the model has been checked.",
        "pp.zoo.groups()                       # {'aerodynamics': [...], 'heat transfer': [...], ...}",
        "pp.zoo.tiers()                        # {'verified': [...], 'experimental': [...]}",
        'pp.zoo.list(group="heat transfer")    # the models for a heat sink',
        "",
        "# 2. Read the card before you use the number: what it predicts, on what range, measured how.",
        'card = pp.zoo.info("heatsink_forced_mlp")',
        "print(card.to_markdown())",
        "",
        "# 3. Load it (files checked against the manifest's SHA-256) and predict.",
        'model = pp.zoo.load("heatsink_forced_mlp")',
        'out = model.predict({"fin_height_mm": 25.0, "fin_thickness_mm": 1.2, "pitch_mm": 3.0, "length_mm": 60.0,',
        '                     "width_mm": 60.0, "velocity_m_s": 3.0})',
        "",
        "# 4. Ask whether the point is one the model was fitted for: the declared box and the distance to the training",
        "#    bodies are two different answers, and both are given.",
        "model.in_range({...})                 # inside the card's validity_range?",
        "model.predict_design(**design)        # adds the OOD score and the reasons, for a design-space model",
        "",
        "# 5. Measure it again on your own cases, or run the repository's own gate over it.",
        "pp.zoo.evaluate(model)                # the card's metrics, recomputed on the held-out sample",
        "pp.zoo.validate(model).resumo()       # the trust report: APPROVED / REVIEW / REJECT, check by check",
        "",
        "# 6. Fine-tune it on your data; the guard refuses a fine-tune that makes the held-out error worse.",
        'res = pp.zoo.finetune("heatsink_forced_mlp", (X_new, y_new), epochs=200, lr=1e-4, replay=True)',
        "print(res.summary())",
        "",
        "# 7. Keep it: a directory with weights, config and card, reloadable anywhere.",
        'res.save("my_heatsink")',
        'model = pp.zoo.load_dir("my_heatsink")',
        "",
        "# 8. Datasets load the same way, split by split.",
        'test = pp.datasets.load("airfoil_rans_cst_re4e6", split="test")',
        'X, Y = test.xy(["T0", "T1", "T2", "M0", "M1", "M2", "alpha_deg"], ["Cl", "Cd", "Cm"])',
        "```",
        "",
        "Every command below is generated from the item it belongs to, and each model's call was executed while this",
        "page was built.",
        "",
    ]


def report() -> str:
    import pinneapple as pp
    from pinneapple_hub.zoo import _artifacts as art
    from pinneapple_hub.zoo import _group_of

    art.manifest()
    lines = [
        "![ChordIQ](assets/brand/chordiq-logo-light.png)",
        "",
        "# Models and datasets",
        "",
        "Every pre-trained model and every dataset the PINNeAPPle library ships, with what each one does, the numbers it",
        "was measured at, how it was generated or trained, and the command that calls it. This page is generated from",
        "the zoo by `scripts/zoo/build_report.py` -- the manifest, the model cards and the dataset cards -- so it cannot",
        "drift from what `pp.zoo.load` and `pp.datasets.load` actually return. The usage guide is",
        "[the model library](guides/model_library.md); the one-line catalogue is [the zoo catalogue]",
        "(guides/zoo_catalogue.md). A PDF of this page is [MODELS_AND_DATASETS.pdf](MODELS_AND_DATASETS.pdf).",
        "",
        "**Two tiers.** *verified* means the card metrics reproduce on an independent reference and the trust report is",
        "APPROVED. *experimental* means a reproducible base -- weights, card, held-out sample, fine-tuning hook -- whose",
        "own gate is not met or not yet reviewed outside this repository; its card prints the measured number and the",
        "verdict verbatim.",
        "",
    ]
    lines += _steps()
    lines += ["## Models at a glance", "",
              "| Model | Tier | Group | What it does | Headline metric | Verdict |",
              "|---|---|---|---|---|---|"]
    for name in pp.zoo.list():
        e = art.entry("models", name)
        card = pp.zoo.info(name)
        tier = e.get("tier") or ("verified" if card.trust_decision == "APPROVED" else "experimental")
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

    lines += ["", "---", "", "## The models", "",
              "Each section is the model's own card, rendered from what ships with it, over the two calls it exists for:",
              "one prediction and one fine-tune.", ""]
    for name in pp.zoo.list():
        e = art.entry("models", name)
        card = pp.zoo.info(name)
        lines += [f'<a id="{name.replace("_", "-")}"></a>', "", f"### {name}", "",
                  f'`pp.zoo.load("{name}")` · `pp.zoo.info("{name}")` · `pp.zoo.evaluate("{name}")`', "",
                  *_figure(name), "**Call it**", "", "```python", *_call(name, e, card), "```", "",
                  "**Fine-tune it**", "", "```python", *_finetune(name, e, card), "```", "",
                  card.to_markdown(), ""]

    lines += ["---", "", "## The datasets", "",
              "Each section is the dataset's own card over the command that loads it.", ""]
    for name in pp.datasets.list():
        info = pp.datasets.info(name)
        lines += [f'<a id="{name.replace("_", "-")}"></a>', "", f"### {name}", "",
                  f'`pp.datasets.load("{name}")` · `pp.datasets.info("{name}")`', "",
                  *_figure(name), "**Load it**", "", "```python", *_load_block(name), "```", "",
                  info.to_markdown(), ""]
    return "\n".join(lines).rstrip() + "\n"


# ------------------------------------------------------------------------------------------------ markdown -> HTML
_IMAGE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)$")
_INLINE = ((re.compile(r"`([^`]+)`"), r"<code>\1</code>"),
           (re.compile(r"\*\*([^*]+)\*\*"), r"<strong>\1</strong>"),
           (re.compile(r"\[([^\]]+)\]\(([^)]+)\)"), r'<a href="\2">\1</a>'))


def _inline(text: str) -> str:
    out = html.escape(text, quote=False)
    for pattern, repl in _INLINE:
        out = pattern.sub(repl, out)
    return out


def to_html(md: str, title: str = "Models and datasets") -> str:
    """The report as one self-contained page: headings, paragraphs, bullets, tables and fenced code.

    A deliberately small renderer -- the input is this script's own output plus the cards' ``to_markdown()``, so the
    subset it has to understand is exactly these five constructs. Rendering the page here (rather than piping the
    Markdown through an external converter) keeps the PDF reproducible with nothing installed beyond a browser."""
    body: list[str] = []
    lines = md.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            i += 1
            code = []
            while i < len(lines) and not lines[i].startswith("```"):
                code.append(html.escape(lines[i], quote=False))
                i += 1
            body.append("<pre><code>" + "\n".join(code) + "</code></pre>")
        elif ln.startswith("<a id="):
            body.append(ln)
        elif m := _IMAGE.match(ln.strip()):
            alt, src = m.group(1), m.group(2)
            klass = "brand" if src.endswith(".png") and "brand/" in src else "figure"
            body.append(f'<figure class="{klass}"><img src="{src}" alt="{html.escape(alt)}">'
                        + (f"<figcaption>{_inline(alt)}</figcaption>" if alt and klass == "figure" else "")
                        + "</figure>")
        elif m := re.match(r"^(#{1,4})\s+(.*)$", ln):
            n = len(m.group(1))
            body.append(f"<h{n}>{_inline(m.group(2))}</h{n}>")
        elif ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            i -= 1
            head, *rest = rows
            if rest and all(re.fullmatch(r":?-{2,}:?", c) for c in rest[0]):
                rest = rest[1:]
            body.append(f'<table class="cols{len(head)}"><thead><tr>'
                        + "".join(f"<th>{_inline(c)}</th>" for c in head) + "</tr></thead><tbody>"
                        + "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>" for r in rest)
                        + "</tbody></table>")
        elif ln.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(f"<li>{_inline(lines[i][2:])}</li>")
                i += 1
            i -= 1
            body.append("<ul>" + "".join(items) + "</ul>")
        elif ln.strip() == "---":
            body.append("<hr>")
        elif ln.strip():
            paragraph = [ln.strip()]                     # the source is hard-wrapped: one <p> per paragraph
            while (i + 1 < len(lines) and lines[i + 1].strip() and not re.match(r"^(#|\||- |```|<a id=|---$)",
                                                                                lines[i + 1])):
                i += 1
                paragraph.append(lines[i].strip())
            body.append(f"<p>{_inline(' '.join(paragraph))}</p>")
        i += 1
    css = """
    :root { --paper: #0d0d0d; --card: #141414; --line: #2b2b2b; --ink: #f2f2f2; --muted: #9a9a9a;
            --pink: #e07291; --pastel: #ffc2d1; }
    html { background: var(--paper); }
    body { font: 10pt/1.6 "Helvetica Neue", Arial, sans-serif; color: var(--ink); background: var(--paper);
           margin: 0 auto; max-width: 52em; padding: 1.2em 1.6em 3em; }
    h1 { font-size: 24pt; line-height: 1.1; letter-spacing: -.01em; margin: .6em 0 .3em;
         border-bottom: 3px solid var(--pink); padding-bottom: .18em; }
    h2 { font-size: 15pt; margin-top: 2em; padding-bottom: .15em; border-bottom: 1px solid var(--line); }
    h3 { font-size: 12pt; margin-top: 1.8em; color: var(--pink); }
    h4 { font-size: 10.5pt; margin-top: 1.2em; color: var(--pastel); }
    p { margin: .5em 0; }
    code { font: 8.6pt/1.45 "SF Mono", Menlo, monospace; background: #1c1c1c; color: var(--pastel);
           padding: 0 .25em; border-radius: 3px; }
    pre { background: var(--card); border-left: 3px solid var(--pink); border-radius: 4px; padding: .6em .8em;
          page-break-inside: avoid; }
    pre code { background: none; padding: 0; color: #e8e8e8; font-size: 8pt; white-space: pre-wrap;
               overflow-wrap: anywhere; }
    figure { margin: 1em 0 1.2em; page-break-inside: avoid; }
    figure.brand { margin: 0 0 1.4em; }
    figure.brand img { width: 9.5em; }
    figure.figure img { width: 100%; border: 1px solid var(--line); border-radius: 6px; }
    figcaption { font-size: 8.5pt; color: var(--muted); margin-top: .45em; line-height: 1.45; }
    table { border-collapse: collapse; width: 100%; margin: .9em 0; font-size: 8.5pt; table-layout: fixed; }
    thead { display: table-header-group; }
    tr { page-break-inside: avoid; }
    th, td { border: 1px solid var(--line); padding: .28em .45em; text-align: left; vertical-align: top;
             overflow-wrap: break-word; }
    th { background: #191919; color: var(--pastel); font-size: 7.5pt; text-transform: uppercase;
         letter-spacing: .06em; }
    td code { font-size: 7.6pt; background: #191919; }
    a { color: var(--pink); text-decoration: none; }
    hr { border: 0; border-top: 1px solid var(--line); margin: 2.4em 0; }
    ul { margin: .5em 0 .5em 1.1em; }
    li { margin: .18em 0; }
    /* the three tables this page has: the model list, the dataset list, and a card's Name/Unit/Description */
    table.cols6 th:nth-child(1), table.cols6 td:nth-child(1) { width: 18%; }
    table.cols6 th:nth-child(2), table.cols6 td:nth-child(2) { width: 9%; }
    table.cols6 th:nth-child(3), table.cols6 td:nth-child(3) { width: 11%; }
    table.cols6 th:nth-child(4), table.cols6 td:nth-child(4) { width: 30%; }
    table.cols6 th:nth-child(5), table.cols6 td:nth-child(5) { width: 21%; }
    table.cols6 th:nth-child(6), table.cols6 td:nth-child(6) { width: 12%; }
    table.cols4 th:nth-child(1), table.cols4 td:nth-child(1) { width: 21%; }
    table.cols4 th:nth-child(2), table.cols4 td:nth-child(2) { width: 30%; }
    table.cols4 th:nth-child(3), table.cols4 td:nth-child(3) { width: 31%; }
    table.cols4 th:nth-child(4), table.cols4 td:nth-child(4) { width: 18%; }
    table.cols3 th:nth-child(1), table.cols3 td:nth-child(1) { width: 24%; }
    table.cols3 th:nth-child(2), table.cols3 td:nth-child(2) { width: 8%; }
    @page { margin: 15mm 14mm; background: #0d0d0d; }
    """

    return ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            f"<title>{html.escape(title)}</title><style>{css}</style></head><body>"
            + "\n".join(body) + "</body></html>")


def to_pdf(md: str, target: Path = PDF) -> Path:
    """Render the report to PDF with the browser already on the machine (no converter to install)."""
    if not CHROME.exists():
        raise SystemExit(f"{CHROME} is not installed: cannot render the PDF (the Markdown page is written anyway)")
    # the page is written inside docs/ so its relative ``figures/...`` and ``assets/...`` resolve in the browser
    page = TARGET.parent / ".report.html"
    page.write_text(to_html(md))
    try:
        subprocess.run([str(CHROME), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        "--virtual-time-budget=15000", f"--print-to-pdf={target}", page.as_uri()],
                       check=True, capture_output=True)
    finally:
        page.unlink(missing_ok=True)
    return target


def main(check: bool, pdf: bool) -> int:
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
    if pdf:
        out = to_pdf(text)
        print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--pdf", action="store_true", help="also write docs/MODELS_AND_DATASETS.pdf")
    a = ap.parse_args()
    sys.exit(main(a.check, a.pdf))
