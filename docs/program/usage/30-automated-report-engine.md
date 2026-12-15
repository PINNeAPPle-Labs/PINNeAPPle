# 30 — Automated report engine

One record, several formats, and a narrative that cannot change the record. `pp.report` is the door onto the three
writers the library already had — the paperkit PDF, the autolab study report, the validation dossier — and
`formats()` says which of PDF/HTML/Markdown/JSON/DOCX this installation can actually write rather than which it
would like to. The namespace is `pp.report` (`pinneapple.report`), a door onto `pinneapple_tools.reporting`,
`pinneapple_autolab.study.report` and `pinneapple_veriphysics.dossier`.

## Template

```python
import tempfile
import zipfile
from pathlib import Path

import pinneapple as pp

print({name: info["available"] for name, info in pp.report.formats().items()})

folder = Path(tempfile.mkdtemp())

paper = pp.report.Paper(title="Bracket verification", subtitle="run-17")
paper.section("Results")
paper.p("The reference measured a mass of 2.263 kg against the surrogate's 2.489 kg.")
pdf = paper.build(folder / "report.pdf")

document = pp.report.Docx(title="Bracket verification")
document.heading("Results", level=1)
document.paragraph("The reference measured a mass of 2.263 kg.")
document.table([["claim", "value"], ["mass", "2.263"], ["verdict", "pass"]])
docx = document.build(folder / "report.docx")

print(pdf.stat().st_size > 10_000, docx.stat().st_size > 500)
print(sorted(zipfile.ZipFile(docx).namelist()))
print(document.unsupported())
```

**What to expect.** `{'pdf': True, 'html': True, 'markdown': True, 'json': True, 'docx': True}` — every format the
phase claims, measured here rather than assumed. Both files are written into a temporary directory: the PDF through
reportlab, the DOCX by writing the three OOXML parts as a zip (`[Content_Types].xml`, `_rels/.rels`,
`word/document.xml`), so `True True` and that three-part list. `unsupported()` names what the DOCX writer does not
produce — `('images', 'footnotes', 'styles', 'headers', 'footers', 'hyperlinks')` — so a caller needing one finds
out before shipping the document.

Prose may interpret the record; it may not alter it:

```python
import pinneapple as pp

evidence = pp.report.Evidence({
    "mass": pp.report.Claim("mass", 2.263, unit="kg", source="run-17", verdict="not_run"),
    "cells": pp.report.Claim("cells", 4096, source="mesh-3"),
})
narrative = pp.report.Narrative("The reference reached a mass of 2.263 kg on 4096 cells.", cites=("mass", "cells"))
print(pp.report.check_narrative(narrative, evidence))
print(pp.report.render_report(narrative, evidence).splitlines()[-2:])

wrong_number = pp.report.Narrative("The reference reached a mass of 2.489 kg.", cites=("mass",))
print(pp.report.check_narrative(wrong_number, evidence))
approval = pp.report.Narrative("The surrogate design was validated.", cites=("mass",))
print(pp.report.check_narrative(approval, evidence))
try:
    pp.report.render_report(approval, evidence)
except Exception as refused:
    print(type(refused).__name__, "-", str(refused).splitlines()[0])
```

**What to expect.** `[]` for the narrative that agrees with the record, then the two table rows rendered **from the
record** (`cells  4096  (informational)  [mesh-3]`, `mass   2.263 kg  (not_run)  [run-17]` — the verdict is the
record's, not the prose's). The two rules that catch drift then fire separately: a number the record does not have
(`the narrative states 2.489, which is not in the evidence (closest claim: mass = 2.263 kg (not_run) [run-17])`)
and an approval word with no passing claim behind it (`the narrative asserts a result (validated) and no claim in
the evidence passed (verdicts: ['informational', 'not_run'])`). `render_report` refuses the second with
`NarrativeAltersEvidence`, and nothing is written.

## Where it lives

- `pinneapple/report.py` — the `pp.report` namespace: `formats`, `writers`, `Paper`, `Docx`, `write_report`,
  `Evidence`, `Claim`, `Narrative`, `check_narrative`, `render_report`.
- `pinneapple_tools/reporting/paperkit.py` — the A4 PDF builder and the figure style used across the repository.
- `pinneapple_tools/reporting/evidence_bound.py` — `Claim`/`Evidence`/`Narrative`, `check`, `require`, `render`,
  `unmentioned`; the record is frozen and the table is generated from it.
- `pinneapple_tools/reporting/docx.py` — `Docx` (three OOXML parts, no dependency), `read_text`, `unsupported()`.
- Tests: `tests/test_evidence_bound_report.py`, `tests/test_result_contract_and_namespaces.py` (the namespace and a
  real PDF written through it).
