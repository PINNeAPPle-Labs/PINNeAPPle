- **`pp.report`: a narrative can no longer alter the evidence it describes.** `Claim` is one measured fact
  (value, unit, source, verdict) and `Evidence` is the frozen record; `Narrative` is prose plus the names of
  the claims it talks about. `check_narrative` compares them the only way that catches drift — **every number
  in the prose must be a number in the record**, and every approval word must be backed by a claim whose
  verdict is `pass` — and `render_report` writes the table *from the record*, so a sentence can add
  interpretation and cannot change a figure. A fraction quoted as a percentage, a thousands separator and a
  negative in scientific notation all match; a "not run" described as "validated" does not.

- **DOCX, without a dependency.** A Word document is a zip holding three small XML parts, so
  `pinneapple_tools.reporting.docx.Docx` writes them: headings, paragraphs and tables, with the XML escaped so
  Word opens the file. `pp.report.formats()["docx"]` now reports `available: True` instead of naming a writer
  that did not exist. What it does not produce — images, footnotes, styles, headers, footers, hyperlinks — is
  named by `Docx.unsupported()` rather than approximated.
