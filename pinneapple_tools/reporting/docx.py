"""A .docx writer with no dependency, because the format is a zip and the alternative was a promise.

``pp.report.formats()`` used to report DOCX as unavailable, and the reason it gave was that no writer
existed. That was true and it was also a choice: a Word document is an Office Open XML package — a zip
holding three small XML parts — and writing one is a page of code, not a dependency. ``python-docx`` is a
fine library and is not installed here; a report engine that cannot produce the format its readers ask for
because of that is a report engine with a hole in it.

So this writes the three parts itself: ``[Content_Types].xml``, ``_rels/.rels`` and ``word/document.xml``.
Headings, paragraphs and tables are supported, which is what a technical report is made of. What is *not*
supported is named rather than approximated: images, footnotes, styles, headers and footers have no
representation here, and :meth:`Docx.unsupported` lists them so a caller who needs one finds out before
shipping the document rather than after.

    >>> from pinneapple_tools.reporting.docx import Docx
    >>> d = Docx(title="Verification")
    >>> d.heading("Results", level=1)
    >>> d.paragraph("The model reached an MAE of 0.043 K.")
    >>> d.table([["claim", "value"], ["mae", "0.043"]])
    >>> path = d.build("/tmp/report.docx")          # doctest: +SKIP

The XML is escaped, so a value containing ``<`` or ``&`` produces a document Word opens rather than one it
refuses — which is the failure mode of hand-built OOXML and the reason the escaping is not optional.
"""
from __future__ import annotations

import zipfile
from collections.abc import Sequence
from pathlib import Path
from xml.sax.saxutils import escape

#: What this writer does not produce. Named so a caller can check before relying on it.
UNSUPPORTED: tuple[str, ...] = ("images", "footnotes", "styles", "headers", "footers", "hyperlinks")

_CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/word/document.xml" \
ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"""

_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" \
Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" \
Target="word/document.xml"/>
</Relationships>"""

_DOCUMENT_OPEN = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">\n<w:body>\n'
)
_DOCUMENT_CLOSE = '<w:sectPr/></w:body></w:document>\n'

#: half-points, so 32 is 16 pt
_HEADING_SIZES = {0: 40, 1: 32, 2: 28, 3: 24}


class Docx:
    """A Word document built from headings, paragraphs and tables."""

    def __init__(self, *, title: str = "") -> None:
        self.title = title
        self._body: list[str] = []
        if title:
            self.heading(title, level=0)

    # -- content -------------------------------------------------------------
    def heading(self, text: str, *, level: int = 1) -> Docx:
        """A heading. ``level=0`` is the title."""
        if level not in _HEADING_SIZES:
            raise ValueError(f"level must be one of {sorted(_HEADING_SIZES)}; got {level}")
        size = _HEADING_SIZES[level]
        self._body.append(
            f'<w:p><w:pPr><w:spacing w:before="240" w:after="120"/></w:pPr>'
            f'<w:r><w:rPr><w:b/><w:sz w:val="{size}"/></w:rPr><w:t xml:space="preserve">'
            f"{escape(text)}</w:t></w:r></w:p>\n"
        )
        return self

    def paragraph(self, text: str) -> Docx:
        """A paragraph of body text."""
        self._body.append(
            f'<w:p><w:r><w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>\n'
        )
        return self

    def table(self, rows: Sequence[Sequence[str]], *, header: bool = True) -> Docx:
        """A table. The first row is bold when ``header`` is true."""
        if not rows:
            raise ValueError("a table needs at least one row; an empty table renders as nothing")
        width = len(rows[0])
        if any(len(row) != width for row in rows):
            raise ValueError("every table row must have the same number of cells")
        parts = ['<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/><w:tblBorders>']
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            parts.append(f'<w:{edge} w:val="single" w:sz="4" w:space="0" w:color="999999"/>')
        parts.append("</w:tblBorders></w:tblPr>\n")
        for index, row in enumerate(rows):
            bold = header and index == 0
            parts.append("<w:tr>")
            for cell in row:
                run = f'<w:r><w:rPr><w:b/></w:rPr><w:t xml:space="preserve">{escape(str(cell))}</w:t></w:r>' \
                    if bold else f'<w:r><w:t xml:space="preserve">{escape(str(cell))}</w:t></w:r>'
                parts.append(f'<w:tc><w:tcPr><w:tcW w:w="0" w:type="auto"/></w:tcPr><w:p>{run}</w:p></w:tc>')
            parts.append("</w:tr>\n")
        parts.append("</w:tbl>\n")
        self._body.append("".join(parts))
        return self

    # -- output --------------------------------------------------------------
    def document_xml(self) -> str:
        """The ``word/document.xml`` part, so a caller can inspect what will be written."""
        return _DOCUMENT_OPEN + "".join(self._body) + _DOCUMENT_CLOSE

    def build(self, path: str | Path) -> Path:
        """Write the package. Returns the path, so a caller can report where it landed."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as package:
            package.writestr("[Content_Types].xml", _CONTENT_TYPES)
            package.writestr("_rels/.rels", _RELS)
            package.writestr("word/document.xml", self.document_xml())
        return target

    @staticmethod
    def unsupported() -> tuple[str, ...]:
        """What this writer does not produce, so a caller finds out before shipping the document."""
        return UNSUPPORTED


def read_text(path: str | Path) -> str:
    """The document's text, read back out of the package — the check that it is a zip of the right shape."""
    with zipfile.ZipFile(path) as package:
        xml = package.read("word/document.xml").decode("utf-8")
    return " ".join(part.split("</w:t>")[0] for part in xml.split("<w:t xml:space=\"preserve\">")[1:])
