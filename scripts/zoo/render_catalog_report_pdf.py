"""Portable ReportLab fallback for the catalogue Markdown's complete printable report.

Usage: python scripts/zoo/render_catalog_report_pdf.py
Optional dependency: reportlab; system fonts DejaVu Sans / Mono.
The Markdown remains the canonical content, this does not load models or alter measurements.
"""

from __future__ import annotations

import re
from pathlib import Path

from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

rl_config.useA85 = 0
ROOT = Path(__file__).resolve().parents[2]
FONTDIR = Path("/usr/share/fonts/truetype/dejavu")
for name, file in (
    ("Body", "DejaVuSans.ttf"),
    ("Bold", "DejaVuSans-Bold.ttf"),
    ("Code", "DejaVuSansMono.ttf"),
):
    pdfmetrics.registerFont(TTFont(name, str(FONTDIR / file)))


def render(src: Path, target: Path) -> None:
    c = Canvas(str(target), pagesize=A4, pageCompression=1)
    c.setTitle("PINNeAPPle — Models and datasets")
    c.setAuthor("PINNeAPPle Labs / ChordIQ")
    w, h = A4
    left = 42
    width = w - 2 * left
    y = h - 48
    page = 1

    def footer():
        c.setStrokeColor(colors.HexColor("#CBD5E1"))
        c.line(left, 32, w - left, 32)
        c.setFont("Body", 8)
        c.setFillColor(colors.HexColor("#64748B"))
        c.drawString(left, 20, "PINNeAPPle  |  Research catalogue")
        c.drawRightString(w - left, 20, str(page))

    def newpage():
        nonlocal y, page
        footer()
        c.showPage()
        page += 1
        y = h - 48

    def ensure(n):
        if y - n < 46:
            newpage()

    def wrap(t, font, size, available):
        lines = []
        for line in simpleSplit(t, font, size, available):
            while pdfmetrics.stringWidth(line, font, size) > available:
                lo, hi = 1, len(line)
                while lo < hi:
                    m = (lo + hi + 1) // 2
                    if pdfmetrics.stringWidth(line[:m], font, size) <= available:
                        lo = m
                    else:
                        hi = m - 1
                lines.append(line[:lo])
                line = line[lo:]
            lines.append(line)
        return lines or [""]

    def draw(t, font="Body", size=8.7, leading=12, indent=0, color="#172B42"):
        nonlocal y
        for line in wrap(t, font, size, width - indent):
            ensure(leading)
            c.setFont(font, size)
            c.setFillColor(colors.HexColor(color))
            c.drawString(left + indent, y, line)
            y -= leading

    code = False
    for line in src.read_text().splitlines():
        if line.startswith("```"):
            code = not code
            y -= 4
            continue
        if line.startswith("<a id="):
            continue
        if not line.strip():
            y -= 4
            continue
        if code:
            draw(line, "Code", 7.6, 10.5, 5, "#334155")
            continue
        im = re.match(r"^!\[(.*)\]\(([^)]+)\)$", line)
        if im:
            p = src.parent / im.group(2)
            if "assets/brand/" in im.group(2):
                p = src.parent / "assets/brand/chordiq-logo-horizontal.png"
                if p.is_file():
                    image = ImageReader(str(p))
                    iw, ih = image.getSize()
                    scale = min(230 / iw, 48 / ih)
                    ensure(ih * scale + 24)
                    c.setFillColor(colors.HexColor("#10222F"))
                    c.roundRect(
                        left,
                        y - ih * scale - 12,
                        iw * scale + 20,
                        ih * scale + 14,
                        5,
                        fill=1,
                        stroke=0,
                    )
                    c.drawImage(
                        image,
                        left + 10,
                        y - ih * scale - 5,
                        width=iw * scale,
                        height=ih * scale,
                        mask="auto",
                    )
                    y -= ih * scale + 28
            elif p.is_file():
                image = ImageReader(str(p))
                iw, ih = image.getSize()
                scale = min(width / iw, 190 / ih)
                ensure(ih * scale + 24)
                c.drawImage(
                    image, left, y - ih * scale, width=iw * scale, height=ih * scale, mask="auto"
                )
                y -= ih * scale + 8
            if im.group(1) and "assets/brand/" not in im.group(2):
                draw(im.group(1), size=8, color="#64748B")
            continue
        title = re.match(r"^(#{1,4})\s+(.*)$", line)
        if title:
            level = len(title.group(1))
            size = {1: 22, 2: 15, 3: 12, 4: 10}[level]
            ensure(size + 35)
            y -= 8
            draw(title.group(2), "Bold", size, size + 5, 0, "#0F5369" if level < 3 else "#193D52")
            y -= 4
        elif line.startswith("|"):
            if set(line.replace("|", "").replace("-", "").replace(":", "").strip()) == set():
                continue
            cells = [
                re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", x.strip()).replace("`", "")
                for x in line.strip("|").split("|")
            ]
            draw("  |  ".join(cells), size=8, leading=10.5, color="#24455A")
        else:
            t = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", line).replace("**", "").replace("`", "")
            draw(t)
    footer()
    c.save()


if __name__ == "__main__":
    render(ROOT / "docs/MODELS_AND_DATASETS.md", ROOT / "docs/MODELS_AND_DATASETS.pdf")
