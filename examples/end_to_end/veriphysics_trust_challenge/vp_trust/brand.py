"""The CHORDIQ brand, in one place, for everything the challenge renders.

The tokens are the ones the company site (`chordiq.net`) is built on: the near-black ground, the teal `--chord` as the
accent, the amber `--signal` for what asks for attention, the dim grey for captions, and Archivo -- self-hosted by the
site, OFL, vendored in `fonts/` -- for the type. A figure or a frame that mixes in another palette stops looking like
the company's own work, and a demonstration of verification is the last place to be loose about a source of truth.

`fonts/Archivo-Variable.ttf` is the site's own `woff2`, decompressed; `fonts/OFL.txt` is its licence.
"""
from __future__ import annotations

import os

INK = "#060910"          # --ink: the ground
INK2 = "#0d131b"         # --ink-2
INK3 = "#141c27"         # --ink-3
LINE = "#1f2933"         # --line
TEXT = "#eef2f5"         # --text
DIM = "#8d9aa8"          # --text-dim
TEAL = "#33c8b8"         # --chord: the accent
TEAL_BRIGHT = "#5be0d0"  # --chord-bright
AMBER = "#e9a23d"        # --signal: what asks for attention
AMBER_BRIGHT = "#f4bb6b"  # --signal-bright
OK = "#3ddc84"           # --ok

FONT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fonts")
#: The site ships one variable file; these are its static instances, so matplotlib gets real 400/600/700/800 faces
#: instead of one family the renderer has to fake bold on.
WEIGHTS = {400: "Archivo-Regular.ttf", 600: "Archivo-SemiBold.ttf", 700: "Archivo-Bold.ttf",
           800: "Archivo-ExtraBold.ttf"}

_PIL_FALLBACK = ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")


def rgb(hex_: str) -> tuple[int, int, int]:
    h = hex_.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def pil_font(size: int, weight: int = 600):
    """Archivo at ``weight`` (100-900); the site's own face, or the best sans the machine has."""
    from PIL import ImageFont

    pick = min(WEIGHTS, key=lambda w: abs(w - weight))
    path = os.path.join(FONT_DIR, WEIGHTS[pick])
    if os.path.exists(path):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    for p in _PIL_FALLBACK:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


def mpl_fonts() -> None:
    """Register Archivo with matplotlib, so a figure's labels are set in the same face as the film."""
    from matplotlib import font_manager, rcParams

    for name in WEIGHTS.values():
        path = os.path.join(FONT_DIR, name)
        if os.path.exists(path):
            try:
                font_manager.fontManager.addfont(path)
            except (OSError, ValueError):
                pass
    rcParams["font.family"] = ["Archivo"]
    rcParams["font.sans-serif"] = ["Archivo", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]
    rcParams["axes.unicode_minus"] = False
