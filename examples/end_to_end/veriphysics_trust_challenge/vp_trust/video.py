"""The film: frames composed from the stills and the figures the study produced, and nothing else.

Every background in the cut is a file stage 5 wrote -- a Blender still of a prediction or of the solver's own field, or
a figure whose numbers came from the checks. The typography, the transitions and the captions are drawn here, so a cut
cannot say anything the study did not measure; the scene list is data (``SCENES``), which is how the same code renders
the long cut, the 15-second cut, the vertical and the square one.

The sound is a bed synthesised in this file (no licensed music, nothing sent anywhere); ``--silent`` drops it.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import brand

INK, MUTED = brand.rgb(brand.TEXT), brand.rgb(brand.DIM)
BLUE, RUST = brand.rgb(brand.TEAL), brand.rgb(brand.AMBER)     # accent and signal, as on the company site
AMBER, GREEN = RUST, brand.rgb(brand.OK)
GROUND = brand.rgb(brand.INK)


def font(size: int, weight: int = 600) -> ImageFont.FreeTypeFont:
    return brand.pil_font(size, weight)


@dataclass
class Scene:
    """One shot: a background file (or a colour), the text over it, and how long it holds."""

    seconds: float
    text: list[str]
    sub: str = ""
    background: str | None = None
    tint: tuple[int, int, int] = INK
    kicker: str = ""
    zoom: tuple[float, float] = (1.0, 1.05)
    align: str = "left"
    inset: bool = False          # a figure (chart) rather than a picture: scaled whole into the right-hand panel


def _fit(img: Image.Image, size: tuple[int, int], zoom: float, focus: tuple[float, float] = (0.5, 0.5)) -> Image.Image:
    W, H = size
    s = max(W / img.width, H / img.height) * zoom
    w, h = int(img.width * s), int(img.height * s)
    im = img.resize((w, h), Image.LANCZOS)
    x = int((w - W) * focus[0])
    y = int((h - H) * focus[1])
    return im.crop((x, y, x + W, y + H))


def _gradient(size: tuple[int, int], top: tuple[int, int, int] = GROUND,
              bottom: tuple[int, int, int] = (18, 24, 32)) -> Image.Image:
    W, H = size
    col = np.linspace(0, 1, H)[:, None, None]
    arr = (np.array(top)[None, None, :] * (1 - col) + np.array(bottom)[None, None, :] * col).repeat(W, 1)
    return Image.fromarray(arr.astype(np.uint8), "RGB")


def _scrim(img: Image.Image, side: str = "left", strength: float = 0.92) -> Image.Image:
    """A dark gradient over one side, so the type has a ground to sit on.

    Strong enough for a streamline: a bright line crossing the kicker was still winning against the letters at 0.82.
    """
    W, H = img.size
    x = np.linspace(0, 1, W)[None, :].repeat(H, 0)
    a = np.clip((1 - x / 0.78) if side == "left" else (x - 0.22) / 0.78, 0, 1) ** 0.95 * strength
    arr = np.asarray(img, float)
    dark = np.array(GROUND, float)[None, None, :]
    out = arr * (1 - a[..., None]) + dark * a[..., None]
    return Image.fromarray(out.astype(np.uint8), "RGB")


def _scrim_low(img: Image.Image, start: float = 0.34, end: float = 0.56) -> Image.Image:
    """A vertical frame stacks: the picture keeps the top, the type gets the ground under it.

    A left-hand gradient does not work in 9:16 -- the field is above the sentence, not beside it -- so the bottom of the
    frame becomes the page, with a soft edge where the picture ends.
    """
    W, H = img.size
    y = np.linspace(0, 1, H)[:, None].repeat(W, 1)
    a = np.clip((y - start) / (end - start), 0, 1) ** 0.85
    arr = np.asarray(img, float)
    dark = np.array(GROUND, float)[None, None, :]
    return Image.fromarray((arr * (1 - a[..., None]) + dark * a[..., None]).astype(np.uint8), "RGB")


def _panel(img: Image.Image, side: str = "left", alpha: float = 0.62) -> Image.Image:
    """A translucent panel under the type, for backgrounds that are dense (a figure is not a photograph).

    A gradient alone is enough over a dark render; over a plot with a bright colour field the type needs its own
    ground, or the numbers of the figure show through the sentence that is reading them.
    """
    W, H = img.size
    w = int(W * (0.52 if side == "left" else 0.46))
    x0 = 0 if side == "left" else W - w
    box = (x0, int(H * 0.40), x0 + w, int(H * 0.96))
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rectangle(box, fill=(int(GROUND[0]), int(GROUND[1]), int(GROUND[2]), int(255 * alpha)))
    return Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")


def _inset(img: Image.Image, size: tuple[int, int]) -> tuple[Image.Image, float]:
    """Put a dense figure on one side as a clean inset instead of using it as wallpaper.

    A plot full of numbers is not a photograph: laid edge to edge under type, the numbers of the figure and the words
    of the sentence land on top of each other. The figure keeps the right (or left) of the frame at full contrast and
    the type gets a quiet ground that still carries a ghost of it.

    The figure is scaled whole -- never cropped -- and its own alpha is honoured, so a figure saved with a transparent
    ground floats on the frame instead of sitting in a rectangle of a slightly different black.
    """
    from PIL import ImageFilter

    W, H = size
    wide = W >= 1.5 * H                                # 16:9 gets the side panel; vertical and square stack
    # the ground is the size of the frame, not of the figure: a blurred copy of the figure, dimmed to a ghost, and the
    # figure itself scaled whole into its box. A figure that is mostly black with a few bright cells leaves that ghost
    # as a faint rectangle across the middle of the frame, which reads as a mistake and not as a ground -- the stacked
    # layouts get the plain gradient instead.
    if wide:
        ghost = _fit(img.convert("RGB"), size, 1.0, (0.5, 0.5))
        ground = Image.eval(ghost.filter(ImageFilter.GaussianBlur(min(W, H) * 0.02)), lambda v: int(v * 0.07))
    else:
        # flat ground, not the gradient: a figure is saved on the page's own black, and against a vertical ramp its
        # rectangle shows as a seam from the top edge to the bottom
        ground = Image.new("RGB", size, GROUND)
    d = ImageDraw.Draw(ground)
    if wide:
        x0, x1 = int(W * 0.435), int(W * 0.992)
        y0, y1 = int(H * 0.09), int(H * 0.91)
    else:                                              # portrait or square: the figure on top, the sentence below
        x0, x1 = int(W * 0.04), int(W * 0.96)
        y0, y1 = int(H * 0.07), int(H * 0.55)
    box_w, box_h = x1 - x0, y1 - y0
    scale = min(box_w / img.width, box_h / img.height)
    panel_img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.LANCZOS)
    px = x0 + (box_w - panel_img.width) // 2
    py = y0 + (box_h - panel_img.height) // 2
    if panel_img.mode == "RGBA":
        ground.paste(panel_img, (px, py), panel_img)
    else:
        ground.paste(panel_img, (px, py))
        d.rectangle((px - 2, py - 2, px + panel_img.width + 1, py + panel_img.height + 1), outline=(38, 48, 64),
                    width=2)
    return ground, (py + panel_img.height) / H          # how far down the picture reaches: the type follows it


def _reason(text: str) -> str:
    """The verdict's reason as a sentence, not as a variable name.

    ``field_scalar_consistency`` under a title is a check id that leaked onto the screen; the words are the same, the
    underscores are what makes it read like a log line.
    """
    return (text or "").replace("_", " ")


def _tracked_width(d: ImageDraw.ImageDraw, text: str, f: ImageFont.FreeTypeFont, tracking: float = 0.18) -> float:
    return sum(d.textlength(ch, font=f) + f.size * tracking for ch in text)


def _fit_tracked(d: ImageDraw.ImageDraw, text: str, size: int, tracking: float, max_w: float,
                 weight: int = 600, floor: float = 0.72) -> tuple[str, ImageFont.FreeTypeFont]:
    """A tracked line that has to stay inside its column: shrink it a little, then shorten it.

    The kicker of a panel scene ran under the figure at the full size, and a word disappearing behind a plot is worse
    than a shorter line. Shrinking comes first because the type should keep its size; an ellipsis is the last resort.
    """
    s = size
    while s > size * floor and _tracked_width(d, text, font(s, weight), tracking) > max_w:
        s -= 1
    f = font(s, weight)
    if _tracked_width(d, text, f, tracking) <= max_w:
        return text, f
    cut = text
    while cut and _tracked_width(d, cut + "…", f, tracking) > max_w:
        cut = cut[:-1].rstrip(" ·—-")
    return (cut + "…" if cut else text), f


def _tracked(d: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, f: ImageFont.FreeTypeFont,
             fill, tracking: float = 0.18, stroke: int = 0) -> int:
    """Draw text with letter-spacing; returns the width. Pillow has no tracking, and a caption set solid looks like a
    terminal next to a poster."""
    x, y = xy
    for ch in text:
        d.text((x, y), ch, font=f, fill=fill, stroke_width=stroke, stroke_fill=GROUND)
        x += d.textlength(ch, font=f) + f.size * tracking
    return int(x - xy[0])


def _vignette(img: Image.Image, strength: float = 0.55) -> Image.Image:
    """Darken the corners a little: the type sits on a gradient and the eye should go to the object."""
    W, H = img.size
    key = (W, H, strength)
    if key not in _VIGNETTE:                             # the mask depends on the size only: build it once
        yy, xx = np.mgrid[0:H, 0:W]
        r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
        _VIGNETTE[key] = (1.0 - np.clip((r - 0.55) / 0.75, 0, 1) * strength)[..., None]
    arr = np.asarray(img, float)
    return Image.fromarray((arr * _VIGNETTE[key]).astype(np.uint8), "RGB")


_VIGNETTE: dict[tuple[int, int, float], np.ndarray] = {}


def _brand(img: Image.Image) -> Image.Image:
    """The house mark, bottom right, on every frame: the cut is published as CHORDIQ | PINNeAPPle | VeriPhysics."""
    d = ImageDraw.Draw(img)
    W, H = img.size
    f = font(max(14, int(H * 0.019)))
    text = "CHORDIQ   |   PINNeAPPle   |   VeriPhysics"
    w = d.textlength(text, font=f)
    d.text((W - int(W * 0.035) - w, H - int(H * 0.052)), text, font=f, fill=brand.rgb(brand.DIM))
    return img


_INSET_CACHE: dict[tuple[str, tuple[int, int]], tuple[Image.Image, float]] = {}


def _inset_cached(path: str, size: tuple[int, int]) -> tuple[Image.Image, float]:
    """``_inset`` keyed by file and frame size: a figure scene holds its frame, so the blur is paid once, not 500 times."""
    key = (path, size)
    if key not in _INSET_CACHE:
        _INSET_CACHE[key] = _inset(Image.open(path).convert("RGBA"), size)
    return _INSET_CACHE[key]


_BASE_CACHE: dict[str, Image.Image] = {}


def _base(path: str) -> Image.Image:
    """The still, decoded once: a scene holds the same file for hundreds of frames."""
    if path not in _BASE_CACHE:
        _BASE_CACHE[path] = Image.open(path).convert("RGB")
    return _BASE_CACHE[path]


def frame(sc: Scene, size: tuple[int, int], t: float) -> Image.Image:
    """Render one frame of a scene at time ``t`` in [0, 1] (the zoom makes the still move)."""
    W, H = size
    inset_bottom = 0.0
    if sc.background and os.path.exists(sc.background):
        if sc.inset:
            # a figure is scaled whole, not cropped by the zoom: its last row is a check, not a margin
            panel, inset_bottom = _inset_cached(sc.background, size)
            img = panel.copy()
        else:
            z = sc.zoom[0] + (sc.zoom[1] - sc.zoom[0]) * t
            img = _fit(_base(sc.background), size, z, (0.5, 0.45))
            if H > W:                               # 9:16: the picture keeps more, the ground starts lower
                img = _scrim_low(img, 0.46, 0.68)
            elif H == W:                            # 1:1
                img = _scrim_low(img, 0.34, 0.56)
            else:
                img = _scrim(img, "left" if sc.align == "left" else "right")
        img = _vignette(img)
    else:
        img = _gradient(size)
    d = ImageDraw.Draw(img)
    u = min(W, H)                                       # the type unit: the short side, so a 9:16 frame does not
    pad = int(W * 0.055)                                # get type sized for a cinema screen
    # below the picture band on 9:16, mid-frame on 16:9 and 1:1; a stacked figure that is shorter than its box would
    # otherwise leave a hole between the picture and the sentence, so the type follows the picture down
    y = int(H * (inset_bottom + 0.45 * max(0.0, 0.88 - inset_bottom) if (sc.inset and H >= W and inset_bottom)
                 else (0.70 if H > W else 0.58)))
    halo = max(1, int(u * 0.0022))                      # a dark halo: the type must read over a streamline too
    if sc.kicker:
        # the figure keeps the right of the frame: on a wide panel scene the kicker gets the column up to the panel's
        # edge and no further, or its last words end up underneath the plot
        limit = int(W * (0.435 - 0.055 - 0.022)) if (sc.inset and W >= 1.5 * H) else int(W * 0.46)
        text, f_kick = _fit_tracked(d, sc.kicker.upper(), int(u * 0.024), 0.22, limit)
        d.rectangle((pad, y - int(u * 0.118), pad + int(W * 0.045), y - int(u * 0.112)), fill=BLUE)
        _tracked(d, (pad, y - int(u * 0.098)), text, f_kick, MUTED, 0.22, halo)
    # the type gets the left column and the figure the right one; on a panel scene a smaller title keeps the two from
    # meeting in the middle, which is what happened at the full size with the check matrix
    title_u = 0.058 if sc.inset else 0.072
    f_title = font(int(u * title_u), 800)
    for line in sc.text:
        d.text((pad, y), line, font=f_title, fill=sc.tint, stroke_width=halo, stroke_fill=GROUND)
        y += int(u * (title_u + 0.020))
    if sc.sub:
        d.text((pad, y + int(u * 0.030)), sc.sub, font=font(int(u * 0.028), 500), fill=MUTED, stroke_width=halo,
               stroke_fill=GROUND)
    return _brand(img)


def compose(frames: list[Image.Image], path: str, fps: int, silent: bool = True, size: tuple[int, int] = (1920, 1080),
            seconds: float | None = None) -> str:
    """Encode frames with ffmpeg; the sound bed is synthesised when ``silent`` is false."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = tempfile.mkdtemp()
    for i, f in enumerate(frames):
        f.save(os.path.join(tmp, f"{i:05d}.png"))
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(tmp, "%05d.png")]
    if not silent:
        wav = os.path.join(tmp, "bed.wav")
        _bed(wav, len(frames) / fps)
        cmd += ["-i", wav, "-c:a", "aac", "-b:a", "160k", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", path]
    subprocess.run(cmd, check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return path


def _bed(path: str, seconds: float) -> None:
    """A slow four-chord ambient bed, synthesised here: no licence, no network."""
    sr = 44100
    n = int(sr * max(seconds, 1.0))
    t = np.arange(n) / sr
    chords = [(110.0, 164.81, 220.0), (98.0, 146.83, 196.0), (123.47, 185.0, 246.94), (110.0, 164.81, 246.94)]
    out = np.zeros(n)
    for i, ch in enumerate(chords):
        a, b = int(i * n / len(chords)), int((i + 1) * n / len(chords))
        seg = np.zeros(b - a)
        for f0 in ch:
            for h, amp in ((1, 0.5), (2, 0.22), (3, 0.1)):
                seg += amp * np.sin(2 * np.pi * f0 * h * t[a:b] + h)
        env = np.sin(np.linspace(0, np.pi, b - a)) ** 1.5
        out[a:b] += seg * env
    out = out / max(np.max(np.abs(out)), 1e-9) * 0.18
    out *= np.minimum(1.0, np.minimum(t / 1.5, (seconds - t) / 1.5).clip(0, 1))
    with wave.open(path, "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((out * 32767).astype("<i2").tobytes())


# ── the cuts ────────────────────────────────────────────────────────────────────────────────────────────
def long_cut(results: str) -> list[Scene]:
    """The 60-90 s cut, from the files stage 5 wrote."""
    stills = os.path.join(results, "stills")
    fig = os.path.join(results, "figures")
    scen = _load(os.path.join(results, "scenarios.json"))
    a, b = scen.get("A", {}), scen.get("B", {})
    cd_a, cd_b = a.get("scalars", {}).get("CD"), b.get("scalars", {}).get("CD")
    ref_cd = a.get("reference_scalars", {}).get("CD") if a.get("reference_scalars") else None
    return [
        Scene(5.0, ["AI can simulate physics."], background=os.path.join(stills, "reference_cp.png"),
              kicker="Ahmed body · OpenFOAM RANS", zoom=(1.0, 1.03)),
        # no kicker on the two streamline scenes: the lines cross the eyebrow exactly where the eye needs the words,
        # and no scrim light enough to keep the flow readable is dark enough to hide a white streamline
        Scene(9.0, ["But can you trust", "its predictions?"],
              background=os.path.join(stills, "reference_flow.png"), zoom=(1.0, 1.04)),
        Scene(9.0, ["Two AI-generated", "simulations.", "Both look convincing."],
              # the panel already names A and B above each strip: the eyebrow adds what those labels do not say
              kicker="same geometry · same inflow · same camera",
              background=os.path.join(fig, "comparison_AB_flow.png"), zoom=(1.0, 1.06), inset=True),
        Scene(17.0, ["VeriPhysics evaluates", "the evidence behind", "the prediction."],
              kicker="eight checks · one decision",
              background=os.path.join(fig, "checks_matrix_film.png"), zoom=(1.0, 1.08), inset=True),
        Scene(10.0, ["Looking right", "doesn't mean", "being right."],
              sub=f"CD {cd_a:.3f} against {ref_cd:.3f} (supported) · CD {cd_b:.3f} (contradicted)"
              if cd_a and cd_b and ref_cd else "",
              background=os.path.join(stills, "B_error.png"), tint=brand.rgb(brand.AMBER_BRIGHT), zoom=(1.0, 1.04)),
        Scene(13.0, ["Knowing when", "not to trust AI", "matters."],
              sub="Model C: one measured design nearby, the rule asks for two",
              background=os.path.join(fig, "domain_film.png"), tint=brand.rgb(brand.AMBER), zoom=(1.0, 1.06), inset=True),
        Scene(10.0, ["Don't just accelerate physics.", "Make it trustworthy."],
              sub="chordiq.net · pinneapple.org",
              background=os.path.join(stills, "A_flow.png"), tint=INK, zoom=(1.04, 1.0)),
    ]


def short_cut(results: str) -> list[Scene]:
    """The feed cut: the question, the two answers, the verdict -- nothing the long one does not also say."""
    fig = os.path.join(results, "figures")
    stills = os.path.join(results, "stills")
    scen = _load(os.path.join(results, "scenarios.json"))
    return [
        Scene(4.0, ["Both look right."], kicker="two AI predictions · one design",
              background=os.path.join(fig, "comparison_AB_flow.png"), zoom=(1.0, 1.05), inset=True),
        Scene(5.5, ["Which one", "would you trust?"], background=os.path.join(fig, "checks_matrix_film.png"),
              inset=True, zoom=(1.0, 1.06)),
        Scene(5.5, ["A — approved.", "B — rejected."], tint=INK,
              sub=_reason(scen.get("B", {}).get("reason", "")), background=os.path.join(stills, "B_error.png")),
        Scene(5.0, ["Make it trustworthy."], sub="chordiq.net · pinneapple.org",
              background=os.path.join(stills, "A_flow.png")),
    ]


def _load(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def render(cut: list[Scene], out: str, *, size: tuple[int, int] = (1920, 1080), fps: int = 30,
           silent: bool = False) -> str:
    """Encode the cut, streaming each frame to ffmpeg as it is drawn.

    Building the whole cut in memory and writing it as PNGs first is what a 79-second 1080p cut cannot afford: the
    frames alone are tens of gigabytes and the machine spends the render swapping. Frames go down a pipe instead, so
    the cut costs one frame of memory whatever its length.
    """
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    total = sum(max(1, int(round(sc.seconds * fps))) for sc in cut)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-"]
    wav = None
    if not silent:
        fd, wav = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        _bed(wav, total / fps)
        cmd += ["-i", wav, "-c:a", "aac", "-b:a", "160k", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    blend = max(4, int(round(0.30 * fps)))              # a third of a second: a cut, not a dissolve
    hold = None
    try:
        for sc in cut:
            n = max(1, int(round(sc.seconds * fps)))
            last = None
            for i in range(n):
                img = frame(sc, size, i / max(n - 1, 1))
                if hold is not None and i < blend:
                    img = Image.blend(hold, img, i / blend)
                proc.stdin.write(img.tobytes())
                last = img
            hold = last
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {out}")
    finally:
        if proc.poll() is None:
            proc.kill()
        if wav and os.path.exists(wav):
            os.remove(wav)
    return out


def thumbnail(results: str, out: str, size: tuple[int, int] = (1920, 1080)) -> str:
    """The cover frame: the verdict on the picture of the failure it is about."""
    still = os.path.join(results, "stills", "B_error.png")
    img = _fit(Image.open(still).convert("RGB"), size, 1.0, (0.5, 0.45)) if os.path.exists(still) else _gradient(size)
    img = _scrim(img, "left", 0.88)
    img = _vignette(img, 0.35)
    d = ImageDraw.Draw(img)
    W, H = size
    d.rectangle((int(W * 0.05), int(H * 0.30), int(W * 0.05) + int(W * 0.045), int(H * 0.30) + max(3, H // 260)),
                fill=BLUE)
    _tracked(d, (int(W * 0.05), int(H * 0.33)), "VERIPHYSICS · AHMED BODY", font(int(H * 0.022)), MUTED, 0.22)
    d.text((int(W * 0.05), int(H * 0.42)), "Looking right", font=font(int(H * 0.095), 800), fill=INK)
    d.text((int(W * 0.05), int(H * 0.53)), "doesn't mean being right.", font=font(int(H * 0.095), 800),
           fill=(232, 132, 90))
    d.text((int(W * 0.05), int(H * 0.70)), "two AI predictions · one design · one approved, one rejected",
           font=font(int(H * 0.030), 500), fill=MUTED)
    _brand(img)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    img.save(out)
    return out
