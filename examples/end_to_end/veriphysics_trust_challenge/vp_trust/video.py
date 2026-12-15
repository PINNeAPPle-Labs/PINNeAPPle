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

INK, MUTED = (230, 237, 243), (139, 148, 158)
BLUE, RUST, AMBER, GREEN = (0, 129, 190), (162, 58, 0), (210, 153, 34), (46, 160, 67)
GROUND = (10, 13, 17)

FONTS = ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")


def font(size: int) -> ImageFont.FreeTypeFont:
    for p in FONTS:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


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


def _scrim(img: Image.Image, side: str = "left", strength: float = 0.82) -> Image.Image:
    """A dark gradient over one side, so the type has a ground to sit on."""
    W, H = img.size
    x = np.linspace(0, 1, W)[None, :].repeat(H, 0)
    a = np.clip((1 - x / 0.72) if side == "left" else (x - 0.28) / 0.72, 0, 1) ** 1.2 * strength
    arr = np.asarray(img, float)
    dark = np.array(GROUND, float)[None, None, :]
    out = arr * (1 - a[..., None]) + dark * a[..., None]
    return Image.fromarray(out.astype(np.uint8), "RGB")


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


def _inset(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Put a dense figure on one side as a clean inset instead of using it as wallpaper.

    A plot full of numbers is not a photograph: laid edge to edge under type, the numbers of the figure and the words
    of the sentence land on top of each other. The figure keeps the right (or left) of the frame at full contrast and
    the type gets a quiet ground that still carries a ghost of it.
    """
    from PIL import ImageFilter

    W, H = size
    ground = Image.eval(img.filter(ImageFilter.GaussianBlur(W * 0.012)), lambda v: int(v * 0.16))
    d = ImageDraw.Draw(ground)
    x0, x1 = int(W * 0.50), int(W * 0.985)
    y0, y1 = int(H * 0.10), int(H * 0.90)
    box_w, box_h = x1 - x0, y1 - y0
    scale = min(box_w / img.width, box_h / img.height)
    panel_img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.LANCZOS)
    px = x0 + (box_w - panel_img.width) // 2
    py = y0 + (box_h - panel_img.height) // 2
    ground.paste(panel_img, (px, py))
    d.rectangle((px - 2, py - 2, px + panel_img.width + 1, py + panel_img.height + 1), outline=(38, 48, 64), width=2)
    return ground


def frame(sc: Scene, size: tuple[int, int], t: float) -> Image.Image:
    """Render one frame of a scene at time ``t`` in [0, 1] (the zoom makes the still move)."""
    W, H = size
    if sc.background and os.path.exists(sc.background):
        base = Image.open(sc.background).convert("RGB")
        z = sc.zoom[0] + (sc.zoom[1] - sc.zoom[0]) * t
        img = _fit(base, size, z, (0.5, 0.45))
        side = "left" if sc.align == "left" else "right"
        dense = os.path.basename(os.path.dirname(sc.background)) in ("figures",)
        if dense:
            img = _inset(img, size)          # the type is set on the left, so the figure keeps the right
        else:
            img = _scrim(img, side)
    else:
        img = _gradient(size)
    d = ImageDraw.Draw(img)
    pad = int(W * 0.055)
    y = int(H * 0.58)
    if sc.kicker:
        d.text((pad, y - int(H * 0.085)), sc.kicker.upper(), font=font(int(H * 0.026)), fill=MUTED)
    for line in sc.text:
        d.text((pad, y), line, font=font(int(H * 0.062)), fill=sc.tint)
        y += int(H * 0.082)
    if sc.sub:
        d.text((pad, y + int(H * 0.012)), sc.sub, font=font(int(H * 0.028)), fill=MUTED)
    return img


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
    a, b, c = scen.get("A", {}), scen.get("B", {}), scen.get("C", {})
    cd_a, cd_b = a.get("scalars", {}).get("CD"), b.get("scalars", {}).get("CD")
    ref_cd = a.get("reference_scalars", {}).get("CD") if a.get("reference_scalars") else None
    return [
        Scene(5.0, ["AI can simulate physics."], background=os.path.join(stills, "reference_cp.png"),
              kicker="Ahmed body · steady RANS · OpenFOAM", zoom=(1.0, 1.06)),
        Scene(10.0, ["But can you trust", "its predictions?"], sub="Speed, pressure, vorticity — all from the same solve",
              background=os.path.join(fig, "speed_midplane.png"), zoom=(1.02, 1.10)),
        Scene(10.0, ["Two AI-generated", "simulations.", "Both look convincing."],
              sub="Model A and model B answer the same design",
              background=os.path.join(fig, "comparison_AB_flow.png"), zoom=(1.0, 1.07)),
        Scene(20.0, ["VeriPhysics evaluates", "the evidence behind", "the prediction."],
              sub="conservation · momentum · bounds · reference agreement · validated domain",
              background=os.path.join(fig, "checks_heatmap.png"), zoom=(1.0, 1.10), align="right"),
        Scene(10.0, ["Looking right", "doesn't mean", "being right."],
              sub=f"CD {cd_a:.3f} against {ref_cd:.3f} (supported) · CD {cd_b:.3f} (contradicted)"
              if cd_a and cd_b and ref_cd else "",
              background=os.path.join(stills, "B_error.png"), tint=(232, 132, 90), zoom=(1.0, 1.08)),
        Scene(14.0, ["Knowing when", "not to trust AI", "matters."],
              sub=f"Model C: {c.get('reason', 'no evidence for this design')}",
              background=os.path.join(fig, "domain_map.png"), tint=(230, 190, 110), zoom=(1.0, 1.08)),
        Scene(10.0, ["Don't just accelerate physics.", "Make it trustworthy."],
              sub="CHORDIQ · PINNeAPPle · VeriPhysics — chordiq.net · pinneapple.org",
              background=os.path.join(stills, "A_flow.png"), tint=INK, zoom=(1.06, 1.0)),
    ]


def short_cut(results: str) -> list[Scene]:
    fig = os.path.join(results, "figures")
    stills = os.path.join(results, "stills")
    scen = _load(os.path.join(results, "scenarios.json"))
    return [
        Scene(4.0, ["Both look right."], sub="two AI predictions, one design",
              background=os.path.join(fig, "comparison_AB.png")),
        Scene(6.0, ["Which one", "would you trust?"], background=os.path.join(fig, "checks_heatmap.png"),
              align="right"),
        Scene(5.0, ["MODEL A — APPROVED", "MODEL B — REJECTED"], tint=INK,
              sub=scen.get("B", {}).get("reason", ""), background=os.path.join(stills, "B_error.png")),
        Scene(5.0, ["Make it trustworthy."], sub="CHORDIQ · PINNeAPPle · VeriPhysics",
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
    try:
        for sc in cut:
            n = max(1, int(round(sc.seconds * fps)))
            for i in range(n):
                proc.stdin.write(frame(sc, size, i / max(n - 1, 1)).tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {out}")
    finally:
        if proc.poll() is None:
            proc.kill()
        if wav and os.path.exists(wav):
            os.remove(wav)
    return out


def thumbnail(results: str, out: str, size: tuple[int, int] = (1280, 720)) -> str:
    still = os.path.join(results, "stills", "B_error.png")
    img = _fit(Image.open(still).convert("RGB"), size, 1.0, (0.5, 0.45)) if os.path.exists(still) else _gradient(size)
    img = _scrim(img, "left", 0.9)
    d = ImageDraw.Draw(img)
    d.text((int(size[0] * 0.05), int(size[1] * 0.42)), "Looking right", font=font(int(size[1] * 0.09)), fill=INK)
    d.text((int(size[0] * 0.05), int(size[1] * 0.53)), "doesn't mean being right.",
           font=font(int(size[1] * 0.09)), fill=(232, 132, 90))
    d.text((int(size[0] * 0.05), int(size[1] * 0.68)), "VeriPhysics — Ahmed body · 3 models · 1 decision",
           font=font(int(size[1] * 0.033)), fill=MUTED)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    img.save(out)
    return out
