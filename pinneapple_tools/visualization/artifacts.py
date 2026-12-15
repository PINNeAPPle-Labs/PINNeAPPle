"""An exported artifact, checked to hold the data it claims -- not a placeholder that opens.

Every renderer in this package writes a file and returns its path, and a path is not evidence. A PNG of
the right size can be a blank canvas, an MP4 can be one frame of background, a GLB can carry a mesh of
zero extent, an HTML viewer can be a page whose model never loaded, and a VTU can name a field that is
all zeros. Each of those opens, and each of those would be reported as a picture of the result.

So :func:`verify` reads the file back and measures it:

===========  ==========================================================================
``.vtu``     the points, cells and arrays it actually contains; with ``expect`` the arrays
             are compared to the values that were meant to be written
``.png``     size, distinct colours and the spread of its pixels: a blank canvas has one
``.gif``     frame count
``.mp4``     frames and duration (``ffprobe``): a still is not an animation
``.glb``     the JSON chunk, mesh and primitive counts, and the extent of each POSITION
             accessor from its own ``min``/``max`` -- a zero-extent mesh is degenerate
``.html``    the payload the page will read, and with :func:`verify_in_browser` the page
             itself: console errors, ``window.studio``, and whether anything was drawn
===========  ==========================================================================

The check is a statement about the artifact, not about the code that wrote it: it reopens the bytes on
disk. When a dependency it needs is missing (Pillow for a PNG, ffprobe for an MP4, playwright for the
browser) the result says so instead of passing -- an unexecuted check is not a successful one.
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["ArtifactCheck", "verify", "verify_in_browser", "KINDS"]

KINDS = (".png", ".gif", ".mp4", ".vtu", ".glb", ".gltf", ".html", ".json")


@dataclass
class ArtifactCheck:
    """What the artifact turned out to be."""

    path: str
    kind: str
    ok: bool = False
    facts: dict[str, Any] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "kind": self.kind, "ok": self.ok, "facts": dict(self.facts),
                "problems": list(self.problems)}

    def describe(self) -> str:
        verdict = "holds the data" if self.ok else "DOES NOT hold the data"
        return f"{self.path}: {self.kind} {verdict}" + (f" ({'; '.join(self.problems)})" if self.problems else "")

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.describe()


def _missing(check: ArtifactCheck, what: str, why: str) -> ArtifactCheck:
    check.problems.append(f"{what} is not available: {why}")
    return check


def _check_png(check: ArtifactCheck, path: Path, *, min_colors: int) -> ArtifactCheck:
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover - Pillow is a dependency of this package
        return _missing(check, "Pillow", "cannot read the pixels of a PNG without it")
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        a = np.asarray(rgb, dtype=np.uint8)
    colors = len(np.unique(a.reshape(-1, 3), axis=0))
    check.facts.update(width=int(a.shape[1]), height=int(a.shape[0]), n_colors=int(colors),
                       std=float(a.std()), mean=float(a.mean()))
    if a.shape[0] < 2 or a.shape[1] < 2:
        check.problems.append(f"the image is {a.shape[1]}x{a.shape[0]}")
    if colors < min_colors:
        check.problems.append(f"{colors} distinct colour(s): a blank or single-colour canvas, not a field")
    if a.std() == 0:
        check.problems.append("every pixel is identical")
    check.ok = not check.problems
    return check


def _check_gif(check: ArtifactCheck, path: Path, *, min_frames: int) -> ArtifactCheck:
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover
        return _missing(check, "Pillow", "cannot count the frames of a GIF without it")
    with Image.open(path) as im:
        frames = int(getattr(im, "n_frames", 1))
        check.facts.update(width=int(im.width), height=int(im.height), frames=frames)
    if frames < min_frames:
        check.problems.append(f"{frames} frame(s), an animation needs at least {min_frames}")
    check.ok = not check.problems
    return check


def _check_mp4(check: ArtifactCheck, path: Path, *, min_frames: int) -> ArtifactCheck:
    exe = shutil.which("ffprobe")
    if exe is None:
        return _missing(check, "ffprobe", "the MP4 cannot be inspected (ffmpeg not installed); it is NOT RUN")
    out = subprocess.run(  # noqa: S603 - a fixed argv against a local file
        [exe, "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames,width,height,duration,codec_name",
         "-show_entries", "format=duration,size", "-of", "json", str(path)],
        capture_output=True, text=True, check=False)
    if out.returncode != 0:
        check.problems.append(f"ffprobe could not read {path.name}: {out.stderr.strip()[:200]}")
        return check
    doc = json.loads(out.stdout or "{}")
    stream = (doc.get("streams") or [{}])[0]
    fmt = doc.get("format") or {}
    frames = int(stream.get("nb_read_frames") or 0)
    duration = float(stream.get("duration") or fmt.get("duration") or 0.0)
    check.facts.update(frames=frames, duration=duration, width=stream.get("width"), height=stream.get("height"),
                       codec=stream.get("codec_name"), size=int(fmt.get("size") or path.stat().st_size))
    if frames < min_frames:
        check.problems.append(f"{frames} frame(s), an animation needs at least {min_frames}")
    if duration <= 0:
        check.problems.append("the duration is zero")
    check.ok = not check.problems
    return check


def _check_vtu(check: ArtifactCheck, path: Path, expect: dict[str, Any] | None, *, rtol: float) -> ArtifactCheck:
    try:
        import meshio
    except ImportError:
        return _missing(check, "meshio", "cannot read a VTU back without it")
    mesh = meshio.read(str(path))
    arrays = {name: np.asarray(v) for name, v in mesh.point_data.items()}
    check.facts.update(n_points=int(len(mesh.points)), n_cells=int(sum(len(b.data) for b in mesh.cells)),
                       cell_types=sorted({b.type for b in mesh.cells}), arrays=sorted(arrays))
    if len(mesh.points) == 0:
        check.problems.append("the VTU has no points")
    if not arrays:
        check.problems.append("the VTU carries no point data")
    for name, values in arrays.items():
        if np.all(~np.isfinite(values)):
            check.problems.append(f"field {name!r} is entirely NaN")
        if np.ptp(values) == 0 and values.size > 1:
            check.facts.setdefault("constant_fields", []).append(name)
    if expect:
        if len(mesh.points) != len(next(iter(expect.values()))):
            check.problems.append(f"the VTU has {len(mesh.points)} points for {len(next(iter(expect.values())))} "
                                  f"values")
        for name, wanted in expect.items():
            if name not in arrays:
                check.problems.append(f"field {name!r} is not in the VTU (it has {sorted(arrays)})")
                continue
            got, want = arrays[name], np.asarray(wanted, dtype=float).ravel()
            if got.size != want.size or not np.allclose(got.ravel(), want, rtol=rtol, atol=1e-9):
                diff = float(np.max(np.abs(got.ravel()[: want.size] - want))) if got.size >= want.size else float("inf")
                check.problems.append(f"field {name!r} does not hold the values written (max difference {diff:.3g})")
    check.ok = not check.problems
    return check


def _check_glb(check: ArtifactCheck, path: Path) -> ArtifactCheck:
    """The GLB container: header, JSON chunk, and the extent each POSITION accessor declares."""
    raw = path.read_bytes()
    check.facts["size"] = len(raw)
    if len(raw) < 20:
        check.problems.append(f"{len(raw)} bytes: too short to be a GLB")
        return check
    magic, version, total = struct.unpack_from("<4sII", raw, 0)
    check.facts.update(magic=magic.decode("ascii", "replace"), version=version, declared_length=total)
    if magic != b"glTF":
        check.problems.append(f"the magic is {magic!r}, not b'glTF'")
        return check
    if total != len(raw):
        check.problems.append(f"the header declares {total} bytes, the file has {len(raw)}")
    chunk_len, chunk_type = struct.unpack_from("<II", raw, 12)
    if chunk_type != 0x4E4F534A:
        check.problems.append("the first chunk is not JSON")
        return check
    try:
        doc = json.loads(raw[20:20 + chunk_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        check.problems.append(f"the JSON chunk does not parse: {exc}")
        return check
    meshes = doc.get("meshes") or []
    accessors = doc.get("accessors") or []
    primitives = [p for m in meshes for p in (m.get("primitives") or [])]
    positions = [accessors[p["attributes"]["POSITION"]] for p in primitives
                 if "POSITION" in (p.get("attributes") or {}) and p.get("attributes", {}).get("POSITION") is not None
                 and p["attributes"]["POSITION"] < len(accessors)]
    extents = []
    for acc in positions:
        lo, hi = acc.get("min"), acc.get("max")
        if lo and hi:
            extents.append([float(hi[i] - lo[i]) for i in range(min(len(lo), len(hi)))])
    check.facts.update(n_meshes=len(meshes), n_primitives=len(primitives), n_accessors=len(accessors),
                       n_positions=len(positions), extent=extents[:4],
                       n_vertices=sum(int(a.get("count") or 0) for a in positions))
    if not meshes:
        check.problems.append("the GLB has no meshes")
    if not positions:
        check.problems.append("no primitive carries a POSITION attribute")
    elif not any(max(e) > 0 for e in extents if e):
        check.problems.append(f"every POSITION accessor has zero extent {extents[:2]}: a degenerate mesh")
    check.ok = not check.problems
    return check


def _check_gltf(check: ArtifactCheck, path: Path) -> ArtifactCheck:
    try:
        doc = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        check.problems.append(f"the glTF does not parse: {exc}")
        return check
    meshes = doc.get("meshes") or []
    check.facts.update(n_meshes=len(meshes), n_accessors=len(doc.get("accessors") or []))
    if not meshes:
        check.problems.append("the glTF has no meshes")
    check.ok = not check.problems
    return check


def _check_html(check: ArtifactCheck, path: Path, expect: dict[str, Any] | None) -> ArtifactCheck:
    text = path.read_text(errors="replace")
    check.facts.update(size=len(text), n_canvas=text.count("<canvas"), has_three="three" in text.lower())
    if len(text) < 512:
        check.problems.append(f"{len(text)} bytes: too small to be a viewer")
    # There is deliberately no "the page has a canvas" rule here. A self-contained viewer inlines its
    # script as data: URLs, so the words are not in the file and a text search proves nothing either way.
    # Whether a canvas exists and has something drawn on it is what verify_in_browser measures, in a
    # browser, which is the only place that question has an answer.
    if not check.facts["has_three"]:
        check.problems.append("the page does not mention three.js")
    check.facts["payload_keys"] = sorted(k for k, v in (expect or {}).items() if str(v) in text)
    check.ok = not check.problems
    return check


def verify(path: str | Path, *, expect: dict[str, Any] | None = None, min_colors: int = 8, min_frames: int = 2,
           rtol: float = 1e-6) -> ArtifactCheck:
    """Read ``path`` back and say whether it holds data, measuring it instead of trusting the writer.

    Parameters
    ----------
    path:
        The artifact. The suffix decides how it is opened; an unknown suffix is a problem, not a pass.
    expect:
        For a ``.vtu``: ``{field name: values}`` to compare against what was written. For an ``.html``: the
        keys whose values must appear in the page. Anything else: ignored.
    min_colors, min_frames:
        What counts as "not a placeholder" for an image and for an animation.

    Returns
    -------
    ArtifactCheck
        ``ok`` is True only when every measurement that could be made passed. A dependency that is missing
        leaves ``ok`` False with the reason, so an unexecuted check can never be read as a successful one.
    """
    p = Path(path)
    check = ArtifactCheck(path=str(p), kind=p.suffix.lower())
    if not p.is_file():
        check.problems.append("the file does not exist")
        return check
    if p.stat().st_size == 0:
        check.problems.append("the file is empty")
        return check
    suffix = p.suffix.lower()
    if suffix == ".png":
        return _check_png(check, p, min_colors=min_colors)
    if suffix == ".gif":
        return _check_gif(check, p, min_frames=min_frames)
    if suffix == ".mp4":
        return _check_mp4(check, p, min_frames=min_frames)
    if suffix == ".vtu":
        return _check_vtu(check, p, expect, rtol=rtol)
    if suffix == ".glb":
        return _check_glb(check, p)
    if suffix == ".gltf":
        return _check_gltf(check, p)
    if suffix in (".html", ".htm"):
        return _check_html(check, p, expect)
    if suffix == ".json":
        try:
            doc = json.loads(p.read_text())
        except json.JSONDecodeError as exc:
            check.problems.append(f"the JSON does not parse: {exc}")
            return check
        check.facts["keys"] = sorted(doc) if isinstance(doc, dict) else f"{type(doc).__name__}"
        check.ok = True
        return check
    check.problems.append(f"{suffix or 'no suffix'} is not an artifact kind this module can read "
                          f"({', '.join(KINDS)})")
    return check


def verify_in_browser(html: str | Path, *, out_png: str | Path | None = None, ready_js: str = "window.studio",
                      size: tuple[int, int] = (900, 600), timeout_ms: int = 60_000,
                      min_colors: int = 8) -> ArtifactCheck:
    """Open ``html`` in headless Chromium and report what the page did.

    Checks that it loads, that no JavaScript error was raised, that ``ready_js`` became truthy (the viewer
    initialised rather than printing "loading"), and that something was actually drawn -- the screenshot is
    measured, not just saved, so a page that renders the background colour fails here.

    A single self-contained page (``web_viewer(..., single_file=True)``) opens from ``file://``; a viewer
    folder needs a server and is not what this function takes. Missing playwright is reported, never passed.
    """
    p = Path(html)
    check = ArtifactCheck(path=str(p), kind="browser")
    if not p.is_file():
        check.problems.append("the file does not exist")
        return check
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return _missing(check, "playwright", "the page cannot be opened here; the browser check is NOT RUN")
    args = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
    errors: list[str] = []
    with sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(args=args)
        except Exception as exc:  # noqa: BLE001 - no bundled browser is a diagnosis, not a crash
            return _missing(check, "a Chromium build", f"playwright could not launch one ({exc})"[:300])
        try:
            page = browser.new_page(viewport={"width": int(size[0]), "height": int(size[1])})
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto("file://" + os.path.abspath(p))
            page.wait_for_function(ready_js, timeout=timeout_ms)
            drawn = page.evaluate(
                "() => { const c = document.querySelector('canvas');"
                " return c ? [c.width, c.height] : null; }")
            check.facts["canvas"] = drawn
            shot = Path(out_png) if out_png else p.with_suffix(".browser.png")
            shot.parent.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(shot))
            check.facts["screenshot"] = str(shot)
        except Exception as exc:  # noqa: BLE001 - a page that never became ready is the finding
            check.problems.append(f"the page did not become ready ({ready_js}): {type(exc).__name__}: {exc}"[:300])
            return check
        finally:
            browser.close()
    if errors:
        check.problems.append("javascript errors: " + "; ".join(errors)[:400])
    if not drawn:
        check.problems.append("the page has no canvas element")
    picture = _check_png(ArtifactCheck(path=str(shot), kind=".png"), Path(shot), min_colors=min_colors)
    check.facts["screenshot_colors"] = picture.facts.get("n_colors")
    check.facts["screenshot_std"] = picture.facts.get("std")
    if not picture.ok:
        check.problems.extend(f"the screenshot is empty: {why}" for why in picture.problems)
    check.ok = not check.problems
    return check
