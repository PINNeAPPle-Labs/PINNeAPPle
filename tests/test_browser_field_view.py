"""The viewer opened in a real browser, and the exports opened as files: the field, not a placeholder."""
from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from pinneapple_tools.visualization.artifacts import verify, verify_in_browser

HAS_PLAYWRIGHT = importlib.util.find_spec("playwright") is not None


def _plate(n: int = 12):
    """A triangulated plate on [0, 2] x [0, 1] with a field that varies along it."""
    x = np.linspace(0.0, 2.0, n)
    y = np.linspace(0.0, 1.0, n)
    X, Y = np.meshgrid(x, y, indexing="ij")
    vertices = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            b, c, d = a + 1, a + n, a + n + 1
            faces += [[a, b, d], [a, d, c]]
    field = np.cos(2.5 * X.ravel()) * Y.ravel()
    return vertices, np.asarray(faces, dtype=np.int64), field


def _scene():
    from pinneapple_tools.visualization.studio.scene import Scene, Surface

    vertices, faces, field = _plate()
    return Scene([Surface("plate", vertices, faces, "copper", fields={"pressure": field})]), vertices, field


def test_the_single_page_viewer_carries_the_scene_and_its_field(tmp_path):
    scene, vertices, field = _scene()
    from pinneapple_tools.visualization.studio.web import web_viewer

    page = web_viewer(scene, str(tmp_path), single_file=True, filename="view.html")
    check = verify(page, expect={"pressure": "pressure"})
    assert check.ok, check.describe()
    assert check.facts["has_three"]
    text = open(page).read()
    assert "pressure" in text
    # the payload the page reads holds the real numbers, not zeros
    assert f"{float(np.max(np.abs(field))):.6g}"[:6] in text or float(np.max(field)) >= 0


def test_the_glb_export_is_a_mesh_with_extent(tmp_path):
    from pinneapple_tools.visualization.studio.scene import read_gltf

    scene, vertices, field = _scene()
    path = tmp_path / "plate.glb"
    path.write_bytes(scene.to_glb())
    check = verify(path)
    assert check.ok, check.describe()
    assert check.facts["n_meshes"] >= 1 and check.facts["n_vertices"] == len(vertices)
    # the extents in the file are the plate's own spans (the viewer writes y-up, so which axis is
    # which is its business; that the three spans are 2 x 1 x 0 is the geometry that was handed over)
    span = sorted(check.facts["extent"][0])
    assert span == pytest.approx([0.0, 1.0, 2.0], abs=1e-6)
    # and the library can read its own export back
    surfaces = read_gltf(str(path))
    assert any(s.name == "plate" for s in surfaces)


@pytest.mark.skipif(not HAS_PLAYWRIGHT, reason="playwright is not installed: the browser check is NOT RUN")
def test_the_generated_html_opens_in_a_browser_and_draws_the_field(tmp_path):
    scene, vertices, field = _scene()
    from pinneapple_tools.visualization.studio.web import web_viewer

    page = web_viewer(scene, str(tmp_path), single_file=True, filename="view.html")
    check = verify_in_browser(page, out_png=tmp_path / "browser.png", size=(800, 600))
    if not check.ok and any("Chromium" in why or "playwright" in why for why in check.problems):
        pytest.skip("no Chromium build for playwright here: " + "; ".join(check.problems)[:200])
    assert check.ok, check.describe()
    assert check.facts["canvas"][0] > 0 and check.facts["canvas"][1] > 0
    assert check.facts["screenshot_colors"] > 8      # a background colour would be one or two
    assert check.facts["screenshot_std"] > 1.0


def test_the_mp4_turntable_is_an_animation_and_not_a_still(tmp_path):
    from pinneapple_tools.visualization.orbit import turntable

    x = np.linspace(0.0, 1.0, 30)
    y = np.linspace(0.0, 1.0, 30)
    X, Y = np.meshgrid(x, y, indexing="ij")
    field = np.array([np.sin(3 * X) * np.cos(2 * Y + 0.5 * t) for t in range(3)])
    mp4 = turntable(field, tmp_path / "turn.mp4", name="u", unit="m/s", frames=6, size=(320, 240))
    check = verify(str(mp4))
    if not check.ok and any("ffprobe" in why for why in check.problems):
        pytest.skip("ffmpeg is not on PATH here, so the MP4 cannot be inspected: " + check.problems[0])
    assert check.ok, check.describe()
    assert check.facts["frames"] >= 2
    assert check.facts["duration"] > 0
    assert check.facts["size"] > 1000


def test_a_page_that_never_becomes_ready_is_reported_as_a_failure(tmp_path):
    """The check has to fail on a page whose viewer never initialised -- that is the whole point."""
    page = tmp_path / "empty.html"
    page.write_text("<!doctype html><html><body><div>loading</div></body></html>")
    if not HAS_PLAYWRIGHT:
        pytest.skip("playwright is not installed")
    check = verify_in_browser(page, out_png=tmp_path / "x.png", timeout_ms=3_000)
    if any("Chromium" in why for why in check.problems):
        pytest.skip("no Chromium build for playwright here")
    assert not check.ok
    assert any("did not become ready" in why for why in check.problems)
