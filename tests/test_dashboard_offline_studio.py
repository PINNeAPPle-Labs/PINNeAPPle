"""Portable dashboard exports with and without a live mesh."""
import base64
import os
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pinneapple_tools.visualization.dashboard import Dashboard
from pinneapple_tools.visualization.dashboard.html import STUDIO_WEB, scene3d_payload


def _export(tmp_path, studio):
    db = Dashboard("Part", [0, 1], [np.zeros((90, 160, 3), dtype=np.uint8)] * 2)
    if studio is not None:
        part = ([[0, 0, 0], [1, 0, 0], [0, 0, 1]], [[0, 2, 1], [0, 1, 2]], [0.2, 0.6, 0.8])
        poses = ([[0, 0, 0], [1, 0, 0]], [[1, 0, 0, 0]] * 2)
        db.scene3d = scene3d_payload({"part": [part]}, {"part": poses}, studio=studio)
    path = tmp_path / "part.html"
    db.to_html(str(path))
    return path


class TestOfflineStudio(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_portable_theme(self):
        for studio in (None, False, True):
            with self.subTest(studio=studio):
                html = _export(self.folder, studio).read_text(encoding="utf-8")
                assert "./theme.js" not in html
                theme = re.search(r'import \{ THEME \} from "data:text/javascript;base64,([^"]+)"', html)
                assert theme and base64.b64decode(theme[1]) == (Path(STUDIO_WEB) / "theme.js").read_bytes()
                assert ('"studio":true' in html) == (studio is True)
                assert ('type="importmap"' in html) == (studio is not None)

    def test_offline_interaction(self):
        required = os.getenv("PINNEAPPLE_REQUIRE_BROWSER") == "1"
        try:
            from playwright import sync_api as playwright
        except ImportError:
            if required:
                raise
            self.skipTest("Playwright is optional")
        with playwright.sync_playwright() as api:
            exe = os.getenv("CHROMIUM_PATH", api.chromium.executable_path)
            if not required and not Path(exe).exists():
                self.skipTest("Install Chromium for the offline interaction test")
            browser = api.chromium.launch(executable_path=exe, args=["--enable-unsafe-swiftshader"])
            try:
                for studio, width in ((None, 1100), (True, 390), (True, 1100)):
                    with self.subTest(studio=studio, width=width):
                        self._inspect(browser, studio, width)
            finally:
                browser.close()

    def _inspect(self, browser, studio, width):
        page = browser.new_page(offline=True, viewport={"width": width, "height": 800})
        page.set_default_timeout(8000)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
        try:
            page.goto(_export(self.folder, studio).as_uri())
            assert page.locator("#title").inner_text() == "Part"
            slider = page.locator("#slider")
            slider.fill("1")
            assert slider.input_value() == "1"
            assert "2/2" in page.locator("body").inner_text()
            if studio:
                page.get_by_text("Live 3D", exact=True).press("Enter")
                page.get_by_text("Fit view", exact=True).press("Enter")
                canvas = page.locator("canvas.v3")
                assert canvas.is_visible()
                page.wait_for_timeout(500)
                from io import BytesIO

                from PIL import Image

                pixels = np.array(Image.open(BytesIO(canvas.screenshot())).convert("RGB"))
                # Exclude the top controls. A blank canvas has no color range.
                assert np.ptp(pixels[len(pixels) // 3:], axis=(0, 1)).max() > 15
                page.get_by_text("Rendered", exact=True).click()
                assert not canvas.is_visible()
            assert page.locator(".stage video,.stage img").is_visible()
            assert not errors, errors
        except Exception:
            if os.getenv("PINNEAPPLE_REQUIRE_BROWSER") == "1":
                page.screenshot(path=f"dashboard-failure-{width}.png")
            raise
        finally:
            page.close()
