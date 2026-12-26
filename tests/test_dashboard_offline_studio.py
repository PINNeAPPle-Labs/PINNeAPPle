"""Portable dashboard exports with and without a live mesh."""
import base64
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
        part = ([[0, 0, 0], [1, 0, 0], [0, 0, 1]], [[0, 1, 2]], [0.2, 0.6, 0.8])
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
        try:
            from playwright import sync_api as playwright
        except ImportError:
            self.skipTest("Playwright is optional")
        with playwright.sync_playwright() as api:
            if not Path(api.chromium.executable_path).exists():
                self.skipTest("Install Playwright Chromium for the offline interaction test")
            browser = api.chromium.launch(args=["--enable-unsafe-swiftshader"])
            page = browser.new_page(offline=True)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(_export(self.folder, True).as_uri())
            page.get_by_text("Live 3D", exact=True).click()
            page.get_by_text("Fit view", exact=True).click()
            assert page.locator("canvas.v3").is_visible()
            assert page.locator("#slider").get_attribute("max") == "1"
            page.get_by_text("Rendered", exact=True).click()
            assert not page.locator("canvas.v3").is_visible()
            assert not errors
            browser.close()
