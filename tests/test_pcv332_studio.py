"""Round-trip from the Studio text configurator to a self-contained replay."""
import os
import unittest
from unittest.mock import patch

try:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
except (ImportError, RuntimeError) as exc:
    raise unittest.SkipTest("Studio test extras required") from exc

from pinneapple_security.web import SecurityHeaders
from pinneapple_studio.api import router


class TestStudioValve(unittest.TestCase):
    root = "/api/studio/pcv332"

    def setUp(self):
        app = FastAPI()
        app.add_middleware(SecurityHeaders)
        app.include_router(router(), prefix="/api/studio")
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_round_trip(self):
        plan = self.client.post(self.root + "/plan", json={
            "text": "Válvula travada em 47,5%, gás +12% e líquidos 20%"
        })
        self.assertEqual(plan.json(), {"stuck_pct": 47.5, "step_pct": 12, "liquid_pct": 20})
        page = self.client.get(self.root, params=plan.json())
        self.assertEqual(page.status_code, 200)
        self.assertEqual(page.headers["x-frame-options"], "SAMEORIGIN")
        nonce = page.text.split('<script nonce="')[1].split('"')[0]
        self.assertIn(f"script-src 'nonce-{nonce}'", page.headers["content-security-policy"])
        self.assertEqual(plan.headers["x-frame-options"], "DENY")
        self.assertIn('"lock": 47.5', page.text)
        self.assertNotIn("__SCENARIO__", page.text)

    def test_bad_commands(self):
        for text in ["", "gás 55%", "trava -1%", "trava 40%, válvula 50%", "inventar 10%"]:
            response = self.client.post(self.root + "/plan", json={"text": text})
            self.assertEqual(response.status_code, 422, text)

    @patch.dict(os.environ, {"PINNEAPPLE_PCV_OLLAMA_MODEL": ""})
    def test_model_disabled(self):
        self.assertEqual(self.client.get(self.root + "/options").json(), {"model": ""})
        response = self.client.post(self.root + "/plan", json={"mode": "ollama", "text": "teste"})
        self.assertEqual(response.status_code, 503)

    @patch.dict(os.environ, {"PINNEAPPLE_PCV_OLLAMA_MODEL": "test-local"})
    def test_model_plan(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        llm = Mock(return_value='{"stuck_pct":41,"step_pct":8,"liquid_pct":15}')
        with patch.dict("sys.modules", {"pinneapple_llm._dispatch": SimpleNamespace(call_llm=llm)}):
            response = self.client.post(self.root + "/plan", json={
                "mode": "ollama", "text": "Trave em 41%, aumente gás 8% e líquidos 15%"
            })
            self.assertEqual(response.json(), {"stuck_pct": 41, "step_pct": 8, "liquid_pct": 15})
            self.assertEqual(llm.call_args.kwargs["model"], "test-local")
            llm.return_value = '{"stuck_pct":120,"step_pct":8}'
            response = self.client.post(self.root + "/plan", json={"mode": "ollama", "text": "teste"})
            self.assertEqual(response.status_code, 422)
