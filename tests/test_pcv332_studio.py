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

    def test_equipment_catalog(self):
        items = self.client.get("/api/studio/equipment").json()["studies"]
        self.assertTrue({"pcv332", "hx101"}.issubset({s["id"] for s in items}))
        for study in items:
            path = "/api/studio/" + study["id"]
            params = self.client.post(path + "/plan", json={"text": study["example"]})
            self.assertEqual(params.status_code, 200)
            if study["id"] == "hx101":
                self.assertEqual(params.json()["cold_kg_s"], 1.5)
            page = self.client.get(path, params=params.json())
            self.assertEqual(page.status_code, 200)
            self.assertNotIn("__HX__", page.text)

    def test_thermal_commands(self):
        path = "/api/studio/hx101/plan"
        for text in ["quente 23 kg/s", "quente 15 °C", "fria 25 °C e fria 20 °C", "perda de UA 99%"]:
            self.assertEqual(self.client.post(path, json={"text": text}).status_code, 422)
        result = self.client.post(path, json={"text": "vazão fria 2,3 kg/s e quente a 75 °C"})
        self.assertEqual(result.json()["cold_kg_s"], 2.3)
        self.assertEqual(result.json()["hot_c"], 75)

    @patch.dict(os.environ, {"PINNEAPPLE_PCV_OLLAMA_MODEL": "test-local"})
    def test_hx_model_rejects_extra_keys(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        llm = Mock(side_effect=['{"loss_pct":12}', '{"loss_pct":12,"code":"invalid"}'])
        with patch.dict("sys.modules", {"pinneapple_llm._dispatch": SimpleNamespace(call_llm=llm)}):
            url = "/api/studio/hx101/plan"
            case = {"mode": "ollama", "text": "incrustação de 12%"}
            self.assertEqual(self.client.post(url, json=case).json()["loss_pct"], 12)
            self.assertEqual(self.client.post(url, json=case).status_code, 422)

    def test_parametric_request(self):
        url = "/api/studio/hx101/plan"
        result = self.client.post(url, json={
            "text": "Trocador com 37 tubos, diâmetro 25 mm, comprimento 4 m e perda de UA 15%"
        })
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["tubes"], 37)
        self.assertEqual(result.json()["diameter_mm"], 25)
        self.assertEqual(result.json()["length_m"], 4)
        for text in ["trocador com 13 tubos", "comprimento 3 mm", "diâmetro 3 m"]:
            self.assertEqual(self.client.post(url, json={"text": text}).status_code, 422)

    def test_material_selection(self):
        url = "/api/studio/hx101/plan"
        for text, key in [("titânio", "titanio"), ("aço inox", "inox"), ("cobre", "cobre")]:
            result = self.client.post(url, json={"text": "19 tubos, " + text})
            self.assertEqual(result.json()["material"], key)
        self.assertEqual(self.client.post(url, json={"text": "inox, cobre"}).status_code, 422)

    def test_flow_report(self):
        response = self.client.get("/api/studio/hx101?report=true")
        self.assertEqual(response.status_code, 200)
        case = response.json()["verification"]
        self.assertEqual(case["status"], "unvalidated")
        self.assertEqual([r["cells"] for r in case["mesh"]], [32, 64, 128, 256])
        self.assertTrue(case["fine"]["dp"] > 0)
