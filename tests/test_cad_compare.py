"""Bounded prompt and CAD dispatch tests without API calls or CAD binaries."""

import io
import json
import unittest
from unittest.mock import patch

from pinneapple_design.cad_compare import CASES, geometry, plan, scripts


class TestCAD(unittest.TestCase):
    def test_counts_and_scripts(self):
        for case, count in zip(CASES, [24, 20, 22, 4, 31], strict=True):
            parts = geometry(case)
            self.assertEqual(len(parts), count)
            scad, solid = scripts(parts)
            self.assertEqual(scad.count("difference()"), count)
            self.assertEqual(
                sum(c["command"] == "solid.combine" for c in solid["commands"]),
                sum(len(p[2]) for p in parts),
            )

    def test_local(self):
        self.assertEqual(plan("gere um feixe")["case"], "bundle")
        self.assertEqual(plan("todos")["case"], "all")
        for bad in ("flange 200 mm", "radiador e flange", "arbitrary", ""):
            with self.assertRaises(ValueError):
                plan(bad)

    @patch.dict("os.environ", OPENAI_API_KEY="dummy", ANTHROPIC_API_KEY="dummy")
    def test_provider_contracts(self):
        for provider in ("astra", "opus"):
            for result in (
                {"case": "sink", "scale": 1.25},
                {"case": "../", "scale": 1},
                {"case": "all", "scale": True},
                {"case": "sink", "scale": 3},
                {"case": "sink", "scale": 1, "code": "unexpected"},
            ):
                reply = {"content": [{"type": "text", "text": json.dumps(result)}]}
                if provider == "astra":
                    reply["content"][0]["type"] = "output_text"
                    reply = {"output": [reply]}
                with patch(
                    "urllib.request.urlopen", return_value=io.BytesIO(json.dumps(reply).encode())
                ) as mock:
                    if result.get("scale") == 1.25:
                        self.assertEqual(plan("sink", provider, "test-id"), result)
                    else:
                        with self.assertRaises(ValueError):
                            plan("sink", provider, "test-id")
                    self.assertEqual(json.loads(mock.call_args.args[0].data)["model"], "test-id")
