"""CAD qualification contracts; the mocked MCP test is not native CAD evidence."""
import asyncio
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from pinneapple_tools.automation.adapters.freecad_reference import REFERENCE_VOLUMES_MM3, run_reference
from pinneapple_tools.automation.adapters.solidcraft_cases import reference_recipe
from pinneapple_tools.automation.adapters.solidcraft_recipe import run_recipe, sha256, validate_measurements
from pinneapple_tools.automation.adapters.solidcraft_workflow import _verified_step, mesh_recipe


def measured():
    return {"body_count": 1, "bodies": [{"closed": True}],
            "total": {"volume_mm3": 100, "open_bodies_skipped": 0}}


class SolidCraftQualificationTest(unittest.TestCase):
    def test_measure(self):
        result = validate_measurements(measured(), expected_volume_mm3=100, expected_bodies=1)
        self.assertEqual(result["geometry_check"], "reference_matched")

    def test_measurement_only(self):
        self.assertEqual(validate_measurements(measured())["geometry_check"], "measurement_only")

    def test_reject_bad_measurements(self):
        for overrides in ({"warnings": ["partial"]}, {"body_count": 2},
                          {"bodies": [{"closed": False}]}, {"truncated": True},
                          {"total": {"volume_mm3": math.nan}}, {"total": {"volume_mm3": 0}},
                          {"total": {"volume_mm3": 100, "open_bodies_skipped": 1}}):
            with self.subTest(overrides=overrides), self.assertRaises(RuntimeError):
                validate_measurements({**measured(), **overrides})

    def test_reject_wrong_reference(self):
        with self.assertRaises(RuntimeError):
            validate_measurements(measured(), expected_volume_mm3=200)
        with self.assertRaises(RuntimeError):
            validate_measurements(measured(), expected_bodies=2)

    def test_step_hash_and_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            step = root / "test.step"
            step.write_bytes(b"mock bytes, not a real STEP")
            evidence = root / "evidence.json"
            content = {"backend": "solidcraft", "geometry_check": "reference_matched",
                       "body_count": 1, "artifacts": {"step": {"path": step.name, "sha256": sha256(step)}}}
            evidence.write_text(json.dumps(content))
            self.assertEqual(_verified_step(evidence)[1], step.resolve())
            step.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                _verified_step(evidence)
            content["geometry_check"] = "measurement_only"
            evidence.write_text(json.dumps(content))
            with self.assertRaises(ValueError):
                _verified_step(evidence)

    def test_atomic_mcp_call_and_artifact_record(self):
        calls = []

        def response(data):
            return SimpleNamespace(is_error=False,
                                   content=[SimpleNamespace(type="text", text=json.dumps(data))])

        class Session:
            def __init__(self, *_):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                pass

            async def initialize(self):
                return SimpleNamespace(server_info=SimpleNamespace(version="mock"))

            async def call_tool(self, name, args):
                calls.append((name, args))
                if name == "batch":
                    return response({"ok": True, "completed": len(args["commands"])})
                if name == "measure":
                    return response(measured())
                if name in ("save", "export"):
                    Path(args["path"]).write_bytes(b"mock CAD file")
                return response({"ok": True})

        @asynccontextmanager
        async def stdio(_):
            yield None, None

        mcp = ModuleType("mcp")
        mcp.ClientSession = Session
        mcp.StdioServerParameters = lambda **kwargs: kwargs
        client = ModuleType("mcp.client")
        transport = ModuleType("mcp.client.stdio")
        transport.stdio_client = stdio
        modules = {"mcp": mcp, "mcp.client": client, "mcp.client.stdio": transport}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules), \
                patch("pinneapple_tools.automation.adapters.solidcraft_recipe.shutil.which", return_value="mock"):
            root = Path(tmp) / "cad"
            commands = [{"command": "solid.box", "params": {"length": 10, "width": 5, "height": 2}}]
            result = asyncio.run(run_recipe(root, commands, expected_volume_mm3=100, expected_bodies=1))
            self.assertEqual([name for name, _ in calls], ["new_design", "batch", "measure", "save", "export"])
            self.assertTrue(calls[1][1]["rollback"])
            self.assertEqual(result["artifacts"]["step"]["sha256"], sha256(root / "design.step"))
            self.assertTrue((root / "evidence.json").is_file())

    def test_mesh_handoff_uses_si_and_rejects_missing_quality(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            step = root / "design.step"
            step.write_bytes(b"mock STEP")
            evidence = root / "evidence.json"
            evidence.write_text(json.dumps({"backend": "solidcraft", "geometry_check": "reference_matched",
                                             "body_count": 1, "volume_mm3": 100,
                                             "artifacts": {"step": {"path": step.name, "sha256": sha256(step)}}}))
            calls = []
            quality = [0.5, None]

            def fake_mesh(**kwargs):
                calls.append(kwargs)
                msh = Path(kwargs["out_dir"]) / "mesh.msh"
                msh.write_bytes(b"mock mesh")
                return {"dim": 3, "n_elements": 12, "volume": 1e-7,
                        "sicn_min": quality.pop(0), "files": {"msh": str(msh)}, "backend": "mock"}

            name = "pinneapple_design.geometry.mesh.generate"
            module = ModuleType(name)
            module.generate_mesh = fake_mesh
            with patch.dict(sys.modules, {name: module}):
                result = mesh_recipe(evidence, root / "mesh", h_m=0.0005)
                self.assertEqual(calls[0]["scale"], 1e-3)
                self.assertEqual(result["status"], "mesh_checked")
                self.assertFalse(result["solver_ready"])
                with self.assertRaises(RuntimeError):
                    mesh_recipe(evidence, root / "rejected", h_m=0.0005)
                rejected = json.loads((root / "rejected/mesh_evidence.json").read_text())
                self.assertEqual(rejected["status"], "rejected")

    @unittest.skipUnless(shutil.which("solidcraft-cli") and importlib.util.find_spec("mcp"),
                         "Native SolidCraft and MCP SDK not configured")
    def test_native_solidcraft_qualification_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            for case in ("box", "extrusion", "boolean_cut"):
                with self.subTest(case=case):
                    result = asyncio.run(run_recipe(Path(tmp) / case, reference_recipe(case),
                                                    expected_volume_mm3=REFERENCE_VOLUMES_MM3[case],
                                                    expected_bodies=1, visualize=(case == "box")))
                    self.assertEqual(result["geometry_check"], "reference_matched")

    @unittest.skipUnless(os.environ.get("PINNEAPPLE_FREECAD_PYTHON"), "FreeCAD interpreter not configured")
    def test_freecad_reference_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            for case in REFERENCE_VOLUMES_MM3:
                with self.subTest(case=case):
                    result = run_reference(Path(tmp) / case, case,
                                           python=os.environ["PINNEAPPLE_FREECAD_PYTHON"],
                                           module_dir=os.environ.get("PINNEAPPLE_FREECAD_MODULE_DIR"))
                    self.assertTrue(result["passed"])
                    self.assertTrue(all(result["checks"].values()))


if __name__ == "__main__":
    unittest.main()
