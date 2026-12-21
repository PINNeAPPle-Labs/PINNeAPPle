import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pinneapple_simulation.external_solvers.backends import BACKENDS
from pinneapple_simulation.external_solvers.contract import (
    OPAQUE, CaseUnsupported, RunHandle, SolverCase, SolverError, get_solver,
)


class MechanicsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.deck = self.root / "test.pro"
        self.deck.touch()
        self.case = SolverCase(physics=OPAQUE, source=str(self.deck))

    def test_registry_and_stale_outputs(self):
        for key in ("pyfem", "dawn"):
            self.assertIn(key, BACKENDS)
            backend = get_solver(key, workdir=self.root)
            with self.assertRaises(CaseUnsupported):
                backend.prepare(SolverCase())
            backend.prepare(self.case)
            (self.root / "old.vtu").touch()
            with self.assertRaises(CaseUnsupported):
                backend.run()
            (self.root / "old.vtu").unlink()

    def test_missing_output(self):
        backend = get_solver("dawn", workdir=self.root)
        backend.prepare(self.case)
        backend.log_path.write_text("Shutdown phase completed successfully.")
        handle = RunHandle.new("dawn", self.root, log_path=backend.log_path)
        self.assertFalse(backend._classify(handle, 0).ok)

    def test_invalid_series(self):
        backend = get_solver("pyfem", workdir=self.root)
        backend.prepare(self.case)
        for name in ("../outside.vtu", "missing.vtu"):
            self.deck.with_suffix(".pvd").write_text(
                f'<VTKFile><Collection><DataSet file="{name}" timestep="1"/></Collection></VTKFile>')
            with self.assertRaises(SolverError):
                backend._steps()

    @unittest.skipUnless(os.getenv("PYFEM_ROOT") and os.getenv("DAWN_ROOT"), "official examples required")
    def test_patch(self):
        runs = []
        for key, path in [("pyfem", "examples/ch02/PatchTest4.pro"), ("dawn", "examples/installation/test.pro")]:
            source = Path(os.environ[key.upper() + "_ROOT"]) / path
            work = self.root / key
            work.mkdir()
            for file in (source, source.with_suffix(".dat")):
                shutil.copy(file, work)
            solver = get_solver(key, workdir=work)
            solver.prepare(SolverCase(physics=OPAQUE, source=str(work / source.name)))
            solver.run()
            status = solver.wait(timeout=60)
            self.assertTrue(status.ok, status)
            result = solver.results()
            self.assertEqual((result.scalars["nodes"], result.scalars["cells"]), (8, 5))
            for field, value in (("S11", 4000/3), ("S22", 4000/3), ("S12", 400)):
                np.testing.assert_allclose(result.fields[field], value, rtol=1e-6)
            runs.append(result)
        for axis in "xyz":
            np.testing.assert_allclose(runs[0].coords[axis], runs[1].coords[axis], atol=1e-10)
        for field in ("displacement", "S11", "S22", "S12"):
            np.testing.assert_allclose(runs[0].fields[field], runs[1].fields[field], atol=1e-10, rtol=1e-7)
