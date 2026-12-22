import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pinneapple_data.datasets.phase import Phase, from_phase, trajectories


class TestPhase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "data.npy"

    def test_fields(self):
        for channels, field in [(3, "A"), (4, "By")]:
            data = np.arange(72 * channels, dtype=float).reshape(3, 4, 2, 3, channels)
            np.save(self.path, data)
            np.testing.assert_array_equal(trajectories(self.path), data.transpose(0, 4, 1, 2, 3))
            op = from_phase(self.path, field, samples=[2, 0])
            self.assertEqual(op.ids, ("2", "0"))
            np.testing.assert_array_equal(op.targets, data[[2, 0], ..., -1].reshape(2, 4, 6))
            np.testing.assert_array_equal(op.ic, op.targets[:, 0])

    def test_invalid(self):
        np.save(self.path, np.zeros((2, 3)))
        with self.assertRaises(ValueError):
            trajectories(self.path)
        np.save(self.path, np.full((2, 2, 2, 2, 3), np.nan))
        for kwargs in [{}, {"samples": [1, 1]}, {"samples": [-1]}]:
            with self.assertRaises(ValueError):
                from_phase(self.path, "A", **kwargs)
        with self.assertRaises(ValueError):
            from_phase(self.path, "Bx")

    def test_cli(self):
        scripts = self.root / "scripts"
        scripts.mkdir()
        self.path.touch()
        runner = Phase(self.root, env={"DATA_ROOT": self.root})
        (scripts / "train_scot.py").write_text("raise SystemExit(2)")
        with self.assertRaises(subprocess.CalledProcessError):
            runner.train(self.path, stage="scot")
        (scripts / "train_dino.py").write_text(
            "import os, sys, pathlib\n"
            "assert pathlib.Path(os.environ['DATA_ROOT']) == pathlib.Path.cwd()\n"
            "assert sys.argv[1:] == ['--config', sys.argv[2], '--resume-checkpoint', sys.argv[2]]"
        )
        runner.train(self.path, resume=self.path)
        (scripts / "evaluate_error.py").write_text(
            "import sys, pathlib, json\n"
            "args = dict(zip(sys.argv[1::2], sys.argv[2::2]))\n"
            "(pathlib.Path(args['--output-dir']) / 'evaluate_error.json').write_text(json.dumps(args))"
        )
        kwargs = dict(problem="kh", re=1000, output=self.root / "test results")
        report = runner.evaluate(self.path, self.path, **kwargs)
        self.assertEqual(report["--problem"], "kh")
        self.assertEqual(report["--re"], "1000")
        with self.assertRaises(FileExistsError):
            runner.evaluate(self.path, self.path, **kwargs)
