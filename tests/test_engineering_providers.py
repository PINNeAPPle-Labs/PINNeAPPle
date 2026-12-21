import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from pinneapple_tools.physics_workflows.engineering import fit_pod, prism_gravity, rotor_modes
from pinneapple_tools.physics_workflows.field_data import read_3w, read_rock, windows_3w


class EngineeringTests(unittest.TestCase):
    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            fit_pod([[1], [2]], 2)
        with self.assertRaises(ValueError):
            prism_gravity([[0, 0, 1]], [[2, 1, 0, 1, 0, 1]], [1])
        with self.assertRaises(ValueError):
            rotor_modes(None, rpm=-1)

    def test_rotor_units(self):
        rotor = Mock()
        rotor.run_modal.return_value = SimpleNamespace(wn=[2*np.pi], wd=[np.pi], damping_ratio=[0.1])
        out = rotor_modes(rotor, rpm=60, modes=1)
        self.assertAlmostEqual(rotor.run_modal.call_args.kwargs["speed"], 2*np.pi)
        self.assertAlmostEqual(out["natural_hz"][0], 1.0)
        self.assertAlmostEqual(out["damped_hz"][0], 0.5)

    @unittest.skipUnless(find_spec("ross"), "ross-rotordynamics")
    def test_rotor(self):
        import ross

        out = rotor_modes(ross.rotor_example(), rpm=0)
        np.testing.assert_allclose(out["natural_hz"] * (2*np.pi), [91.797, 96.289, 274.566], rtol=1e-3)

    @unittest.skipUnless(find_spec("simulai"), "simulai-toolkit")
    def test_pod_holdout(self):
        snapshots = np.arange(48.).reshape(6, 2, 4)
        basis = fit_pod(snapshots[:5], 1)
        test = snapshots[5:]
        np.testing.assert_allclose(basis.decode(basis.encode(test)), test, atol=1e-10)
        with self.assertRaises(ValueError):
            basis.encode(test.reshape(1, 8))

    @unittest.skipUnless(find_spec("harmonica"), "harmonica")
    def test_cube_far_field(self):
        gz = prism_gravity([[0, 0, 100]], [[-1, 1, -1, 1, -1, 1]], [1000])
        np.testing.assert_allclose(gz, [6.67430e-11 * 8000 / 100**2 * 1e5], rtol=1e-5)

    @unittest.skipUnless(find_spec("nrrd"), "pynrrd")
    def test_label_map(self):
        import nrrd

        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "rock.nrrd")
            labels = np.array([1, 0, 0, 0, 2, 2, 2, 2], dtype=np.uint8).reshape(2, 2, 2)
            nrrd.write(path, labels, header={"space": "right-anterior-superior",
                       "space directions": np.array([[0., 2., 0.], [-3., 0., 0.], [0., 0., -1.]]),
                       "space origin": np.array([1., 2., 3.])})
            rock = read_rock(path)
            self.assertEqual(rock.porosity(pore=1, solid=0), 0.25)
            np.testing.assert_equal(rock.world([1, 1, 1]), [-2, 4, 2])
            if os.getenv("PINNEAPPLE_GEOSLICER_CHECK"):
                from NrrdVolume import NrrdVolume
                reference = NrrdVolume(path)
                np.testing.assert_equal(rock.labels, reference.data)
                np.testing.assert_equal(rock.world([0, 1, 1]), reference.ijkToRas([0, 1, 1]))

    @unittest.skipUnless(find_spec("pyarrow") and find_spec("pandas"), "pyarrow and pandas")
    def test_well_gaps(self):
        import pandas as pd

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "well.parquet"
            times = pd.date_range("2020-01-01", periods=7, freq="s").delete(3)
            frame = pd.DataFrame({"P-TPT": range(6), "class": pd.array([0, 0, 1, 1, 1, None], dtype="Int64"),
                                  "state": 1}, index=times)
            frame.to_parquet(path)
            with self.assertRaises(ValueError):
                read_3w(path, sensors=["class"])
            rows = list(windows_3w(path, sensors=["P-TPT"], length=2, horizon=1))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0][0], times[2])
            np.testing.assert_equal(rows[0][1].ravel(), [0, 1])

    @unittest.skipUnless(os.getenv("PINNEAPPLE_3W_SAMPLE"), "optional 3W v2 sample")
    def test_well_00001(self):
        path = os.environ["PINNEAPPLE_3W_SAMPLE"]
        sensors = ["P-TPT", "T-TPT"]
        x, y = read_3w(path, sensors=sensors)
        self.assertEqual((len(x), y["class"].isna().sum()), (21474, 3600))
        self.assertEqual(sum(1 for _ in windows_3w(path, sensors=sensors, length=60, stride=60)), 297)
