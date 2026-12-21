# Modal analysis, field reduction and measurement data

These optional Python adapters live under pinneapple_tools.physics_workflows.
Install only the providers needed in a compatible environment. No third-party
data, models or binaries are bundled. The examples use local files.

## Well data and reduced models

Read a single [Petrobras 3W v2](https://github.com/petrobras/3W) instance with
pandas and pyarrow. Parquet data are credited to Petrobras 3W under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Respect attribution
when sharing derivatives. This example computes new summary metrics.

```python
from pinneapple_tools.physics_workflows.field_data import read_3w, windows_3w

sensors = ["P-TPT", "T-TPT"]
x, labels = read_3w(path, sensors=sensors)
for timestamp, window, target in windows_3w(path, sensors=sensors, length=60, stride=60):
    print(timestamp, window.shape, target)
    break
```

The reader preserves missing values. The iterator expects 1 Hz measurements.
It rejects incomplete features, gaps and missing target classes. Horizon zero
uses the final window label. Split by well or time before forming overlapping
windows. Do not use the label or operating state as sensor inputs.

With [SimulAI](https://github.com/IBM/simulai) (simulai-toolkit 0.99.28,
including dask, scikit-learn, h5py, numexpr and torch in the test environment)
run from the PINNeAPPle repository with PINNeAPPle installed:

```bash
python examples/engineering/well_pod.py /path/to/3W/dataset/0/WELL-00001_20170201010207.parquet
```

For [this sample](https://github.com/petrobras/3W/blob/main/dataset/0/WELL-00001_20170201010207.parquet)
(blob 785b48aa0da4d11467a49aa63415b08aba1d227d), 21474 timestamps included
3600 missing class labels. The example formed 297 non-overlapping labeled windows.
Training-only scaling and eight POD modes fitted on 237 windows gave reconstruction
RMSE of 23.665 Pa and 0.000360 degrees Celsius on the subsequent 60 windows.
The encoder receives the held-out measurements. This evaluates compression only.
It does not establish forecasting or anomaly detection performance.

## Rotors and subsurface gravity

```python
import ross
from pinneapple_tools.physics_workflows.engineering import rotor_modes, prism_gravity

modes = rotor_modes(ross.rotor_example(), rpm=0, modes=3)
gz_mgal = prism_gravity([[0, 0, 100]], [[-1, 1, -1, 1, -1, 1]], [1000])
```

[ROSS](https://github.com/ross-rotordynamics/ross) (ross-rotordynamics 3.0.0)
accepts an existing rotor. Speed is rpm, frequencies are Hz. Mode order is
local to each solve. No mode tracking across speeds is inferred.
[Harmonica](https://github.com/fatiando/harmonica) 0.7.0 computes downward
gravity in mGal from east, north, up coordinates in metres and density contrast
in kg/m³. Prism bounds are west, east, south, north, bottom, top.

## Digital rocks

Export an attached integer 3D NRRD label map from
[GeoSlicer](https://github.com/petrobras/GeoSlicer). Install pynrrd (tested 1.1.4).

```python
from pinneapple_tools.physics_workflows.field_data import read_rock

rock = read_rock("segmented.nrrd")
print(rock.world([1, 2, 3]), rock.space, rock.units)
print(rock.porosity(pore=1, solid=0))
```

Confirm phase codes before use. Other labels are excluded. World coordinates
remain in the declared space and units. The reader does not segment raw scans
or run GeoSlicer itself.

## Tests

Run `python -m unittest discover -s tests -p test_engineering_providers.py`.
Set PINNEAPPLE_3W_SAMPLE to the above file for the real-data regression.
For the optional transform comparison add GeoSlicer's
src/modules/PlugNet/PlugNetPredictCLI/PlugNetPredictLib directory to PYTHONPATH
and set PINNEAPPLE_GEOSLICER_CHECK=1. The comparison uses a synthetic rotated
label map with a reversed vertical axis.
