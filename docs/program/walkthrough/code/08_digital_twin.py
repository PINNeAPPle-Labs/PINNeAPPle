import tempfile
from pathlib import Path

import numpy as np

import pinneapple as pp
from pinneapple_systems.digital_twin.state import Observation
from pinneapple_systems.digital_twin.twin import DigitalTwin


def model(points):                      # a field on the coordinates; no mesh, no torch module
    return {"u": 2.0 * np.asarray(points, dtype=float)[:, 0]}


def plant(controls):                    # the plant's own arithmetic: one step of the process
    return {"T": float(controls["T"]) - 0.1 * float(controls.get("u", 0.5)) * (float(controls["T"]) - 20.0)}


x = np.linspace(0.0, 1.0, 5)
runtime = DigitalTwin(model, field_names=["u"], coord_names=["x"])
runtime.set_domain_coords({"x": x})
twin = pp.twin.Twin(name="loop", runtime=runtime, process=plant)
flow = np.linspace(10.0, 20.0, 60)
twin.package = pp.twin.Twin.build({"flow": flow, "head": 30.0 - 0.4 * flow}, "linear", "head", "flow").package

print(twin.capabilities())                                          # all eight, from what it holds
state = twin.update(Observation(timestamp=1.0, sensor_id="s1", values={"u": 1.0}))
print(sorted(state))                                                # fields, coords, residuals, metadata and the rest
print(twin.predict({"flow": np.array([12.0, 15.0])}).n_rows)        # the calibrated half answers
print([round(step["T"], 2) for step in twin.simulate({"T": 80.0, "u": 0.5}, steps=3)])

folder = Path(tempfile.mkdtemp())
written = twin.visualize(folder / "state")                          # a VTU and the picture of the same numbers
print(written["vtu"].endswith(".vtu"), written["image"].endswith(".png"))
print(twin.validate({"flow": np.array([12.0, 25.0])})["inside"])     # 25 is outside the calibrated record

path = twin.save(folder / "loop.json")
print(sorted(pp.twin.Twin.load(path, model=model).loaded))           # both halves back
