"""The whole twin lifecycle on one object, including the twin that has neither CAD nor a network."""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_systems.digital_twin.api import Twin, TwinIncomplete
from pinneapple_systems.digital_twin.state import Observation
from pinneapple_systems.digital_twin.twin import DigitalTwin

X = np.linspace(0.0, 1.0, 5)


def _plain_model(points):
    """A twin's model as a plain function: no torch module, no mesh, no scene."""
    return {"u": 2.0 * np.asarray(points, dtype=float)[:, 0]}


def _plant(controls):
    """A one-state process: the outlet cools toward the ambient at a rate set by the flow."""
    u = float(controls.get("u", 0.5))
    return {"T": float(controls["T"]) - 0.1 * u * (float(controls["T"]) - 20.0)}


def _runtime(**kwargs) -> DigitalTwin:
    twin = DigitalTwin(_plain_model, field_names=["u"], coord_names=["x"], **kwargs)
    twin.set_domain_coords({"x": X})
    return twin


def _record(n: int = 60):
    flow = np.linspace(10.0, 20.0, n)
    return {"flow": flow, "head": 30.0 - 0.4 * flow}


# ---------------------------------------------------------------------------
# the eight verbs
# ---------------------------------------------------------------------------

def test_the_eight_verbs_answer_on_one_object(tmp_path):
    twin = Twin(name="loop", runtime=_runtime(), process=_plant)
    twin.package = Twin.build(_record(), "linear", "head", "flow").package

    assert list(Twin.__dataclass_fields__) and set(twin.capabilities()) == {
        "create", "update", "predict", "simulate", "visualize", "validate", "save", "load"}
    assert all(twin.capabilities().values())

    state = twin.update(Observation(timestamp=1.0, sensor_id="s1", values={"u": 1.0}))
    assert "fields" in state and len(state["fields"]["u"]) == len(X)

    predicted = twin.predict({"flow": np.array([12.0, 15.0])})
    assert predicted.n_rows == 2 if hasattr(predicted, "n_rows") else len(predicted) == 2

    steps = twin.simulate({"T": 80.0, "u": 0.5}, steps=3)
    assert len(steps) == 3 and steps[0]["T"] < 80.0          # the plant cooled it
    assert steps[1]["T"] < steps[0]["T"]

    written = twin.visualize(tmp_path / "state")
    assert written["vtu"].endswith(".vtu") and written.get("image", "").endswith(".png")

    report = twin.validate({"flow": np.array([12.0, 25.0])})
    assert report["usable"] in (True, False)
    assert set(report["envelope"]) == {"flow"}
    assert report["inside"] is False                          # 25 is outside the calibrated record

    path = twin.save(tmp_path / "loop.json")
    back = Twin.load(path)
    assert back.package is not None and back.loaded["package"] is True
    assert back.loaded["runtime_needs_model"] is True         # a runtime is code, and code is not in the file
    rebuilt = Twin.load(path, model=_plain_model)
    assert rebuilt.loaded["runtime"] is True
    assert np.allclose(rebuilt.runtime.state.coords["x"], X)


def test_a_twin_without_cad_and_without_a_neural_network_is_a_supported_case(tmp_path):
    """No mesh, no scene, no torch module: a function of the coordinates and a process step."""
    runtime = _runtime()
    assert callable(runtime.model) and not hasattr(runtime.model, "parameters")

    twin = Twin.from_runtime(runtime, name="function-only", process=_plant)
    twin.update(Observation(timestamp=0.0, sensor_id="s1", values={"u": 0.0}))
    grid = np.array([0.0, 0.25, 1.0])
    assert np.allclose(twin.predict({"x": grid})["u"], 2.0 * grid)   # the model's own answer, exactly
    # one step of the plant: T - 0.1 * u * (T - ambient) with u = 1 and T = 100
    assert twin.simulate({"T": 100.0, "u": 1.0})[0]["T"] == pytest.approx(92.0)
    written = twin.visualize(tmp_path / "fn")
    assert written["vtu"] and written["image"]
    # a twin with no package is still a twin: it just cannot validate a calibrated box
    assert twin.capabilities()["validate"] is False
    with pytest.raises(TwinIncomplete, match="no package to validate"):
        twin.validate({"u": 1.0})


def test_a_verb_whose_half_is_absent_refuses_by_name(tmp_path):
    empty = Twin(name="empty")
    with pytest.raises(TwinIncomplete, match="no runtime to update"):
        empty.update(Observation(timestamp=0.0, sensor_id="s", values={"u": 1.0}))
    with pytest.raises(TwinIncomplete, match="no process model to simulate"):
        empty.simulate({"u": 0.5})
    with pytest.raises(TwinIncomplete, match="no package to validate"):
        empty.validate()
    with pytest.raises(TwinIncomplete, match="nothing to predict with"):
        empty.predict({"x": np.array([0.0])})
    with pytest.raises(TwinIncomplete, match="empty"):
        empty.save(tmp_path / "nothing.json")
    assert empty.capabilities() == {"create": True, "update": False, "predict": False, "simulate": False,
                                    "visualize": False, "validate": False, "save": False, "load": True}


def test_a_surrogate_is_not_presented_as_a_simulation():
    """A package alone must not answer simulate(): a fit is not the physics."""
    twin = Twin.build(_record(), "linear", "head", "flow")
    assert twin.capabilities()["simulate"] is False
    with pytest.raises(TwinIncomplete, match="surrogate is not a simulation"):
        twin.simulate({"flow": 12.0})


def test_the_history_keeps_every_update_and_every_step():
    twin = Twin.from_runtime(_runtime(), process=_plant)
    twin.update(Observation(timestamp=1.0, sensor_id="s", values={"u": 1.0}))
    twin.update(Observation(timestamp=2.0, sensor_id="s", values={"u": 2.0}))
    twin.simulate({"T": 50.0, "u": 0.5}, steps=2)
    assert len(twin.history) == 4
    assert twin.history[2]["T"] < 50.0


def test_simulate_refuses_a_nonsense_step_count():
    twin = Twin.from_runtime(_runtime(), process=_plant)
    with pytest.raises(ValueError, match="at least 1"):
        twin.simulate({"T": 10.0}, steps=0)


def test_a_scenario_that_does_not_carry_the_packages_inputs_is_refused():
    twin = Twin.from_package(Twin.build(_record(), "linear", "head", "flow").package)
    with pytest.raises(TwinIncomplete, match="does not carry the package's inputs"):
        twin.predict({"something": 1.0})


def test_visualize_needs_a_state_to_look_at(tmp_path):
    runtime = DigitalTwin(_plain_model, field_names=["u"], coord_names=["x"])
    twin = Twin.from_runtime(runtime)
    with pytest.raises(TwinIncomplete, match="no coordinates or no fields"):
        twin.visualize(tmp_path / "empty")
    runtime.set_domain_coords({"x": X})
    with pytest.raises(KeyError, match="no field 'v'"):
        twin.visualize(tmp_path / "wrong", field="v")


def test_the_saved_file_is_a_named_format_and_a_foreign_one_is_refused(tmp_path):
    import json

    twin = Twin.build(_record(), "linear", "head", "flow")
    path = twin.save(tmp_path / "t")
    doc = json.loads(path.read_text())
    assert doc["format"] == "pinneapple.twin/api" and doc["package"]["structure"] == "linear"
    assert doc["runtime"] is None
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"format": "something-else"}))
    with pytest.raises(ValueError, match="not a twin written by Twin.save"):
        Twin.load(other)
