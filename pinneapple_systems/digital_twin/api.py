"""One twin object with the whole lifecycle: create, update, predict, simulate, visualize, validate, save, load.

The library has two halves of a twin and they were never the same object. :class:`~.twin.DigitalTwin` is the
runtime: it holds a state, is fed readings and predicts on a coordinate grid. :class:`~.builder.TwinPackage` is
the calibrated one: built from an operating record, it carries a structure, a validity envelope and the
out-of-sample metrics, and it can be written to ``twin.json``. Asking "what can a twin do" therefore had two
different answers depending on which half you were holding, and a caller had to know which.

:class:`Twin` is neither of them rewritten -- it holds one of each and hands the question to the half that can
answer it. That is the whole of its logic; there is no physics, no filter and no fit in this module.

=================  ====================================================================================
``create``         ``Twin.from_runtime``, ``Twin.from_package``, ``Twin.build`` (from a record)
``update``         the runtime: one observation in, through the same path the streaming loop takes
``predict``        the package when there is one (a scenario of inputs), else the runtime (a coordinate grid)
``simulate``       the process model, when one was given: the physics step, not the surrogate
``visualize``      the runtime's current fields, written as a VTU and a picture
``validate``       the package's validity envelope: which inputs are outside the calibrated box
``save``/``load``  both halves in one ``twin.json``; a runtime needs its model back to be rebuilt
=================  ====================================================================================

A verb whose half is absent refuses by name -- ``"this twin has no package to validate"`` -- instead of
returning an empty dict that reads like a pass.

A twin here needs no CAD and no neural network. The model can be any callable taking the coordinate array,
the process any callable taking the controls, and the package any structure the builder knows; nothing in the
lifecycle requires a mesh, a scene or a torch module.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["Twin", "TwinIncomplete", "VERBS"]

VERBS = ("create", "update", "predict", "simulate", "visualize", "validate", "save", "load")


class TwinIncomplete(RuntimeError):
    """The verb was asked of a half of the twin that is not there."""


@dataclass
class Twin:
    """A runtime twin, a calibrated package, and the process model, behind one set of verbs.

    Every field is optional and the verbs say which one they need. ``name`` is what appears in a report and in
    the saved file.
    """

    name: str = "twin"
    runtime: Any = None
    package: Any = None
    process: Callable[..., Mapping[str, float]] | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    loaded: dict[str, Any] = field(default_factory=dict)

    # -- create ------------------------------------------------------------------------------------------------
    @classmethod
    def from_runtime(cls, runtime: Any, *, name: str = "twin",
                     process: Callable[..., Mapping[str, float]] | None = None) -> Twin:
        return cls(name=name, runtime=runtime, process=process)

    @classmethod
    def from_package(cls, package: Any, *, name: str = "twin",
                     process: Callable[..., Mapping[str, float]] | None = None) -> Twin:
        return cls(name=name, package=package, process=process)

    @classmethod
    def build(cls, data: Any, structure: Any, target: str, inputs: str | Sequence[str], *,
              name: str = "twin", process: Callable[..., Mapping[str, float]] | None = None,
              **kwargs: Any) -> Twin:
        """Calibrate a twin from an operating record (:func:`~.builder.build_twin`)."""
        from .builder import build_twin

        package = build_twin(data, structure, target, inputs, **kwargs)
        return cls(name=name, package=package, process=process)

    # -- update ------------------------------------------------------------------------------------------------
    def update(self, observation: Any) -> dict[str, Any]:
        """Hand one observation to the runtime; returns the state it now holds."""
        if self.runtime is None:
            raise TwinIncomplete(f"twin {self.name!r} has no runtime to update: build one with "
                                 "Twin.from_runtime(DigitalTwin(...)) or Twin(build_twin(...))")
        self.runtime.feed(observation)
        state = self.runtime.snapshot()
        self.history.append({"t": getattr(observation, "timestamp", None), **state})
        return state

    # -- predict -----------------------------------------------------------------------------------------------
    def predict(self, at: Any) -> Any:
        """The package's answer for a scenario of inputs, or the runtime's for a coordinate grid.

        Which one is not guessed: a mapping whose keys are the package's inputs is a scenario, a mapping of
        coordinate names to arrays is a grid. A package answers first when both could -- it is the calibrated
        model, and the runtime is the online state.
        """
        if self.package is not None and isinstance(at, Mapping):
            names = set(getattr(self.package, "inputs", ()) or ())
            if names and set(at) >= names:
                return self.package.predict(at)
        if self.runtime is not None:
            return self.runtime.predict(dict(at))
        if self.package is not None:
            raise TwinIncomplete(f"twin {self.name!r}: the scenario does not carry the package's inputs "
                                 f"{tuple(getattr(self.package, 'inputs', ()))}")
        raise TwinIncomplete(f"twin {self.name!r} has nothing to predict with")

    # -- simulate ----------------------------------------------------------------------------------------------
    def simulate(self, controls: Mapping[str, float], *, steps: int = 1,
                 advance: Callable[[Mapping[str, float]], Mapping[str, float]] | None = None) -> list[dict]:
        """Step the process model ``steps`` times from ``controls``, keeping every state on ``history``.

        ``advance`` lets a caller supply a plant that was not known when the twin was built, which is the case
        for a twin replayed against a different machine; without either, the verb refuses by name.
        """
        step = advance or self.process
        if step is None:
            raise TwinIncomplete(
                f"twin {self.name!r} has no process model to simulate: pass process=step(controls)->state "
                "to the twin, or use a calibrated package and predict() instead -- a surrogate is not a "
                "simulation and this method will not present one as the other")
        if int(steps) < 1:
            raise ValueError(f"steps must be at least 1, got {steps}")
        u = dict(controls)
        out = []
        for _ in range(int(steps)):
            u = dict(step(u))
            out.append(u)
            self.history.append(dict(u))
        return out

    # -- visualize ---------------------------------------------------------------------------------------------
    def visualize(self, out: str | Path, *, field: str | None = None) -> dict[str, Any]:
        """Write the runtime's current fields as a VTU and a picture; returns the paths and their ranges."""
        if self.runtime is None:
            raise TwinIncomplete(f"twin {self.name!r} has no runtime state to visualize")
        from pinneapple_tools.visualization.fields import render_field

        state = self.runtime.state
        coords = {k: np.asarray(v) for k, v in state.coords.items() if np.size(v)}
        names = [n for n in self.runtime.field_names if np.size(state.fields.get(n, []))]
        if not coords or not names:
            raise TwinIncomplete(f"twin {self.name!r}: the runtime holds no coordinates or no fields yet; feed it "
                                 "an observation or set_domain_coords() first")
        n = len(next(iter(coords.values())))
        if any(len(np.asarray(state.fields[nm])) != n for nm in names):
            raise TwinIncomplete(f"twin {self.name!r}: the fields and the coordinates differ in length")
        points = np.column_stack([np.asarray(coords[k]) for k in coords])
        stacked = np.column_stack([np.asarray(state.fields[nm]) for nm in names])
        if field is not None:
            if field not in names:
                raise KeyError(f"no field {field!r} in the state; it holds {names}")
            names, stacked = [field], stacked[:, [names.index(field)]]
        return render_field(lambda _X: stacked, points=points, out=str(Path(out).with_suffix("")),
                            field_names=names, title=f"{self.name} state")

    # -- validate ----------------------------------------------------------------------------------------------
    def validate(self, inputs: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Which of ``inputs`` fall outside the calibrated box, plus the metrics the package was published with."""
        if self.package is None:
            raise TwinIncomplete(f"twin {self.name!r} has no package to validate: validate() needs the calibrated "
                                 "half (build_twin), not a runtime state")
        envelope = self.package.envelope
        report: dict[str, Any] = {
            "usable": bool(self.package.usable),
            "target": self.package.target,
            "inputs": list(self.package.inputs),
            "envelope": {name: list(envelope.bounds(name)) for name in envelope.inputs},
            "validation": getattr(self.package.validation, "to_dict", lambda: {})() if
            self.package.validation is not None else {},
        }
        if inputs is not None:
            outside = envelope.outside(inputs)
            report["outside"] = {k: np.asarray(v).tolist() for k, v in outside.items()}
            report["inside"] = not any(np.asarray(v).any() for v in outside.values())
        return report

    # -- save / load -------------------------------------------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        """Both halves in one file: the package as ``twin.json`` holds it, and the runtime's state and shape."""
        out = Path(path)
        if out.suffix == "":
            out = out.with_name(out.name + ".json")
        out.parent.mkdir(parents=True, exist_ok=True)
        doc: dict[str, Any] = {"format": "pinneapple.twin/api", "version": 1, "name": self.name,
                               "package": None, "runtime": None }
        if self.package is not None:
            doc["package"] = self.package.to_dict()
        if self.runtime is not None:
            doc["runtime"] = {"field_names": list(self.runtime.field_names),
                              "coord_names": list(self.runtime.coord_names),
                              "state": self.runtime.snapshot()}
        if doc["package"] is None and doc["runtime"] is None:
            raise TwinIncomplete(f"twin {self.name!r} is empty: there is nothing to save")
        out.write_text(json.dumps(doc, indent=1, default=str) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path, *, model: Any = None, process: Callable[..., Mapping[str, float]] | None = None,
             structure: Any = None) -> Twin:
        """Read a file written by :meth:`save`.

        A package is restored completely. A runtime is not: its model is code, and storing code in a JSON file
        is how a twin file becomes a security problem. Pass ``model=`` to rebuild it -- the state is restored
        onto it -- and without one the twin loads with its package only, which is stated in ``loaded`` rather
        than left for the caller to discover.
        """
        from .builder import TwinPackage
        from .twin import DigitalTwin

        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        if doc.get("format") != "pinneapple.twin/api":
            raise ValueError(f"{path} is not a twin written by Twin.save (format {doc.get('format')!r})")
        package = TwinPackage.from_dict(doc["package"], structure=structure) if doc.get("package") else None
        runtime = None
        if doc.get("runtime"):
            if model is None:
                runtime = None
            else:
                saved = doc["runtime"]
                runtime = DigitalTwin(model, field_names=list(saved["field_names"]),
                                      coord_names=list(saved["coord_names"]))
                for name, values in (saved.get("state") or {}).get("fields", {}).items():
                    runtime.state.fields[name] = np.asarray(values, dtype=np.float32)
                for name, values in (saved.get("state") or {}).get("coords", {}).items():
                    runtime.state.coords[name] = np.asarray(values, dtype=np.float32)
        twin = cls(name=str(doc.get("name") or "twin"), runtime=runtime, package=package, process=process)
        twin.loaded = {"package": package is not None, "runtime": runtime is not None,
                       "runtime_needs_model": doc.get("runtime") is not None and runtime is None}
        return twin

    # -- introspection -----------------------------------------------------------------------------------------
    def capabilities(self) -> dict[str, bool]:
        """Which of the eight verbs this object can actually answer, and why the others cannot."""
        return {
            "create": True,
            "update": self.runtime is not None,
            "predict": self.package is not None or self.runtime is not None,
            "simulate": self.process is not None,
            "visualize": self.runtime is not None,
            "validate": self.package is not None,
            "save": self.package is not None or self.runtime is not None,
            "load": True,
        }

    def __repr__(self) -> str:  # pragma: no cover - convenience
        have = [v for v, ok in self.capabilities().items() if ok]
        return f"Twin({self.name!r}, can {', '.join(have)})"
