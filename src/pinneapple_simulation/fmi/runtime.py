"""The run-time half of an exported FMU: load the payload, evaluate it, and say whether the case is still in domain.

This module is *copied verbatim into every FMU* (as ``resources/fmi_runtime.py``) and imported by the generated slave,
so it can depend on nothing from PINNeAPPLE: only ``numpy`` (needed by every adapter) and the backend the exported
model needs (``torch`` for a TorchScript archive, ``onnxruntime`` for an ONNX graph). The physics-audit machinery
travels next to it as ``pinneapple_assumptions.py``, a verbatim copy of
:mod:`pinneapple_physics.physics_audit.assumptions`, so the ``valid`` output computed inside somebody's Simulink is
computed by the same code that computes it inside the library -- not by a reimplementation of it that would drift.

The payload is one ``model.json`` (the interface, the adapter, the validity declaration) plus whatever files the
adapter wrote next to it (``model.pt``, ``model.onnx``, ``model.npz``, ``engine.py``).
"""
from __future__ import annotations

import importlib
import json
import math
import os
import sys

import numpy as np

__all__ = ["SpecError", "load", "evaluate", "assess", "run", "load_spec", "flatten"]


class SpecError(RuntimeError):
    """The payload inside the FMU does not describe something this runtime can run."""


# ------------------------------------------------------------------------------------------------ validity machinery

def _assumptions_module():
    """The copy of the audit that travels inside the FMU, or the library's own when this module is imported from the
    package (the export-time smoke run does exactly that, on the same payload)."""
    try:
        return importlib.import_module("pinneapple_assumptions")
    except ImportError:
        from pinneapple_physics.physics_audit import assumptions

        return assumptions


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def _profile_from_dict(body):
    """Rebuild the ``ModelProfile`` the exporter serialised, with the same classes the audit uses."""
    assumptions = _assumptions_module()
    conditions = []
    assumptions_list = []
    for item in body.get("assumptions", ()):
        for c in item.get("conditions", ()):
            conditions.append(assumptions.Condition(
                c["feature"],
                -math.inf if c.get("lo") is None else float(c["lo"]),
                math.inf if c.get("hi") is None else float(c["hi"]),
                band=None if c.get("band") is None else float(c["band"]),
                log=c.get("log")))
        assumptions_list.append(assumptions.Assumption(
            item["name"], item.get("description", ""), tuple(conditions),
            item.get("breaks_into", ""), item.get("missing_mechanism", "")))
        conditions = []
    envelope_body = body.get("envelope")
    envelope = None
    if envelope_body:
        envelope = assumptions.Envelope(
            ranges={k: (float(v[0]), float(v[1])) for k, v in envelope_body.get("ranges", {}).items()},
            band=float(envelope_body.get("band", 0.1)))
    return assumptions.ModelProfile(
        name=body.get("name", "model"), family=body.get("family", ""),
        equations=tuple(body.get("equations", ())), assumptions=tuple(assumptions_list),
        mechanisms=tuple(body.get("mechanisms", ())), envelope=envelope)


def assess(validity, features):
    """``(valid, compatibility, diagnosis)`` for one case, from the FMU's validity declaration.

    ``valid`` is true while the case is not in violation: a MARGINAL case is still true, and the diagnosis says
    MARGINAL; a VIOLATED case is false; a case the audit cannot decide (an assumption whose feature is not one of the
    FMU's inputs) is false too, because ``UNKNOWN`` is not a pass anywhere else in this library either.
    ``compatibility`` is the audit's score in [0, 1] -- the product of the assumption and envelope scores, exactly what
    :func:`pinneapple_physics.physics_audit.assumptions.audit_assumptions` returns.
    """
    assumptions = _assumptions_module()
    if validity is None:
        return True, 1.0, "VALID: no validity declaration"
    if str(validity.get("kind")) == "profile" and validity.get("profile"):
        audit = assumptions.audit_assumptions(_profile_from_dict(validity["profile"]),
                                              {k: float(v) for k, v in features.items()})
        score = float(audit.compatibility) if math.isfinite(float(audit.compatibility)) else math.nan
        detail = ", ".join(audit.triggered[:3])
        unknown = ", ".join(c.name for c in audit.unknown[:3])
        if audit.status == assumptions.VALID:
            diagnosis = "VALID"
        elif audit.status == assumptions.MARGINAL:
            diagnosis = "MARGINAL" + (f": {detail}" if detail else "")
        elif audit.status == assumptions.VIOLATED:
            diagnosis = "VIOLATED" + (f": {detail}" if detail else "")
        else:
            diagnosis = "UNKNOWN" + (f": no input for {unknown}" if unknown else "")
        return audit.status in (assumptions.VALID, assumptions.MARGINAL), score, diagnosis

    envelope = assumptions.Envelope(
        ranges={k: (float(v[0]), float(v[1])) for k, v in (validity.get("ranges") or {}).items()},
        band=float(validity.get("band", 0.1)))
    report = envelope.check({k: float(v) for k, v in features.items()})
    score = float(report["score"]) if report["score"] is not None else math.nan
    if not math.isfinite(score):
        score = math.nan
    if report["inside"]:
        return True, score, "VALID"
    outside = ", ".join(str(name) for name in report["outside"]) or "inputs"
    return False, score, "VIOLATED: outside the validated range of " + outside


# -------------------------------------------------------------------------------------------------------- adapters

def _matrix(data, key):
    value = data.get(key)
    if value is None:
        raise SpecError(f"the ROM payload has no {key!r}: the package is incomplete")
    return value


def _rom_step(adapter, data, x):
    """One step of the reduced-order model, in the coordinates the model itself uses.

    ``pod`` projects the state onto the basis (``decode(encode(x))``), ``dmd`` advances it by the fitted operator
    (``decode(A encode(x - mean))``), and ``opinf`` advances the latent state by ``A a + H(a (x) a) + b`` in the
    normalised coordinates the operator was fitted in. All three are the numpy transcription of the model's own
    ``forward``/``rollout`` for a single step; the test compares each one with the torch model.
    """
    kind = adapter.get("rom")
    x = np.asarray(x, dtype=float).reshape(-1)
    if kind == "pod":
        mean, basis = _matrix(data, "mean").reshape(-1), _matrix(data, "basis")
        return (x - mean) @ basis @ basis.T + mean
    if kind == "dmd":
        mean = _matrix(data, "mean").reshape(-1)
        basis, operator = _matrix(data, "basis"), _matrix(data, "operator")
        latent = (x - mean) @ basis
        return (latent @ operator.T) @ basis.T + mean
    if kind == "opinf":
        mean, std = _matrix(data, "mean").reshape(-1), _matrix(data, "std").reshape(-1)
        weights = _matrix(data, "weights")
        latent = (x - mean) / std
        features = [latent]
        if bool(adapter.get("quadratic", True)):
            features.append(np.outer(latent, latent).reshape(-1))
        if bool(adapter.get("bias", True)):
            features.append(np.ones(1, dtype=latent.dtype))
        return (np.concatenate(features) @ weights) * std + mean
    raise SpecError(f"{kind!r} is not a reduced-order model this runtime can step (pod, dmd, opinf)")


def load(spec, folder):
    """The model the payload describes, loaded from ``folder``. Each ``kind`` costs only its own backend."""
    adapter = spec.get("adapter") or {}
    kind = adapter.get("kind")
    path = None if not adapter.get("file") else os.path.join(folder, adapter["file"])
    if kind == "torchscript":
        import torch

        model = torch.jit.load(path, map_location="cpu")
        model.eval()
        return model
    if kind == "onnx":
        import onnxruntime

        return onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    if kind == "rom":
        return dict(np.load(path))
    if kind == "python":
        module = _import_engine(folder, adapter["file"])
        function = getattr(module, adapter["function"], None)
        if function is None:
            raise SpecError(f"{adapter['file']} defines no function {adapter['function']!r}")
        return function
    raise SpecError(f"{kind!r} is not an adapter this runtime knows (torchscript, onnx, rom, python)")


def _import_engine(folder, filename):
    """Import the captured closed-form engine from the resources folder under a name of its own."""
    import importlib.util

    stem = os.path.splitext(os.path.basename(filename))[0]
    name = "_pinneapple_engine_" + "".join(ch if ch.isalnum() else "_" for ch in stem)
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, os.path.join(folder, filename))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def flatten(raw, names=None):
    """A prediction as a flat list of floats, whatever the backend returned.

    ``names`` is the declared output order: a mapping is then read by name (a closed-form engine usually answers with
    ``{"thrust": ...}``), and a mapping with no ``names`` to read it by is refused rather than taken in whatever order
    Python happened to iterate it.
    """
    if isinstance(raw, dict):
        if names is None:
            raise SpecError(f"a mapping {sorted(raw)} was returned where a vector was expected")
        missing = [name for name in names if name not in raw]
        if missing:
            raise SpecError(f"the model returned {sorted(raw)} and the FMU declares the outputs {list(names)}: "
                            f"{missing} is/are missing")
        return [float(raw[name]) for name in names]
    if hasattr(raw, "detach"):                       # a torch tensor
        raw = raw.detach().cpu().numpy()
    values = np.asarray(raw, dtype=float).reshape(-1)
    return [float(v) for v in values]


def _predict(spec, model, vector, values):
    """The adapter's prediction for one case, as a flat list in the order of the declared outputs."""
    adapter = spec.get("adapter") or {}
    kind = adapter.get("kind")
    if kind == "torchscript":
        import torch

        with torch.no_grad():
            output = model(torch.as_tensor(vector, dtype=torch.float32).reshape(1, -1))
        return flatten(output)
    if kind == "onnx":
        array = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        return flatten(model.run(None, {adapter["input"]: array})[0])
    if kind == "rom":
        return flatten(_rom_step(adapter, model, np.asarray(vector, dtype=float)))
    if kind == "python":
        return flatten(_call_engine(model, values), [v["name"] for v in spec["outputs"]])
    raise SpecError(f"{kind!r} is not an adapter this runtime knows")


def _call_engine(function, values):
    """Call the captured engine with its own argument names, and take its answer apart.

    A mapping is read by output name; a scalar, a sequence or an array is taken in the order the outputs were
    declared. An engine that takes positional arguments with other names than the FMU's variables cannot be wired
    without guessing, and guessing is refused with the names that differ.
    """
    try:
        return function(**values)
    except TypeError as exc:
        raise SpecError(
            f"the engine could not be called with the FMU's variables as keyword arguments ({exc}); name its "
            "parameters exactly like the inputs and outputs declared to export_fmu") from exc


def run(spec, model, values):
    """One evaluation: the outputs, and the validity verdict, in the order the FMU declares them."""
    spec = dict(spec)
    inputs = [v["name"] for v in spec["inputs"]]
    parameters = [v["name"] for v in spec.get("parameters", [])]
    vector = [float(values[name]) for name in (*inputs, *parameters)]
    raw = _predict(spec, model, vector, {name: float(values[name]) for name in (*inputs, *parameters)})
    outputs = [v["name"] for v in spec["outputs"]]
    if len(raw) != len(outputs):
        raise SpecError(f"the model returned {len(raw)} value(s) for {len(outputs)} declared output(s) {outputs}")
    produced = dict(zip(outputs, raw, strict=False))
    valid, compatibility, diagnosis = assess(spec.get("validity"), {name: float(values[name]) for name in inputs})
    return produced, valid, compatibility, diagnosis


def evaluate(spec, model, values):
    """:func:`run` with the results in declaration order: ``(outputs, valid, compatibility, diagnosis)``."""
    produced, valid, compatibility, diagnosis = run(spec, model, values)
    return [produced[v["name"]] for v in spec["outputs"]], valid, compatibility, diagnosis


def load_spec(folder):
    """The ``model.json`` of the package rooted at ``folder``."""
    with open(os.path.join(folder, "model.json"), encoding="utf-8") as handle:
        return json.load(handle)
