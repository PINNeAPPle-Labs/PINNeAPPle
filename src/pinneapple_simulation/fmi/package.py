"""``export_fmu``: package a PINNeAPPle model as an FMI 2.0 Co-Simulation FMU.

The archive this writes is the one a system model loads:

``modelDescription.xml``
    FMI 2.0, one ``CoSimulation`` interface. Every input and parameter is a ``Real`` with its unit, its start value
    and -- for an input -- the ``min``/``max`` it is defined on; every output is a ``Real``; then the three validity
    variables. ``<UnitDefinitions>`` carries each unit with its SI ``<BaseUnit>`` exponents, and ``<VendorAnnotations>``
    repeats the domain, the adapter and the hash of the payload, so an importer that only reads the XML still knows
    what the file is and where it was checked.
``binaries/<platform>/<name>.<ext>``
    the ``pythonfmu`` binary for the platform that built the package, when ``pythonfmu`` ships one for it.
``resources/``
    the generated slave, the runtime that evaluates the payload, the payload itself, a verbatim copy of the
    physics-audit assumptions module, and the ``pythonfmu`` the slave needs (embedded by ``pythonfmu`` itself).

What is *not* produced, and why
-------------------------------
- **A binary for a platform other than the one that ran the export.** ``pythonfmu`` ships prebuilt binaries for
  ``linux64`` and ``win64``; on a platform it does not cover (macOS at the time of writing) the archive carries
  everything except the binary, and :attr:`ExportedFMU.runnable` says so instead of the FMU failing to load later.
- **Model Exchange and FMI 3.0.** A surrogate is an algebraic map, so Co-Simulation has nothing to integrate; Model
  Exchange would mean publishing derivatives this exporter does not compute, and FMI 3.0 doubles the surface for the
  newest tools only. Both are named as future work in the issue.
- **A surrogate silently extrapolating.** The exported map does not refuse a step outside its domain -- FMI 2.0 has no
  "refuse this input" that does not end somebody's run, and a case a tenth of a percent outside a box should not kill
  a simulation that is otherwise fine. It reports instead: ``valid`` goes false, ``compatibility`` falls, and
  ``diagnosis`` names the assumption that broke.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from . import adapters, runtime
from .description import (
    FMI_VERSION,
    FMU_SCHEMA,
    VALIDITY_OUTPUTS,
    Variable,
    base_unit,
    resolve_validity,
)
from .slave import manifest_payload, slave_source

__all__ = ["ExportedFMU", "SchemaReport", "export_fmu", "fmi_schema_path", "ModelMismatch"]

#: Relative tolerance, per adapter, for "the payload computes what the model computes". A TorchScript archive is the
#: same float32 arithmetic as the module; an ONNX graph and a ROM (float64 payload, float32 model) may differ in the
#: last bits of a float32; a captured engine is the same source and matches to the last bit.
_TOLERANCE = {"torchscript": 1e-5, "onnx": 1e-4, "rom": 1e-4, "python": 1e-12}

#: The children of ``fmiModelDescription`` in the order the FMI 2.0 schema requires.
_DESCRIPTION_ORDER = ("ModelExchange", "CoSimulation", "UnitDefinitions", "TypeDefinitions", "LogCategories",
                      "DefaultExperiment", "VendorAnnotations", "ModelVariables", "ModelStructure")


class ModelMismatch(RuntimeError):
    """The payload the FMU would carry does not compute what the model computes, so nothing is written."""


# ------------------------------------------------------------------------------------------------------ results

@dataclass
class SchemaReport:
    """The result of validating ``modelDescription.xml`` against the FMI 2.0 schema."""

    schema: str
    ok: bool
    errors: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        if self.ok:
            return f"modelDescription.xml validates against {Path(self.schema).name}"
        return f"modelDescription.xml does not validate against {Path(self.schema).name}: " + "; ".join(self.errors[:5])


@dataclass
class ExportedFMU:
    """What :func:`export_fmu` wrote, and what it could not."""

    path: str
    name: str
    guid: str
    adapter: str
    variables: dict[str, list[str]]
    validity: dict[str, Any]
    manifest: dict[str, Any]
    binary: str | None = None
    platform: str = ""
    schema: SchemaReport | None = None
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def runnable(self) -> bool:
        """Whether this archive contains a binary fmpy or a tool on this machine can actually load."""
        return self.binary is not None

    def summary(self) -> str:
        lines = [f"{self.path}: FMI {FMI_VERSION} Co-Simulation FMU for {self.name} (adapter {self.adapter})",
                 f"  guid: {self.guid}"]
        lines.append(f"  binary: {self.binary}" if self.binary else
                     f"  binary: none for {self.platform} -- the archive carries resources/ and can be rebuilt on a "
                     "platform pythonfmu ships a binary for")
        lines.append(f"  interface: {len(self.variables.get('inputs', []))} input(s) "
                     f"{self.variables.get('inputs', [])}, {len(self.variables.get('parameters', []))} parameter(s), "
                     f"{len(self.variables.get('outputs', []))} output(s) {self.variables.get('outputs', [])}")
        lines.append(f"  validity outputs: {list(VALIDITY_OUTPUTS)} over {sorted(self.validity.get('ranges', {}))}")
        if self.schema is not None:
            lines.append(f"  schema: {self.schema}")
        lines.extend(f"  problem: {p}" for p in self.problems)
        return "\n".join(lines)


# ----------------------------------------------------------------------------------------------- schema lookup

def fmi_schema_path() -> Path | None:
    """The FMI 2.0 model-description schema, from the ``fmpy`` installed here, or ``None`` when it is not available.

    The schema ships with ``fmpy`` (BSD-2-Clause, from the Modelica Association), which is the package this library
    already uses to *read* FMUs: validating against the same file that a reader trusts needs no network and no second
    copy of the standard in this repository.
    """
    try:
        import fmpy
    except ImportError:
        return None
    path = Path(fmpy.__file__).parent / "schema" / "fmi2" / "fmi2ModelDescription.xsd"
    return path if path.is_file() else None


def validate_description(xml_bytes: bytes, schema: Path | None = None) -> SchemaReport | None:
    """Validate ``modelDescription.xml`` against the FMI 2.0 schema. ``None`` when no schema or no validator."""
    path = schema or fmi_schema_path()
    if path is None:
        return None
    try:
        from lxml import etree
    except ImportError:
        return None
    document = etree.fromstring(xml_bytes)
    validator = etree.XMLSchema(etree.parse(str(path)))
    ok = validator.validate(document)
    return SchemaReport(schema=str(path), ok=bool(ok),
                        errors=[f"line {e.line}: {e.message}" for e in validator.error_log])


# --------------------------------------------------------------------------------------------------- the export

def export_fmu(
    model: Any,
    inputs: Any,
    outputs: Any,
    parameters: Any = (),
    path: str | Path | None = None,
    *,
    units: Any = None,
    validity: Any = None,
    name: str | None = None,
    description: str = "",
    format: str | None = None,
    author: str = "",
    version: str = "1.0",
    start_time: float = 0.0,
    stop_time: float = 1.0,
    step_size: float | None = None,
    verify: bool = True,
    schema: bool | Path = True,
) -> ExportedFMU:
    """Write ``path``: the model as an FMI 2.0 Co-Simulation FMU.

    Parameters
    ----------
    model
        What is being exported. One of: a torch ``nn.Module`` (lowered to a TorchScript archive); the path to an
        ``.onnx`` graph or its bytes (run with ``onnxruntime``, no torch); a fitted
        :class:`~pinneapple_neural.architectures.rom.POD`,
        :class:`~pinneapple_neural.architectures.rom.DynamicModeDecomposition` or
        :class:`~pinneapple_neural.architectures.rom.OperatorInference` (its one-step map, in numpy); or a plain
        callable -- a closed-form engine -- whose source is captured.
    inputs, outputs, parameters
        The interface, as :class:`Variable` objects, names, or ``(name, unit)`` pairs. Order is the order of the
        model's own arguments: a torch module and an ONNX graph are called with one row of
        ``len(inputs) + len(parameters)`` numbers, inputs first, and a callable is called with the names as keyword
        arguments.
    path
        The ``.fmu`` to write.
    units
        Units for variables that declare none: a ``{name: unit}`` mapping, or a
        :class:`~pinneapple_data.physical_sample.PhysicalSample` whose ``schema["units"]`` is used. A unit declared
        on the variable and a unit given here must agree; when they disagree the export stops rather than choosing.
    validity
        The domain the ``valid`` output reports on: a ``{name: (low, high)}`` mapping, an
        :class:`~pinneapple_physics.physics_audit.assumptions.Envelope`, a
        :class:`~pinneapple_physics.physics_audit.assumptions.ModelProfile` (its assumptions are then audited too), or
        a :class:`Validity`. When omitted, the ranges the inputs declare are the domain, and an input without one is
        an error: an FMU that reports its validity has to know what valid means.
    name
        The FMI model name and identifier, and the name of the generated Python class. Defaults to the model's class
        name, sanitised; it must be a Python identifier.
    format
        ``"onnx"`` lowers a torch module to a graph so the FMU runs without torch; ``"torchscript"`` (the default
        for a module) keeps it a TorchScript archive.
    verify
        Run the payload against the model itself at the start point and inside the declared ranges before writing the
        package, and refuse an FMU that would compute something else (a silently different model is the one failure
        nobody notices until the results are wrong).
    schema
        Validate ``modelDescription.xml`` against the FMI 2.0 schema (taken from ``fmpy``) and record the result.

    Returns
    -------
    ExportedFMU
        The package, its interface, its validity declaration and what it could not include -- in particular whether
        this platform got a binary.

    Examples
    --------
    >>> from pinneapple_simulation.fmi import Variable, export_fmu
    >>> def drag(rho, u, area):                      # a closed-form engine, captured by its source
    ...     return {"F": 0.5 * rho * u * u * area * 1.17}
    >>> result = export_fmu(drag, [Variable("rho", "kg/m^3", 1.2, 0.5, 2.0),
    ...                            Variable("u", "m/s", 10.0, 0.0, 40.0),
    ...                            Variable("area", "m^2", 0.01, 0.001, 1.0)],
    ...                     [Variable("F", "N")], path="drag.fmu", name="Drag")
    >>> print(result.summary())
    """
    if path is None:
        raise ValueError("export_fmu needs the path of the .fmu to write")
    path = Path(path)
    if path.suffix.lower() != ".fmu":
        raise ValueError(f"{path.name}: an FMU archive is a .fmu file")

    ins = [_as_variable(v) for v in inputs]
    outs = [_as_variable(v) for v in outputs]
    pars = [_as_variable(v) for v in parameters] if parameters else []
    if not ins or not outs:
        raise ValueError("an FMU needs at least one input and one output")
    _check_names(ins, outs, pars)

    ins = _apply_units(ins, units)
    outs = _apply_units(outs, units)
    pars = _apply_units(pars, units)

    domain = resolve_validity(validity, ins)
    model_name = _model_name(name, model)
    declared = {"inputs": ins, "outputs": outs, "parameters": pars}
    experiment = {"start_time": float(start_time), "stop_time": float(stop_time), "step_size": step_size}

    payload = adapters.prepare(model, ins, outs, pars, format=format)

    spec: dict[str, Any] = {
        "schema": FMU_SCHEMA,
        "name": model_name,
        "description": str(description or ""),
        "version": str(version),
        "author": str(author or ""),
        "fmi_version": FMI_VERSION,
        "interface": "CoSimulation",
        "adapter": payload.adapter,
        "inputs": [v.to_dict() for v in ins],
        "outputs": [v.to_dict() for v in outs],
        "parameters": [v.to_dict() for v in pars],
        "validity": domain.to_dict(),
        "experiment": experiment,
    }
    spec["sha256"] = _payload_digest(spec, payload.files)

    with adapters.temporary_folder() as folder:
        _write_payload(folder, spec, payload)
        if verify:
            _verify(spec, payload, folder)
        source = slave_source(spec, version=_short_version(version))
        (folder / f"{model_name}.py").write_text(source, encoding="utf-8")
        with adapters.temporary_folder(prefix="pinneapple-fmu-out-") as out:
            built = _build(folder, model_name, out)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(built), str(path))

    guid = _guid(spec)
    report = ExportedFMU(
        path=str(path), name=model_name, guid=guid, adapter=payload.kind,
        variables={"inputs": [v.name for v in ins], "outputs": [v.name for v in outs],
                   "parameters": [v.name for v in pars], "validity": list(VALIDITY_OUTPUTS)},
        validity=domain.to_dict(), manifest=spec)
    report.platform = _platform_tag()
    report.binary, problems = _patch_archive(path, spec, declared, guid)
    report.problems.extend(problems)
    if schema:
        schema_path = schema if isinstance(schema, Path) else None
        with zipfile.ZipFile(path) as archive:
            report.schema = validate_description(archive.read("modelDescription.xml"), schema_path)
    return report


# ---------------------------------------------------------------------------------------------- interface helpers

def _as_variable(value: Any) -> Variable:
    if isinstance(value, Variable):
        return value
    if isinstance(value, str):
        return Variable(value)
    if isinstance(value, tuple) and 1 <= len(value) <= 2:
        return Variable(value[0], value[1] if len(value) > 1 else "")
    raise TypeError(f"{value!r} is not a variable: pass a Variable, a name, or a (name, unit) pair")


def _check_names(ins: list[Variable], outs: list[Variable], pars: list[Variable]) -> None:
    names = [v.name for v in (*ins, *pars, *outs)]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"variable name(s) {repeated} are declared more than once: an FMI interface has one value "
                         "reference per name")
    taken = sorted(set(names) & set(VALIDITY_OUTPUTS))
    if taken:
        raise ValueError(f"{taken} is/are the validity output(s) this exporter adds; rename the variable (the FMU "
                         "reports 'valid', 'compatibility' and 'diagnosis' on every step)")


def _unit_map(units: Any) -> dict[str, str]:
    if units is None:
        return {}
    if isinstance(units, dict):
        return {str(k): str(v) for k, v in units.items()}
    schema = getattr(units, "schema", None)
    if isinstance(schema, dict) and isinstance(schema.get("units"), dict):
        return {str(k): str(v) for k, v in schema["units"].items()}
    raise TypeError(
        f"{type(units).__name__} is not a unit source: pass a {{variable: unit}} mapping, or a PhysicalSample whose "
        "schema['units'] carries them")


def _apply_units(variables: list[Variable], units: Any) -> list[Variable]:
    """Give every variable its unit: what it declared, else what the source says, and never two answers."""
    given = _unit_map(units)
    out = []
    for variable in variables:
        unit = given.get(variable.name, "")
        if not unit:
            out.append(variable)
            continue
        if variable.unit:
            if variable.unit != unit:
                raise ValueError(
                    f"variable {variable.name!r} declares unit {variable.unit!r} and the unit source says {unit!r}: "
                    "one of the two is wrong, and an FMU cannot carry both")
            out.append(variable)
            continue
        out.append(Variable(variable.name, unit, variable.start, variable.minimum, variable.maximum,
                            variable.description))
    return out


def _model_name(name: str | None, model: Any) -> str:
    if name:
        candidate = str(name)
    elif isinstance(model, (str, Path)):
        candidate = Path(model).stem
    else:
        candidate = type(model).__name__
    candidate = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in candidate).strip("_")
    if not candidate or not candidate[0].isalpha():
        candidate = "M" + candidate
    if not candidate.isidentifier():
        raise ValueError(f"{candidate!r} is not usable as an FMI model identifier: it names the generated Python "
                         "class")
    return candidate


def _short_version(version: str) -> str:
    return str(version) if str(version).strip() else "1.0"


# -------------------------------------------------------------------------------------------------- the payload

def _payload_digest(spec: dict[str, Any], files: dict[str, bytes]) -> str:
    """SHA-256 over the interface, the validity and every payload byte: the identity of what was exported."""
    digest = hashlib.sha256()
    identity = {key: spec[key] for key in ("name", "adapter", "inputs", "outputs", "parameters", "validity")}
    digest.update(json.dumps(identity, sort_keys=True, default=str).encode("utf-8"))
    for name in sorted(files):
        digest.update(name.encode("utf-8"))
        digest.update(files[name])
    return digest.hexdigest()


def _guid(spec: dict[str, Any]) -> str:
    """A GUID that changes with the payload and the interface, so two FMUs with the same numbers share one.

    ``pythonfmu`` writes a fresh ``uuid1()`` on every build, which would make two builds of the same model different
    files. FMI only asks that the description and the binary agree, so deriving it from the payload makes the export
    reproducible without weakening anything.
    """
    return str(uuid.UUID(hex=hashlib.sha256(json.dumps(
        {"name": spec["name"], "sha256": spec["sha256"], "schema": spec["schema"]},
        sort_keys=True).encode("utf-8")).hexdigest()[:32]))


def _write_payload(folder: Path, spec: dict[str, Any], payload: adapters.Payload) -> None:
    """Everything the slave reads at run time, written where ``pythonfmu`` will copy it into ``resources/``."""
    for filename, blob in payload.files.items():
        (folder / filename).write_bytes(blob)
    (folder / "model.json").write_text(manifest_payload(spec), encoding="utf-8")

    from pinneapple_physics.physics_audit import assumptions

    shutil.copy2(assumptions.__file__, folder / "pinneapple_assumptions.py")
    shutil.copy2(runtime.__file__, folder / "fmi_runtime.py")


def _probe_points(spec: dict[str, Any]) -> list[dict[str, float]]:
    """The start values, and the middle of every declared range: two cases the payload has to agree with the model
    on before the package is written."""
    starts = {v["name"]: float(v["start"]) for v in spec["inputs"]}
    middles = dict(starts)
    for entry in spec["inputs"]:
        low, high = entry.get("minimum"), entry.get("maximum")
        if low is not None and high is not None:
            middles[entry["name"]] = 0.5 * (float(low) + float(high))
    return [starts] if middles == starts else [starts, middles]


def _verify(spec: dict[str, Any], payload: adapters.Payload, folder: Path) -> None:
    """The payload against the model it came from, at the start point and inside the declared ranges."""
    if payload.reference is None:                       # pragma: no cover - every adapter sets one
        return
    model = runtime.load(spec, folder)
    tolerance = _TOLERANCE.get(payload.kind, 1e-5)
    order = [v["name"] for v in (*spec["inputs"], *spec["parameters"])]
    for point in _probe_points(spec):
        values = dict(point)
        values.update({v["name"]: float(v["start"]) for v in spec["parameters"]})
        produced, _, _, _ = runtime.evaluate(spec, model, values)
        expected = runtime.flatten(payload.reference([values[name] for name in order]),
                                   [v["name"] for v in spec["outputs"]])
        for variable, got, want in zip(spec["outputs"], produced, expected, strict=False):
            scale = max(abs(want), 1.0)
            if abs(got - want) > tolerance * scale:
                raise ModelMismatch(
                    f"the {payload.kind} payload computes {variable['name']} = {got!r} where the model computes "
                    f"{want!r} (at {point}): the FMU would carry a different model from the one exported. Nothing was "
                    "written -- lower the model another way, or pass verify=False knowing what that means")


def _build(folder: Path, model_name: str, out: Path) -> Path:
    """Hand the generated folder to ``pythonfmu``, which writes the description, the binary and the resources.

    ``pythonfmu`` writes ``<dest>/<modelIdentifier>.fmu`` from every version this extra allows, so the export builds
    into a folder of its own and moves the archive to the name the caller asked for.
    """
    try:
        from pythonfmu.builder import FmuBuilder
    except ImportError as exc:
        raise ImportError(
            "exporting an FMU needs pythonfmu, which builds the archive and the FMI binary inside it: "
            'pip install "pinneapple[fmi]"') from exc
    # ``project_files`` is how the rest of the payload reaches ``resources/``: pythonfmu copies the script and its own
    # modules on its own and everything else only when it is named here. The files are named one by one (a *folder*
    # passed here is copied into a subfolder of resources/, where the slave would not find it).
    script = folder / f"{model_name}.py"
    payload = [path for path in sorted(folder.iterdir()) if path.is_file() and path != script]
    return Path(FmuBuilder.build_FMU(script, dest=out, project_files=payload, canInterpolateInputs=False))


# ------------------------------------------------------------------------------------------------ the archive

def _platform_tag() -> str:
    """``linux64`` / ``win64`` / ``darwin64``: the ``binaries/<tag>/`` folder of an FMI 2.0 archive."""
    from pythonfmu.osutil import get_platform

    return get_platform()


def _patch_archive(path: Path, spec: dict[str, Any], declared: dict[str, list[Variable]],
                   guid: str) -> tuple[str | None, list[str]]:
    """Rewrite the archive with the description FMI tools need and report the binary ``pythonfmu`` wrote."""
    from pythonfmu.osutil import get_lib_extension

    problems: list[str] = []
    tag = _platform_tag()
    # ``pythonfmu.osutil.get_lib_extension`` returns the extension without its dot ("so", "dll", "dylib")
    extension = get_lib_extension()
    suffix = f".{extension}" if extension else ""
    identifier = str(spec["name"])
    binary = f"binaries/{tag}/{identifier}{suffix}"

    with zipfile.ZipFile(path) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}

    description = _enrich_description(entries["modelDescription.xml"], spec, declared, guid)
    entries["modelDescription.xml"] = description
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, blob in entries.items():
            archive.writestr(name, blob)

    if binary not in entries:
        problems.append(
            f"pythonfmu ships no binary for {tag}: the archive carries resources/ (the slave, the payload and the "
            "pythonfmu it needs) but nothing to load, so fmpy and the Modelica tools cannot open it here. Re-run the "
            "export on a platform pythonfmu covers (linux64, win64) to get a runnable archive")
        return None, problems
    return binary, problems


def _enrich_description(xml_bytes: bytes, spec: dict[str, Any], declared: dict[str, list[Variable]],
                        guid: str) -> bytes:
    """Add the units, the validity annotation and the deterministic GUID to ``pythonfmu``'s description."""
    root = ET.fromstring(xml_bytes)
    root.set("guid", guid)
    root.set("generationTool", f"PINNEAPPLE {FMU_SCHEMA} / pythonfmu")
    if spec.get("author"):
        root.set("author", str(spec["author"]))
    if spec.get("description"):
        root.set("description", str(spec["description"]))

    # FMI 2.0 puts unit/min/max on the *type* element of the variable (`<Real .../>`), not on the ScalarVariable.
    units = {v.name: v.unit for group in declared.values() for v in group if v.unit}
    bounds = {v.name: (v.minimum, v.maximum) for v in declared.get("inputs", ())}
    for variable in root.findall("ModelVariables/ScalarVariable"):
        name = variable.get("name") or ""
        typed = list(variable)
        if not typed:
            continue
        body = typed[0]
        if units.get(name):
            body.set("unit", units[name])
        minimum, maximum = bounds.get(name, (None, None))
        if minimum is not None:
            body.set("min", repr(float(minimum)))
        if maximum is not None:
            body.set("max", repr(float(maximum)))

    for tag in ("UnitDefinitions", "VendorAnnotations"):
        existing = root.find(tag)
        if existing is not None:
            root.remove(existing)

    if units:
        definitions = ET.Element("UnitDefinitions")
        for unit in sorted(set(units.values())):
            element = ET.SubElement(definitions, "Unit", name=unit)
            exponents = base_unit(unit)
            if exponents:
                ET.SubElement(element, "BaseUnit", {k: str(v) for k, v in exponents.items()})
        root.append(definitions)

    annotations = ET.Element("VendorAnnotations")
    tool = ET.SubElement(annotations, "Tool", name="org.pinneapple.fmi")
    body = {
        "schema": FMU_SCHEMA,
        "adapter": spec["adapter"],
        "validity": spec["validity"],
        "sha256": spec["sha256"],
        "validity_outputs": list(VALIDITY_OUTPUTS),
        "units": units,
    }
    ET.SubElement(tool, "Payload").text = json.dumps(body, sort_keys=True)
    root.append(annotations)

    order = {tag: index for index, tag in enumerate(_DESCRIPTION_ORDER)}
    root[:] = sorted(list(root), key=lambda child: order.get(child.tag, len(order)))
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="UTF-8", xml_declaration=True) + b"\n"
