"""Solver setup from a text brief: a CalculiX study, an OpenFOAM campaign plan.

What a user builds by hand today -- ``calculix.study.FEModel`` with a ``Static``/``Frequency``/``Buckle``/``Heat``
step, the plan JSON of ``openfoam.campaign.Campaign`` -- built from a sentence instead: "clamp the root face and
pull the tip down with 20 N", "8 m/s of air into the inlet, atmosphere at the outlet".

The model chooses the *intent*: the step type, which material, which of the case's sets is clamped, which carries
the load, and the numbers. It never chooses a *name*. Every name offered to it is read from the case -- the node
sets and surfaces of the CalculiX deck, the patches of ``constant/polyMesh/boundary`` -- and a name outside that
list is dropped and reported in :attr:`SolverSetup.dropped`, never applied to nothing. The material comes from the
case as well: the deck's own ``*MATERIAL`` block when it has one, so the deck's unit system (mm/N/MPa or m/N/Pa)
is the one the numbers stay in, and the known list of room-temperature materials only for a bare mesh.

Validation runs before anything would execute, and a setup that fails it is returned with the failures, never
handed to a solver:

* ``pinneapple_data.preflight.calculix.check`` on the written deck -- supports and rigid modes, the properties
  each procedure needs, unit consistency, inverted elements;
* ``openfoam.campaign.Campaign.from_json`` on the written plan (unknown keys refused), then
  ``pinneapple_data.preflight.openfoam.check`` on the case with the plan's edits applied in memory.

Nothing here runs ``ccx`` or a solver: the caller gets the object, the written deck or plan, and the pre-flight
report, and decides to run it.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .assist import LLMAssist, ProposalSchema, SchemaField, as_assist, propose_and_check

__all__ = ["SOLVERS", "CONDUCTIVITY", "SolverSetup", "setup_from_brief", "setup_calculix", "setup_openfoam",
           "known_materials"]

SOLVERS = ("calculix", "openfoam")

# Thermal conductivity [W/(m K)] at room temperature of the materials of external_solvers.campaign_cases, whose
# table has E, nu and density (ASM Handbook vol. 2 / MatWeb); a heat step needs k as well.
CONDUCTIVITY = {"steel_S355": 45.0, "aluminium_6061_T6": 167.0, "titanium_Ti6Al4V": 6.7}


def known_materials() -> dict[str, dict[str, float]]:
    """The materials a brief may name when the case brings no material of its own: E [Pa], nu, density [kg/m^3],
    conductivity [W/(m K)]."""
    from pinneapple_simulation.external_solvers.campaign_cases import MATERIALS

    return {n: {**p, "conductivity": CONDUCTIVITY.get(n)} for n, p in MATERIALS.items()}


@dataclass
class SolverSetup:
    """What a brief became: the object, the file it was written as, and everything that was refused.

    ``values`` are the proposal entries the schema kept, ``dropped`` every entry that was refused with its reason
    (a patch or set name the case does not have, a number that arrived without one), ``problems`` the validator's
    failures. ``accepted`` is ``not problems``: a setup with a failed pre-flight is still returned, so the caller
    can see why, and must not run it.
    """

    solver: str
    obj: Any = None                    # calculix: the FEModel; openfoam: the Campaign
    step: Any = None                   # calculix: the Static/Frequency/Buckle/Heat step; None otherwise
    text: str = ""                     # the written deck (calculix) or plan JSON (openfoam)
    path: str | None = None            # where ``text`` was written
    values: dict[str, Any] = field(default_factory=dict)
    dropped: list[dict[str, Any]] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    report: dict[str, Any] | None = None       # pre-flight report of what was written

    @property
    def accepted(self) -> bool:
        return not self.problems

    @property
    def complete(self) -> bool:
        """``accepted`` with nothing dropped: a setup that is not complete is not wrong, but the brief was only
        partly understood, so ``dropped`` says what the case could not hold."""
        return self.accepted and not self.dropped

    def __bool__(self) -> bool:
        return self.accepted


def _assist(llm: LLMAssist | None, solver: str) -> LLMAssist:
    assist = as_assist(llm)
    if assist is None:
        raise ValueError(f"setup_{solver} needs llm=LLMAssist(...): the brief is read by a model, and every name "
                         "it proposes is checked here against the case.")
    return assist


def _workdir(workdir: str | os.PathLike | None, prefix: str) -> Path:
    path = Path(workdir) if workdir is not None else Path(tempfile.mkdtemp(prefix=f"pinneapple_{prefix}_"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def _orphan(setup: SolverSetup, name: str, control: str, why: str) -> None:
    """Drop ``name`` because the case name it belongs to (``control``) did not survive the proposal."""
    if name in setup.values and not setup.values.get(control):
        setup.dropped.append({"key": name, "value": setup.values.pop(name), "reason": why})


def _report_problems(report: dict[str, Any]) -> list[str]:
    """The failures of a pre-flight report, one line each: what is wrong and how to fix it."""
    return [f"{f['title']} -- {f['fix']}" for f in report["findings"] if f["status"] == "fail"]


def setup_from_brief(brief: str, solver: str = "calculix", *, case: Any, llm: LLMAssist | None = None,
                     workdir: str | os.PathLike | None = None) -> SolverSetup:
    """Map a text ``brief`` onto ``solver``'s objects, with ``case`` providing every name it may use.

    ``case``: the CalculiX deck (a path, or the uploaded files ``{name: bytes}``) or the OpenFOAM case (a
    directory, a ``.zip``, or the uploaded files). See :func:`setup_calculix` and :func:`setup_openfoam`.
    """
    if solver == "calculix":
        return setup_calculix(brief, case, llm=llm, workdir=workdir)
    if solver == "openfoam":
        return setup_openfoam(brief, case, llm=llm, workdir=workdir)
    raise ValueError(f"unknown solver {solver!r}: one of {', '.join(SOLVERS)}")


# ----------------------------------------------------------------------------------------------- CalculiX
_STATIC_DOFS = {"x": (1,), "y": (2,), "z": (3,), "xy": (1, 2), "xz": (1, 3), "yz": (2, 3), "xyz": (1, 2, 3)}
_AXES = {"x": 0, "y": 1, "z": 2}
_PROPS = {"ELASTIC", "DENSITY", "CONDUCTIVITY", "EXPANSION", "SPECIFIC HEAT", "PLASTIC", "HYPERELASTIC"}

_SYSTEM_CALCULIX = """You set up a CalculiX study for an engineer from a brief. Answer with one JSON object and \
nothing else:

{"step": "static|frequency|buckle|heat", "material": "<name>", "fix_set": "<node set>", \
"fix_dofs": "x|y|z|xy|xz|yz|xyz", "load_set": "<node set>", "load_axis": "x|y|z", "load_value": <N>, \
"pressure_surface": "<surface>", "pressure_value": <Pa>, "temperature_set": "<node set>", \
"temperature_value": <T>, "n_modes": <int>}

Rules:
- Every name MUST be one of the names listed in the CASE you are given. Never invent a set, surface or material \
name, and never invent a number for one you did not find.
- fix_set is the set that is held; fix_dofs the directions it is held in (default xyz).
- load_value is the total force in N along load_axis, negative reversing it. pressure_value is in the deck's \
pressure unit (Pa in a m/N/Pa deck, MPa in an mm/N/MPa one), positive into the surface; for a heat step it is a \
heat flux in the deck's pressure unit per second. temperature_value is in the deck's temperature unit.
- Omit every field the brief does not ask for. Do not fill a field just to have a value there.
"""


def _deck_files(case: Any) -> tuple[dict[str, bytes], str]:
    """The deck and the files next to it (``*INCLUDE``) as ``{name: bytes}``, and which of them is the deck.

    A path names the deck itself, even when other decks sit in the same folder; a folder or an upload is a set of
    files, and the one with ``*STEP`` (then the largest) is the deck, as the pre-flight picks it.
    """
    if isinstance(case, (str, os.PathLike)):
        path = Path(case)
        if path.is_file():
            siblings = {f.name: f.read_bytes() for f in path.parent.iterdir()
                        if f.is_file() and f.suffix.lower() in (".inp", ".msh", ".nam", ".txt")}
            siblings[path.name] = path.read_bytes()
            return siblings, path.name
        files = {f.relative_to(path).as_posix(): f.read_bytes() for f in sorted(path.rglob("*"))
                 if f.is_file() and f.suffix.lower() in (".inp", ".msh", ".nam", ".txt")}
    else:
        files = {str(k).replace(os.sep, "/").lstrip("/"): v.encode("latin-1") if isinstance(v, str) else bytes(v)
                 for k, v in dict(case).items()}
    decks = [n for n in files if n.lower().endswith(".inp")]
    if not decks:
        raise ValueError("the case has no .inp deck to read")
    return files, max(decks, key=lambda n: (b"*STEP" in files[n].upper(), len(files[n])))


def _num(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _deck_case(files: dict[str, bytes], main: str) -> dict[str, Any]:
    """Names and material properties of a deck: node sets, element sets, ``*SURFACE`` blocks, ``*MATERIAL`` blocks."""
    from pinneapple_data.cae import inp as I

    texts = {os.path.basename(n): files[n].decode("latin-1") for n in files
             if n.lower().endswith((".inp", ".msh", ".nam", ".txt"))}
    deck = I.read_deck(files[main].decode("latin-1"), os.path.basename(main), texts)
    elsets = I.resolve_sets(deck, "ELSET")
    return {"missing_includes": deck.missing_includes, "nsets": I.resolve_sets(deck, "NSET"),
            "surfaces": _surfaces(deck, elsets), "materials": _deck_materials(deck)}


def _surfaces(deck, elsets: dict[str, list[str]]) -> dict[str, tuple[list[int], list[int]]]:
    """``*SURFACE, TYPE=ELEMENT`` blocks: name -> (element ids, CalculiX face numbers)."""
    out: dict[str, tuple[list[int], list[int]]] = {}
    for block in deck.find("SURFACE"):
        if block.params.get("TYPE", "ELEMENT").upper() != "ELEMENT":
            continue
        elements: list[int] = []
        faces: list[int] = []
        for row in block.data:
            if len(row) < 2:
                continue
            face = re.fullmatch(r"S?(\d+)", row[1].strip().upper())
            if face is None:
                continue
            target = row[0].strip()
            ids = [target] if re.fullmatch(r"-?\d+", target) else elsets.get(target.upper(), [])
            elements += [int(e) for e in ids]
            faces += [int(face.group(1))] * len(ids)
        if elements:
            out[block.params.get("NAME", "").upper()] = (elements, faces)
    return out


def _deck_materials(deck) -> dict[str, dict[str, float]]:
    """``*MATERIAL`` blocks with the properties a ``Material`` needs, from the blocks that follow each name."""
    mats: dict[str, dict[str, float]] = {}
    current: str | None = None
    for block in deck.blocks:
        if block.keyword == "MATERIAL":
            current = block.params.get("NAME", "").upper()
            mats[current] = {}
            continue
        if current is None:
            continue
        if block.keyword not in _PROPS:
            current = None
            continue
        row = [_num(x) for x in (block.data[0] if block.data else [])]
        if block.keyword == "ELASTIC" and len(row) >= 2 and None not in row[:2]:
            mats[current]["E"], mats[current]["nu"] = row[0], row[1]
        elif block.keyword in ("DENSITY", "CONDUCTIVITY") and row and row[0] is not None:
            mats[current][block.keyword.lower()] = row[0]
    return {n: p for n, p in mats.items() if "E" in p and "nu" in p}


def _calculix_mesh(deck_path: Path) -> tuple[Any, dict[int, int], dict[int, int]]:
    """The ``FEModel`` of the deck's mesh, with node id -> row and element id -> row maps for the named sets."""
    import numpy as np

    from pinneapple_simulation.external_solvers.calculix.inp import read_inp
    from pinneapple_simulation.external_solvers.calculix.study import FEModel

    parsed = read_inp(str(deck_path))
    if not parsed.nodes:
        raise ValueError(f"{deck_path.name} has no *NODE data: a deck that only *INCLUDEs its mesh needs the "
                         "included files next to it")
    ids, X = parsed.node_array()
    npos = {int(n): k for k, n in enumerate(ids)}
    epos = {int(e): k for k, e in enumerate(sorted(parsed.elements))}
    # FEModel.from_inp's construction, from the model already read here for its numbering
    fem = FEModel(X, np.array([[npos[n] for n in conn] for _, conn in sorted(parsed.elements.items())], int),
                  parsed.element_type)
    return fem, npos, epos


def _set_rows(ids: list[str], npos: dict[int, int]) -> list[int]:
    return [npos[int(i)] for i in ids if re.fullmatch(r"-?\d+", i) and int(i) in npos]


def _digest(nsets: dict[str, list[str]], npos: dict[int, int], nodes, surfaces) -> dict[str, Any]:
    """The case as the model sees it: what each set covers, so "the fixed end" can find its name."""
    import numpy as np

    sets = []
    for name, ids in sorted(nsets.items()):
        rows = _set_rows(ids, npos)
        if not rows:
            continue
        X = np.asarray(nodes)[rows]
        sets.append({"set": name, "nodes": len(rows), "centre": [round(float(v), 6) for v in X.mean(0)],
                     "min": [round(float(v), 6) for v in X.min(0)], "max": [round(float(v), 6) for v in X.max(0)]})
    return {"node_sets": sets, "surfaces": [{"surface": n, "faces": len(els)} for n, (els, _) in sorted(
        surfaces.items())]}


def _calculix_schema(names: dict[str, Any], materials: dict[str, Any]) -> ProposalSchema:
    node_sets = tuple(sorted(names["nsets"]))
    surfaces = tuple(sorted(names["surfaces"]))
    return ProposalSchema([
        SchemaField("step", "str", enum=("static", "frequency", "buckle", "heat"), required=True),
        SchemaField("material", "str", enum=tuple(sorted(materials)), required=True),
        SchemaField("fix_set", "str", enum=node_sets),
        SchemaField("fix_dofs", "str", enum=tuple(_STATIC_DOFS)),
        SchemaField("load_set", "str", enum=node_sets),
        SchemaField("load_axis", "str", enum=tuple(_AXES)),
        SchemaField("load_value", "float", lo=-1e12, hi=1e12),
        SchemaField("pressure_surface", "str", enum=surfaces),
        SchemaField("pressure_value", "float", lo=-1e12, hi=1e12),
        SchemaField("temperature_set", "str", enum=node_sets),
        SchemaField("temperature_value", "float", lo=-1e7, hi=1e7),
        SchemaField("n_modes", "int", lo=1, hi=50),
    ])


def _calculix_step(setup: SolverSetup, names: dict[str, Any], npos: dict[int, int],
                   epos: dict[int, int]) -> Any:
    """The step the proposal asks for, its fix/load/pressure bound to the case's own sets."""
    from pinneapple_simulation.external_solvers.calculix.study import (
        Buckle,
        Frequency,
        Heat,
        Static,
    )

    values = setup.values
    _orphan(setup, "load_value", "load_set", "no node set of this case carries the load")
    _orphan(setup, "load_axis", "load_set", "no node set of this case carries the load")
    _orphan(setup, "pressure_value", "pressure_surface", "no surface of this case carries the pressure")
    _orphan(setup, "temperature_value", "temperature_set", "no node set of this case carries the temperature")

    fix = None
    if values.get("fix_set"):
        fix = {tuple(_set_rows(names["nsets"][values["fix_set"]], npos)): _STATIC_DOFS[values.get("fix_dofs", "xyz")]}
    loads = None
    if values.get("load_set") and values.get("load_value") is not None:
        force = [0.0, 0.0, 0.0]
        force[_AXES[values.get("load_axis", "z")]] = float(values["load_value"])
        loads = [(_set_rows(names["nsets"][values["load_set"]], npos), tuple(force))]
    surface = None
    if values.get("pressure_surface") and values.get("pressure_value") is not None:
        elements, faces = names["surfaces"][values["pressure_surface"]]
        rows = [epos[e] for e in elements if e in epos]
        surface = [((rows, faces), float(values["pressure_value"]))]

    step = values["step"]
    if step == "frequency":
        return Frequency(int(values.get("n_modes", 6)), fix=fix)
    if step == "buckle":
        return Buckle(int(values.get("n_modes", 3)), fix=fix, loads=loads, pressure=surface)
    if step == "heat":
        temperature = None
        if values.get("temperature_set") and values.get("temperature_value") is not None:
            temperature = [(_set_rows(names["nsets"][values["temperature_set"]], npos),
                            float(values["temperature_value"]))]
        return Heat(temperature=temperature, flux=surface)
    return Static(fix=fix, loads=loads, pressure=surface)


def setup_calculix(brief: str, case: Any, *, llm: LLMAssist | None = None,
                   workdir: str | os.PathLike | None = None) -> SolverSetup:
    """A ``FEModel`` and one step from ``brief``, with the names taken from the deck in ``case``.

    ``case``: a path to the deck (or to a directory of decks and ``*INCLUDE`` files), or the uploaded files as
    ``{name: bytes}``. The returned ``obj`` is the ``FEModel`` -- its material is the deck's own, so the deck's
    unit system is kept -- and ``step`` the ``Static``/``Frequency``/``Buckle``/``Heat`` ready for
    ``calculix.study.solve``; ``text`` is the deck and ``report`` its pre-flight.
    """
    from pinneapple_data.preflight.calculix import check
    from pinneapple_simulation.external_solvers.calculix.study import Material

    assist = _assist(llm, "calculix")
    work = _workdir(workdir, "setup")
    files, main = _deck_files(case)
    for name, data in files.items():             # the deck and its *INCLUDEs, where the reader can follow them
        (work / os.path.basename(name)).write_bytes(data)
    names = _deck_case(files, main)
    materials = names["materials"] or known_materials()
    fem, npos, epos = _calculix_mesh(work / os.path.basename(main))

    digest = _digest(names["nsets"], npos, fem.nodes, names["surfaces"])
    prompt = (f"BRIEF:\n{brief}\n\nCASE: a CalculiX deck ({os.path.basename(main)}), "
              f"material{'s' if len(materials) > 1 else ''} {sorted(materials)}\n"
              f"{json.dumps(digest, indent=1)}\n")
    proposal = propose_and_check(assist, prompt, _calculix_schema(names, materials), system=_SYSTEM_CALCULIX,
                                 module="pinneapple_llm.solver_setup.calculix")
    setup = SolverSetup("calculix", values=dict(proposal.values), dropped=list(proposal.dropped),
                        problems=list(proposal.problems))
    for missing in names["missing_includes"]:
        setup.problems.append(f"*INCLUDE file {missing} was not found next to the deck")
    if not proposal.values:
        setup.problems.append("the proposal matched nothing in this case, so there is no setup to build")
    if setup.problems:
        return setup

    props = dict(materials[setup.values["material"]])
    fem.material = Material(setup.values["material"], **{k: v for k, v in props.items() if v is not None})
    step = _calculix_step(setup, names, npos, epos)
    text = fem.deck(step)
    path = work / "job.inp"
    path.write_text(text)

    report = check({path.name: text.encode("latin-1")}, path.name).to_dict()
    setup.obj, setup.step, setup.text, setup.path, setup.report = fem, step, text, str(path), report
    setup.problems += _report_problems(report)
    return setup


# ----------------------------------------------------------------------------------------------- OpenFOAM
_DIRECTIONS = {"x": (1.0, 0.0, 0.0), "-x": (-1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "-y": (0.0, -1.0, 0.0),
               "z": (0.0, 0.0, 1.0), "-z": (0.0, 0.0, -1.0)}

_SYSTEM_OPENFOAM = """You set up an OpenFOAM run for an engineer from a brief. Answer with one JSON object and \
nothing else:

{"inlet_patch": "<patch>", "inlet_speed": <m/s>, "inlet_direction": "x|-x|y|-y|z|-z", "outlet_patch": "<patch>", \
"outlet_pressure": <Pa>, "end_time": <s>}

Rules:
- Every patch name MUST be one of the patches listed in the CASE you are given. Never invent one.
- inlet_speed is the magnitude of the velocity into inlet_patch; inlet_direction the direction it blows in.
- outlet_pressure is the gauge pressure held at outlet_patch.
- Omit every field the brief does not ask for; do not fill a field just to have a value there.
"""


def _openfoam_case(case: Any, work: Path, base: str | None) -> tuple[dict[str, bytes], str]:
    """The case as ``{path: bytes}`` with the paths relative to its root, and where the plan's ``base`` points."""
    from pinneapple_data.cae.upload import expand

    if isinstance(case, (str, os.PathLike)) and Path(case).is_dir():
        root = Path(case)
        files = {f.relative_to(root).as_posix(): f.read_bytes() for f in sorted(root.rglob("*")) if f.is_file()}
        source = str(root.resolve())
    else:
        pairs = [(str(case), Path(case).read_bytes())] if isinstance(case, (str, os.PathLike)) else [
            (str(n), v.encode("latin-1") if isinstance(v, str) else bytes(v)) for n, v in dict(case).items()]
        if any(n.lower().endswith(".zip") or v[:4] == b"PK\x03\x04" for n, v in pairs):
            files = expand(pairs)
        else:                                    # already expanded: expand() would strip a lone top-level folder
            files = {n.replace("\\", "/").lstrip("/"): v for n, v in pairs}
        source = None

    roots = [k[: -len("system/controlDict")] for k in files if k.endswith("system/controlDict")]
    if not roots:
        raise ValueError("the case has no system/controlDict: an OpenFOAM case root is needed to read its patches")
    prefix = min(roots, key=len)
    if prefix:                                   # an upload wrapped in one folder: the plan's base is that folder
        files = {k[len(prefix):]: v for k, v in files.items()}

    if base is not None:
        return files, base
    target = work / "base_case"
    target.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        (target / name).write_bytes(data)
    return files, source or str(target)


def _patches(files: dict[str, bytes]) -> list[str]:
    """The patch names of ``constant/polyMesh/boundary``, the only names the plan may edit."""
    from pinneapple_data.simulation_metadata import foam_dict

    boundary = files.get("constant/polyMesh/boundary")
    if boundary is None:
        raise ValueError("the case has no constant/polyMesh/boundary, so there are no patch names to use")
    return [p["name"] for p in foam_dict.boundary(boundary.decode("latin-1"))]


def _field_file(files: dict[str, bytes], field: str) -> str | None:
    """The ``0/`` file holding ``field`` (its FoamFile object, or its name when the header does not say)."""
    from pinneapple_data.simulation_metadata import foam_dict

    for path, data in sorted(files.items()):
        if not path.startswith("0/"):
            continue
        text = data.decode("latin-1")
        try:
            if foam_dict.header(text).get("object", "").strip(';') == field or Path(path).name == field:
                return path
        except Exception:
            continue
    return None


def _application(files: dict[str, bytes]) -> str:
    """The solver the case's ``controlDict`` names (``simpleFoam`` when it does not say)."""
    from pinneapple_data.simulation_metadata import foam_dict

    try:
        found = foam_dict.parse(files["system/controlDict"].decode("latin-1")).get("application", "simpleFoam")
    except Exception:
        return "simpleFoam"
    return str(found).strip().strip(';"') or "simpleFoam"


def _openfoam_schema(patches: list[str]) -> ProposalSchema:
    names = tuple(patches)
    return ProposalSchema([
        SchemaField("inlet_patch", "str", enum=names),
        SchemaField("inlet_speed", "float", lo=0.0, hi=1e4),
        SchemaField("inlet_direction", "str", enum=tuple(_DIRECTIONS)),
        SchemaField("outlet_patch", "str", enum=names),
        SchemaField("outlet_pressure", "float", lo=-1e7, hi=1e7),
        SchemaField("end_time", "float", lo=1e-9, hi=1e9),
    ])


def _openfoam_edits(setup: SolverSetup, velocity: str | None, pressure: str | None) -> list[dict[str, str]]:
    """The dictionary edits of the plan: the inlet's velocity and the outlet's pressure on their named patches."""
    values = setup.values
    _orphan(setup, "inlet_direction", "inlet_patch", "no patch of this case is the inlet")
    _orphan(setup, "inlet_speed", "inlet_patch", "no patch of this case is the inlet")
    _orphan(setup, "outlet_pressure", "outlet_patch", "no patch of this case is the outlet")

    edits: list[dict[str, str]] = []
    if values.get("inlet_patch") and values.get("inlet_speed") is not None and velocity:
        direction = _DIRECTIONS[values.get("inlet_direction", "x")]
        speed = float(values["inlet_speed"])
        vector = " ".join(f"{speed * c:g}" for c in direction)
        patch = values["inlet_patch"]
        edits += [{"file": velocity, "key": f"boundaryField/{patch}/type", "value": "fixedValue"},
                  {"file": velocity, "key": f"boundaryField/{patch}/value", "value": f"uniform ({vector})"}]
    elif values.get("inlet_speed") is not None:
        setup.dropped.append({"key": "inlet_speed", "value": values.pop("inlet_speed"),
                              "reason": "the case has no 0/ field file for the velocity"})
    if values.get("outlet_patch") and values.get("outlet_pressure") is not None and pressure:
        patch = values["outlet_patch"]
        gauge = f"uniform {float(values['outlet_pressure']):g}"
        edits += [{"file": pressure, "key": f"boundaryField/{patch}/type", "value": "fixedValue"},
                  {"file": pressure, "key": f"boundaryField/{patch}/value", "value": gauge}]
    elif values.get("outlet_pressure") is not None:
        setup.dropped.append({"key": "outlet_pressure", "value": values.pop("outlet_pressure"),
                              "reason": "the case has no 0/ field file for the pressure"})
    return edits


def setup_openfoam(brief: str, case: Any, *, llm: LLMAssist | None = None, base: str | None = None,
                   workdir: str | os.PathLike | None = None) -> SolverSetup:
    """A ``Campaign`` plan from ``brief``, with the patch names taken from the case in ``case``.

    ``case``: the case directory, a ``.zip`` of it, or the uploaded files as ``{path: bytes}``. ``base`` overrides
    where the plan points (by default the directory of an uploaded case, written under ``workdir``). The returned
    ``obj`` is the ``Campaign`` of the written plan (``text``, at ``path``), and ``report`` the pre-flight of the
    case with the plan's edits applied -- what would actually be run.
    """
    from pinneapple_data.preflight.openfoam import check
    from pinneapple_simulation.external_solvers.openfoam.campaign import Campaign, set_entry

    assist = _assist(llm, "openfoam")
    work = _workdir(workdir, "setup")
    files, base_dir = _openfoam_case(case, work, base)
    patches = _patches(files)
    velocity, pressure = _field_file(files, "U"), _field_file(files, "p")
    solver = _application(files)

    digest = {"solver": solver, "patches": [{"patch": p} for p in patches],
              "fields": {"velocity": velocity, "pressure": pressure}}
    prompt = f"BRIEF:\n{brief}\n\nCASE: an OpenFOAM case run by {solver}\n{json.dumps(digest, indent=1)}\n"
    proposal = propose_and_check(assist, prompt, _openfoam_schema(patches), system=_SYSTEM_OPENFOAM,
                                 module="pinneapple_llm.solver_setup.openfoam")
    setup = SolverSetup("openfoam", values=dict(proposal.values), dropped=list(proposal.dropped),
                        problems=list(proposal.problems))
    if not proposal.values:
        setup.problems.append("the proposal matched nothing in this case, so there is no setup to build")
    if setup.problems:
        return setup

    edits = _openfoam_edits(setup, velocity, pressure)
    plan: dict[str, Any] = {"name": "setup from brief", "base": base_dir, "solver": solver, "procs": 1,
                            "runs": [{"id": "S1", "params": {}}], "edits": edits}
    if setup.values.get("end_time"):
        plan["end_time"] = float(setup.values["end_time"])
    plan_path = work / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=1))

    campaign = Campaign.from_json(plan_path)             # refuses a plan key the campaign does not know
    staged = dict(files)
    for edit in edits:
        staged[edit["file"]] = set_entry(staged[edit["file"]].decode("latin-1"), edit["key"],
                                         edit["value"]).encode("latin-1")
    report = check(staged).to_dict()
    setup.obj, setup.text, setup.path, setup.report = campaign, plan_path.read_text(), str(plan_path), report
    setup.problems += _report_problems(report)
    return setup
