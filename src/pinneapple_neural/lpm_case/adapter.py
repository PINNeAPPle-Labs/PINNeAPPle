"""Native case-to-LPM bridge. Solver execution is external; no OpenFOAM code is embedded."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from . import cad, meshing, openfoam
from .case import BoundaryCondition, CaseDefinition, EdgeMesh, MeshSpec

# Each channel is (OpenFOAM field, component or None, exact physical unit).
CHANNELS = {
    "T": ("T", None, "K"),
    "Ux": ("U", 0, "m/s"), "Uy": ("U", 1, "m/s"), "Uz": ("U", 2, "m/s"),
    "p": ("p", None, "m^2/s^2"),
}
NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
RESIDUAL = re.compile(r"Solving for\s+(\w+),\s*Initial residual\s*=\s*(" + NUM +
                      r"),\s*Final residual\s*=\s*(" + NUM + r")")
TIME = re.compile(r"^Time\s*=\s*(" + NUM + r")\s*$", re.M)


def templates():
    """Explicit initial templates; no inferred geometry or boundary conditions."""
    return {
        "thermal_slab": {"solver": "laplacianFoam", "dim": [2, 3],
                         "geometry_params": ["width_m", "height_m", "depth_m (3D only)"],
                         "operating_params": ["cold_temperature_k", "hot_temperature_k"],
                         "fields": {"T": "K"}, "boundary": "x_min/x_max fixed T; other faces adiabatic"},
        "channel_flow": {"solver": "simpleFoam", "dim": [2, 3],
                         "geometry_params": ["width_m", "height_m", "depth_m (3D only)"],
                         "operating_params": ["inlet_speed_m_s", "outlet_pressure_pa"],
                         "fields": {k: v[2] for k, v in CHANNELS.items() if k != "T"},
                         "boundary": "x_min velocity inlet; x_max pressure outlet; other faces no-slip"},
    }


class CaseNotConverged(RuntimeError):
    """Case finished without meeting the declared numerical screen."""


def _probe(bashrc: Path, solver: str, device: str, vendor: str | None, gpu_build: bool) -> dict:
    """Validate the selected environment, not merely the availability of PyTorch CUDA."""
    if not bashrc.is_file():
        raise FileNotFoundError(f"OpenFOAM bashrc not found: {bashrc}")
    import shlex

    line = (f"source {shlex.quote(str(bashrc))} >/dev/null 2>&1 && "
            'printf "VERSION=%s\\nOPTIONS=%s\\n" "$WM_PROJECT_VERSION" "$WM_OPTIONS" && '
            f"command -v checkMesh && command -v {shlex.quote(solver)} && command -v postProcess")
    proc = subprocess.run(["bash", "-lc", line], capture_output=True, text=True, timeout=60)
    if proc.returncode:
        raise RuntimeError(f"OpenFOAM environment lacks {solver}, checkMesh or postProcess: {proc.stderr.strip()}")
    lines = proc.stdout.splitlines()
    version = next((x.split("=", 1)[1] for x in lines if x.startswith("VERSION=")), "")
    options = next((x.split("=", 1)[1] for x in lines if x.startswith("OPTIONS=")), "")
    result = {"version": version, "wm_options": options, "bashrc": str(bashrc),
              "executables": [x for x in lines if x.startswith("/")], "device_requested": device,
              "gpu_build_declared": gpu_build, "gpu_vendor": vendor, "offload_verified": False}
    if device == "gpu":
        if not gpu_build or not re.fullmatch(r"v?\d{2}(?:06|12)", version) or int(version.lstrip("v")) < 2606:
            raise RuntimeError("GPU execution requires a declared GPU-enabled OpenCFD v2606+ build")
        visibility = ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES") if vendor == "nvidia" else (
            "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")
        if any(os.environ.get(k, "all").strip().lower() in ("", "-1", "none", "void") for k in visibility):
            raise RuntimeError("Requested OpenFOAM GPU is hidden by the environment")
        command = ["nvidia-smi", "-L"] if vendor == "nvidia" else ["rocminfo"]
        try:
            gpu = subprocess.run(command, capture_output=True, text=True, timeout=20)
        except FileNotFoundError as err:
            raise RuntimeError(f"GPU visibility probe missing: {command[0]}") from err
        expected = r"^GPU\s+\d+:" if vendor == "nvidia" else r"Device Type:\s+GPU\b"
        if gpu.returncode or not re.search(expected, gpu.stdout, re.M):
            raise RuntimeError(f"No {vendor} GPU visible to {command[0]}; no silent CPU fallback")
        result["hardware_probe"] = command[0]
        result["hardware_visible"] = True
    return result


def _convergence(log: str, solver: str, dim: int, turbulence: str, tolerance: float) -> dict:
    """Check the final written iteration, not 'End' or only the linear solver's final residual."""
    times = list(TIME.finditer(log))
    if not times or not re.search(r"^End\b", log, re.M):
        raise CaseNotConverged("OpenFOAM has no completed positive iteration")
    time = float(times[-1].group(1))
    if not math.isfinite(time) or time <= 0:
        raise CaseNotConverged("OpenFOAM has no positive final solution time")
    residuals = {}
    last_step = log[times[-1].end():]
    if any("Solving for" in line and not RESIDUAL.search(line) for line in last_step.splitlines()):
        raise CaseNotConverged("Malformed or non-finite solver residual")
    for name, initial, final in RESIDUAL.findall(last_step):
        pair = [float(initial), float(final)]
        if not np.isfinite(pair).all() or min(pair) < 0:
            raise CaseNotConverged(f"Non-finite or invalid residual for {name}")
        # Capture worst initial/final across all corrections at the final outer step.
        previous = residuals.get(name, [0., 0.])
        residuals[name] = [max(a, b) for a, b in zip(previous, pair, strict=True)]
    required = ["T"] if solver == "laplacianFoam" else ["p", "Ux", "Uy"] + (["Uz"] if dim == 3 else [])
    if turbulence != "laminar":
        required += ["k", openfoam.TURBULENCE_MODELS[turbulence]["extra"]]
    # One direct steady conduction solve can have a high initial residual. Its *final* linear residual is the screen.
    index = 1 if solver == "laplacianFoam" else 0
    if any(name not in residuals or residuals[name][index] > tolerance for name in required):
        raise CaseNotConverged(f"Final numerical residual screen failed ({tolerance:g}): {residuals}; "
                               f"required {required}")
    return {"solution_time": time, "required_fields": required, "residuals_initial_final_max": residuals,
            "residual_tolerance": tolerance, "metric": "final_linear" if index else "initial_outer",
            "physical_validation": "not_measured"}


class OpenFOAMAdapter:
    """Callable implementation of the native custom-problem simulator contract.

    For new geometries, supply build_case(spec)->CaseDefinition instead of a template. Each
    attempt is isolated; failed logs remain for investigation. No resume/cache or MPI yet.
    """

    def __init__(self, *, problem, work_dir, template: str | None = None,
                 build_case: Callable | None = None, solver: str | None = None,
                 material: str | None = None, mesh_size_m: float = 0.05, query: str = "volume",
                 device: str = "cpu", foam_bashrc=None, gpu_vendor: str | None = None,
                 gpu_build: bool = False, residual_tolerance: float = 1e-6,
                 timeout: float = 3600, write_options: dict | None = None):
        from ..lpm_pipeline import CustomProblem

        if not isinstance(problem, CustomProblem):
            raise TypeError("problem must be a pp.lpm.problem() contract")
        if (template is None) == (build_case is None):
            raise ValueError("Choose exactly one template= or build_case=")
        if template is not None and template not in templates():
            raise ValueError(f"Unknown OpenFOAM template: {template}")
        if build_case is not None and not callable(build_case):
            raise TypeError("build_case must return a CaseDefinition")
        if template is not None:
            info = templates()[template]
            if solver is not None and solver != info["solver"]:
                raise ValueError("Solver conflicts with template")
            solver = info["solver"]
            expected_geometry = {"width_m", "height_m"} | ({"depth_m"} if problem.dim == 3 else set())
            if set(problem.geometry_params) != expected_geometry or set(problem.operating_params) != set(
                    info["operating_params"]):
                raise ValueError("Problem parameters must exactly match the chosen template")
            if any(lo <= 0 for lo, _ in problem.geometry_params.values()):
                raise ValueError("Template geometry lengths must be positive")
            positive = ("cold_temperature_k", "hot_temperature_k") if template == "thermal_slab" else (
                "inlet_speed_m_s",)
            if any(problem.operating_params[k][0] <= 0 for k in positive):
                raise ValueError("Absolute temperatures and inlet speed must be positive")
        if solver not in openfoam.SOLVERS:
            raise ValueError("Select solver=laplacianFoam or simpleFoam for a custom case")
        allowed = {"T"} if solver == "laplacianFoam" else {"Ux", "Uy", "Uz", "p"}
        if any(k not in allowed or unit != CHANNELS[k][2]
               for k, unit in zip(problem.field_names, problem.field_units, strict=True)):
            raise ValueError(f"Unsupported field or unit for {solver}; use { {k: CHANNELS[k][2] for k in allowed} }")
        if query not in ("volume", "surface") or device not in ("cpu", "gpu"):
            raise ValueError("Choose query=volume/surface and device=cpu/gpu")
        if device == "gpu" and (gpu_vendor not in ("nvidia", "amd") or gpu_build is not True or foam_bashrc is None):
            raise ValueError("GPU needs gpu_vendor=nvidia/amd, gpu_build=True and explicit foam_bashrc")
        if device == "cpu" and (gpu_vendor is not None or gpu_build):
            raise ValueError("GPU settings require device='gpu'")
        if not all(math.isfinite(v) and v > 0 for v in (mesh_size_m, residual_tolerance, timeout)):
            raise ValueError("Mesh size, numerical tolerance and timeout must be positive and finite")
        self.problem, self.template, self.build_case = problem, template, build_case
        self.solver, self.material, self.mesh_size_m, self.query = (
            solver, material or ("steel" if solver == "laplacianFoam" else "water"), mesh_size_m, query)
        self.work_dir = Path(work_dir).expanduser().resolve()
        self.device, self.gpu_vendor, self.gpu_build = device, gpu_vendor, gpu_build
        self.foam_bashrc = Path(foam_bashrc).expanduser().resolve() if foam_bashrc is not None else None
        self.residual_tolerance, self.timeout = residual_tolerance, timeout
        self.write_options = dict(write_options or {})
        if set(self.write_options) & {"solver", "gpu"}:
            raise ValueError("Pass solver and GPU policy as adapter options, not write_options")
        self.turbulence = self.write_options.get("turbulence", "laminar")
        if self.turbulence not in ("laminar", *openfoam.TURBULENCE_MODELS):
            raise ValueError("Unsupported turbulence model")
        if solver == "laplacianFoam" and self.turbulence != "laminar":
            raise ValueError("Conduction does not support a turbulence model")

    def validate_architecture(self, backbone):
        if backbone.startswith("physicsnemo_") and self.query != "surface":
            raise ValueError("PhysicsNeMo LPM adapters currently require query='surface'")

    def preflight(self):
        bashrc = self.foam_bashrc
        if bashrc is None:
            root = openfoam.openfoam_root()
            if root is None:
                raise RuntimeError("OpenFOAM not found; supply foam_bashrc or set FOAM_INST")
            bashrc = root / "etc" / "bashrc"
        return _probe(bashrc, self.solver, self.device, self.gpu_vendor, self.gpu_build)

    def _case(self, spec):
        if self.build_case is not None:
            return self.build_case(spec)
        lengths = [spec.geometry[k] for k in ("width_m", "height_m")]
        if self.problem.dim == 3:
            lengths.append(spec.geometry["depth_m"])
        geometry = (cad.rectangle_surface(hi=lengths) if self.problem.dim == 2
                    else cad.box_surface(hi=lengths))
        if self.template == "thermal_slab":
            surfaces = {k: ("wall", BoundaryCondition("adiabatic")) for k in geometry.names()}
            for patch, key in (("x_min", "cold_temperature_k"), ("x_max", "hot_temperature_k")):
                surfaces[patch] = ("wall", BoundaryCondition("fixed_temperature", {"temperature_k": spec.operating[key]}))
        else:
            surfaces = {k: ("wall", BoundaryCondition("wall_no_slip")) for k in geometry.names()}
            surfaces["x_min"] = ("inlet", BoundaryCondition("velocity_inlet",
                                                           {"speed_m_s": spec.operating["inlet_speed_m_s"]}))
            surfaces["x_max"] = ("outlet", BoundaryCondition("pressure_outlet",
                                                            {"pressure_pa": spec.operating["outlet_pressure_pa"]}))
        return cad.case_from_geometry(geometry, name=spec.label or "lpm-case", surfaces=surfaces,
                                      material=self.material, mesh=MeshSpec(kind="structured", h_m=self.mesh_size_m,
                                                                           solver="openfoam"),
                                      operating=spec.operating, characteristic_length_m=self.problem.characteristic_length_m)

    def __call__(self, spec):
        from ..lpm_pipeline import CaseData

        self.problem.validate_parameters(spec)
        if type(spec.geometry_id) is not int or spec.geometry_id < 0:
            raise ValueError("geometry_id must be a nonnegative integer")
        runtime = self.preflight()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix=f"geometry-{spec.geometry_id}-", dir=self.work_dir))
        evidence: dict[str, Any] = {"schema": "pinneapple.lpm.solver-adapter/1", "spec": spec.as_dict(),
                                    "runtime": runtime, "solver": self.solver, "query": self.query,
                                    "case_directory": str(directory), "status": "failed"}
        try:
            case = self._case(spec)
            if not isinstance(case, CaseDefinition) or (2 if isinstance(case.geometry, EdgeMesh) else 3) != self.problem.dim:
                raise ValueError("build_case must return a CaseDefinition matching the problem dimension")
            if case.mesh.partitions != 1:
                raise ValueError("The high-level adapter currently requires one partition")
            mesh = meshing.build(case, out_dir=directory)
            written = openfoam.write_case(case, mesh, directory, solver=self.solver, gpu=self.device == "gpu",
                                          **self.write_options)
            if written["unnamed_patches"]:
                raise ValueError("Unassigned boundary patches cannot enter the LPM dataset")
            evidence.update(case_id=written["case_id"], mesh_id=meshing.mesh_id(mesh), cells=written["cells"])
            bashrc = Path(runtime["bashrc"])
            report = openfoam.run(directory, solver=self.solver, timeout=self.timeout, bashrc=bashrc)
            log = directory / f"log.{self.solver}"
            evidence["solver_log_sha256"] = hashlib.sha256(log.read_bytes()).hexdigest()
            evidence["check_mesh"] = report["check_mesh_verdict"]
            evidence["convergence"] = _convergence(log.read_text(), self.solver, self.problem.dim,
                                                   self.turbulence, self.residual_tolerance)
            if self.query == "volume":
                post = openfoam._run(["postProcess", "-func", "writeCellCentres", "-latestTime"],
                                     directory, timeout=self.timeout, bashrc=bashrc)
                (directory / "log.writeCellCentres").write_text(post["output"], encoding="utf-8")
                if post["returncode"] != 0 or post["fatal"]:
                    raise RuntimeError("OpenFOAM writeCellCentres failed; see its log")
            points, normals, query, targets = self._extract(directory, evidence["convergence"]["solution_time"])
            evidence["status"] = "numerical_screen_passed"
            result = CaseData(spec, points, normals, query, targets, evidence)
            result.design(self.problem)   # prevent reporting success for invalid arrays
            return result
        except Exception as exc:
            evidence.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            (directory / "adapter_report.json").write_text(json.dumps(evidence, indent=2, allow_nan=False),
                                                            encoding="utf-8")

    def _extract(self, directory, solution_time):
        from pinneapple_data.cae import foam

        # Load only polyMesh and the latest solution, rather than all intermediate times.
        fields = {CHANNELS[k][0] for k in self.problem.field_names}
        if self.query == "volume":
            fields.add("C")
        times = foam.time_dirs({f"{p.name}/field": b"" for p in directory.iterdir() if p.is_dir()})
        if not times or float(times[-1]) <= 0 or not math.isclose(float(times[-1]), solution_time, rel_tol=1e-9):
            raise CaseNotConverged("The final screened iteration was not written; adjust write_interval")
        time = times[-1]
        files = {p.relative_to(directory).as_posix(): p.read_bytes()
                 for p in (directory / "constant" / "polyMesh").iterdir() if p.is_file()}
        for field in fields:
            path = directory / time / field
            if not path.is_file():
                raise RuntimeError(f"Required field {field} missing from final solution at {path}")
            files[f"{time}/{field}"] = path.read_bytes()
        mesh = foam.read_polymesh(files)
        geometry = openfoam._poly_geometry(mesh)
        poly = mesh.poly
        selected = np.array([i for p in poly.patches if p["type"] != "empty"
                             for i in range(p["startFace"], p["startFace"] + p["nFaces"])], dtype=int)
        points = geometry["face_centres"][selected, :self.problem.dim]
        normals = geometry["face_normals"][selected, :self.problem.dim]
        if self.query == "volume":
            query, _, _ = foam.read_field(files[f"{time}/C"], mesh.n_cells)
            if query.shape != (mesh.n_cells, 3):
                raise ValueError("OpenFOAM C field must contain one vector per cell")
            query = query[:, :self.problem.dim]
        else:
            query = points
        columns, arrays = [], {}
        for name in self.problem.field_names:
            field, component, _ = CHANNELS[name]
            if field not in arrays:
                raw = files[f"{time}/{field}"]
                values, _, cls = foam.read_field(raw, mesh.n_cells)
                if cls != ("volVectorField" if field == "U" else "volScalarField"):
                    raise ValueError(f"Wrong OpenFOAM field class for {field}: {cls}")
                expected = {"T": "[0 0 0 1 0 0 0]", "p": "[0 2 -2 0 0 0 0]", "U": "[0 1 -1 0 0 0 0]"}[field]
                dm = re.search(rb"dimensions\s*(\[[^\]]*\])", raw)
                if not dm or dm.group(1).decode()[1:-1].split() != expected[1:-1].split():
                    raise ValueError(f"Unexpected physical dimensions for {field}")
                if self.query == "surface":
                    mesh.cell_data_tmp = values
                    try:
                        values = foam.read_boundary_values(raw, mesh, 3 if field == "U" else 1, strict=True)
                    finally:
                        del mesh.cell_data_tmp
                    if values is None:
                        raise ValueError(f"Missing boundary values for {field}")
                    values = values[selected - poly.n_internal]
                arrays[field] = values
            values = arrays[field]
            columns.append(values[:, component] if component is not None else values.reshape(-1))
        return points, normals, query, np.column_stack(columns)
