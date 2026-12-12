"""Experimental LS-DYNA interoperability; no solver binaries distributed."""
import hashlib
import json
import math
import shutil
import subprocess
from numbers import Integral, Real
from pathlib import Path

import numpy as np


def run_case(deck, executable, *, ncpu=1, timeout=3600):
    """Run a trusted, staged deck in its own directory with a licensed SMP solver."""
    deck = Path(deck).resolve(strict=True)
    if (not deck.is_file() or deck.suffix.lower() not in (".k", ".key")
            or isinstance(ncpu, bool) or not isinstance(ncpu, Integral) or ncpu < 1
            or isinstance(timeout, bool) or not isinstance(timeout, Real)
            or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("Invalid deck or execution configuration")
    exe = shutil.which(str(executable))
    if exe is None:
        raise FileNotFoundError(executable)
    if any(deck.parent.glob("d3plot*")):
        raise FileExistsError("Use a fresh case directory")
    with (deck.parent / "pinneapple-lsdyna.log").open("x") as log:
        subprocess.run([str(Path(exe).resolve()), f"i={deck.name}", f"ncpu={ncpu}"],
                       cwd=deck.parent, stdout=log, stderr=subprocess.STDOUT,
                       timeout=timeout, check=True)
    output = deck.parent / "d3plot"
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("Solver produced no d3plot")
    return output


def read_d3plot(path):
    """Read native arrays without remeshing or silently changing units."""
    from lasso.dyna import D3plot
    return {str(k): np.asarray(v) for k, v in D3plot(str(path)).arrays.items()}


def read_binout(path, *keys):
    from lasso.dyna import Binout
    return Binout(str(path)).read(*keys)


def check_trajectory(time, coordinates, displacement):
    """Data integrity only; not a physical validation or VeriPhysics approval."""
    t, x, u = map(np.asarray, (time, coordinates, displacement))
    if t.ndim != 1 or not t.size or x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("Invalid time or coordinate shape")
    if u.shape != (len(t), len(x), 3):
        raise ValueError("Invalid displacement shape")
    if not all(np.isfinite(a).all() for a in (t, x, u)):
        raise ValueError("Non-finite trajectory")
    if np.any(np.diff(t) <= 0):
        raise ValueError("Time must increase strictly")
    return x[None, :, :] + u


def export_dataset(path, destination, *, units):
    """Lossless numeric array export with explicit user-declared units."""
    if not isinstance(units, dict) or not all(isinstance(units.get(k), str) and units[k].strip() for k in ("length", "time", "mass")):
        raise ValueError("Declare consistent length, time and mass units")
    source = Path(path).resolve(strict=True)
    dest = Path(destination)
    arrays = read_d3plot(source)
    if not arrays or any(a.dtype.kind not in "biufc" for a in arrays.values()):
        raise ValueError("Unsupported nonnumeric or empty result")
    dest.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(dest / "fields.npz", **arrays)
    files = sorted(p for p in source.parent.glob(source.name + "*") if p.is_file())
    hashes = {}
    for file in files:
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        hashes[file.name] = digest.hexdigest()
    manifest = {"solver": "LS-DYNA", "units": units, "source_sha256": hashes,
                "validation": "UNVERIFIED", "arrays": {
                    k: {"shape": list(v.shape), "dtype": str(v.dtype)}
                    for k, v in arrays.items()}}
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return dest


from .contract import (  # noqa: E402
    EXECUTABLE,
    LICENCE,
    OPAQUE,
    VERSION,
    CaseUnsupported,
    ExternalSolver,
    Requirement,
    RunHandle,
    SolverError,
    SolverResults,
    classify_run,
)


class LSDynaBackend(ExternalSolver):
    """Experimental SMP backend for trusted, already staged keyword decks."""
    name = kind = "lsdyna"
    converged_markers = (r"(?i)normal termination",)
    divergence_markers = (r"(?i)negative volume", r"(?i)failed to converge")

    def __init__(self, workdir=None, *, executable="ls-dyna", log_name="solver.log"):
        super().__init__(workdir, log_name=log_name)
        self.executable = executable

    def _requirements(self):
        exe = shutil.which(str(self.executable))
        return (Requirement(EXECUTABLE, "LS-DYNA", bool(exe), exe or "not found",
                            "Install a licensed SMP executable and specify executable"),
                Requirement(LICENCE, "LS-DYNA licence", True, "checked by solver", verified=False),
                Requirement(VERSION, "LS-DYNA version", True, "not probed", verified=False))

    def prepare(self, case):
        self._require_case_supported(case, physics=(OPAQUE,))
        if not case.source:
            raise CaseUnsupported("A staged keyword deck is required")
        deck = Path(case.source).resolve()
        if not deck.is_file() or deck.suffix.lower() not in (".k", ".key"):
            raise CaseUnsupported("Expected a .k or .key file")
        if deck.parent != self.workdir.resolve():
            raise CaseUnsupported("Stage the deck and its includes in workdir before prepare")
        if any(self.workdir.glob("d3plot*")):
            raise CaseUnsupported("Use a fresh run directory")
        ncpu = case.parameters.get("ncpu", 1)
        if isinstance(ncpu, bool) or not isinstance(ncpu, Integral) or ncpu < 1:
            raise CaseUnsupported("ncpu must be a positive integer")
        self.deck = deck
        self.case = case
        return self.workdir

    def _start(self, timeout):
        if timeout is not None:
            raise SolverError("Use wait(timeout=...) and cancel() for asynchronous LS-DYNA")
        if self.handle is not None or any(self.workdir.glob("d3plot*")):
            raise SolverError("Use a fresh backend and run directory")
        exe = self.check_environment().raise_if_missing().executable
        argv = [str(Path(exe).resolve()), f"i={self.deck.name}",
                f"ncpu={self.case.parameters.get('ncpu', 1)}"]
        process = self._spawn(argv)
        return RunHandle.new(self.name, self.workdir, argv=argv,
                             log_path=self.log_path, process=process)

    def _classify(self, handle, returncode):
        output = self.workdir / "d3plot"
        return classify_run(backend=self.name, log=handle.read_log(),
                            returncode=returncode, converged=self.converged_markers,
                            divergence=self.divergence_markers,
                            artefacts={"d3plot": output.is_file() and output.stat().st_size > 0},
                            elapsed_s=handle.elapsed_s)

    def _results(self):
        # Keep native topology and time axes in the separate lossless export.
        # The generic grid UPD contract cannot represent them faithfully yet.
        return SolverResults(backend=self.name, provenance={
            "d3plot": str(self.workdir / "d3plot"),
            "validation": "UNVERIFIED", "native_export_required": True})


def d3plot_to_upd(path, *, units):
    """Import native transient mesh data without casting IDs or remeshing."""
    from lasso.dyna import ArrayType, D3plot

    from pinneapple_data.physical_sample import PhysicalSample
    if not isinstance(units, dict) or not all(
        isinstance(units.get(k), str) and units[k].strip()
        for k in ("length", "time", "mass")
    ):
        raise ValueError("Declare consistent length, time and mass units")
    source = Path(path).resolve(strict=True)
    raw = D3plot(str(source)).arrays
    t = np.asarray(raw[ArrayType.global_timesteps])
    x = np.asarray(raw[ArrayType.node_coordinates])
    u = np.asarray(raw[ArrayType.node_displacement])
    deformed = check_trajectory(t, x, u)
    topology = {}
    for kind in ("shell", "solid", "beam", "tshell"):
        key = getattr(ArrayType, f"element_{kind}_node_indexes", None)
        if key is not None and key in raw:
            conn = np.asarray(raw[key])
            if conn.size:
                if (conn.ndim != 2 or conn.dtype.kind not in "iu"
                        or conn.min() < 0 or conn.max() >= len(x)):
                    raise ValueError(f"Invalid {kind} connectivity")
                topology[kind] = conn
    if not topology:
        raise ValueError("No supported native element connectivity")
    native = {str(k): np.asarray(v) for k, v in raw.items()}
    return PhysicalSample(
        state={"displacement": u, "deformed_coordinates": deformed},
        geometry={"reference_coordinates": x, "connectivity": topology},
        domain={"type": "mesh", "time": t, "state_axes": ("time", "node", "component")},
        schema={"units": dict(units), "topology_encoding": "native_zero_based"},
        provenance={"source": "LS-DYNA", "path": str(source), "validation": "UNVERIFIED"},
        extras={"native_arrays": native},
    )
