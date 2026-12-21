"""Joris Remmers' PyFEM and Dawn: trusted native decks with single-part VTU output."""
from __future__ import annotations

import importlib.util
import math
import re
import shutil
import subprocess
from pathlib import Path
from xml.etree import ElementTree

from .contract import (
    EXECUTABLE, MODULE, OPAQUE, VERSION, CaseUnsupported, ExternalSolver, Requirement,
    RunHandle, SolverError, SolverResults, classify_run,
)


def read_step(path):
    """Read numeric nodal fields and coordinates without inventing a unit system."""
    import numpy as np
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader

    reader = vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(path))
    errors = []
    reader.AddObserver("ErrorEvent", lambda *_: errors.append(True))
    reader.Update()
    grid = reader.GetOutput()
    if errors or reader.GetErrorCode() or not grid.GetNumberOfPoints() or not grid.GetNumberOfCells():
        raise SolverError(f"Invalid or empty grid in {path}")
    xyz = vtk_to_numpy(grid.GetPoints().GetData()).copy()
    if not np.isfinite(xyz).all():
        raise SolverError("Nonfinite coordinates")
    data = grid.GetPointData()
    fields = {}
    for i in range(data.GetNumberOfArrays()):
        array = data.GetArray(i)
        if array is None:
            continue
        key = array.GetName()
        if key == "displacements":
            key = "displacement"
        values = vtk_to_numpy(array).copy()
        if not key or key in fields or len(values) != len(xyz) or not np.isfinite(values).all():
            raise SolverError(f"Invalid nodal field {key!r}")
        fields[key] = values
    if not fields:
        raise SolverError("No numeric point fields")
    return xyz, fields, grid.GetNumberOfCells()


class _DeckBackend(ExternalSolver):
    divergence_markers = (r"(?i)failed to converge|did not converge|divergence detected",)

    def __init__(self, workdir=None, *, executable=None, log_name="solver.log"):
        super().__init__(workdir, log_name=log_name)
        self.executable = str(executable or self.kind)

    def _requirements(self):
        exe = shutil.which(self.executable)
        yield Requirement(EXECUTABLE, self.name, bool(exe), str(Path(exe).resolve()) if exe else "missing",
                          "Install the jjcremmers release or set executable")
        yield Requirement(MODULE, "vtk", importlib.util.find_spec("vtkmodules") is not None,
                          fix="Install vtk to import VTU fields")
        if exe:
            def version():
                info = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=10, check=True)
                match = re.search(self.version_pattern, info.stdout + info.stderr)
                if not match:
                    raise ValueError("Unexpected solver distribution")
                return True, match.group(1), ""
            yield self._probe(VERSION, self.name, version, fix="Use the jjcremmers CLI with --version")

    def _fresh(self):
        if self.handle is not None or any(self.workdir.glob("*.pvd")) or any(self.workdir.glob("*.vtu")):
            raise CaseUnsupported("Stage inputs in a new directory without old PVD/VTU results")

    def prepare(self, case):
        self._require_case_supported(case, physics=(OPAQUE,))
        path = Path(case.source or "").resolve()
        if (not path.is_file() or path.parent != self.workdir.resolve() or path.suffix != ".pro"
                or path.name.startswith("-") or path == self.log_path.resolve()):
            raise CaseUnsupported("Provide a staged .pro file in workdir")
        self._fresh()
        self.deck = path
        self.case = case
        return self.workdir

    def _start(self, timeout):
        self._fresh()
        exe = self.check_environment().raise_if_missing().executable
        argv = [exe, self.deck.name]
        return RunHandle.new(self.name, self.workdir, argv=argv, log_path=self.log_path,
                             process=self._spawn(argv))

    def _steps(self):
        index = self.deck.with_suffix(".pvd")
        if index.is_symlink():
            raise SolverError("Expected a local PVD")
        rows = []
        for item in ElementTree.parse(index).findall("./Collection/DataSet"):
            filename = item.get("file", "")
            path = index.parent / filename
            time = float(item.get("timestep", "nan"))
            if (filename != path.name or path.suffix != ".vtu" or path.is_symlink() or not path.is_file()
                    or not path.stat().st_size or not math.isfinite(time) or item.get("part", "0") != "0"
                    or (rows and time <= rows[-1][0])):
                raise SolverError("Expected local single-part VTUs in increasing time order")
            rows.append((time, path))
        if not rows:
            raise SolverError("Empty PVD")
        return rows

    def _classify(self, handle, returncode):
        log = handle.read_log()
        verdict = classify_run(backend=self.name, log=log, returncode=returncode,
                               converged=self.converged_markers, divergence=self.divergence_markers,
                               version=self._known_version(), elapsed_s=handle.elapsed_s)
        if not verdict.ok:
            return verdict
        try:
            steps = self._steps()
            self._last = read_step(steps[-1][1])
            self._series = steps
            return verdict
        except (OSError, ElementTree.ParseError, ValueError, SolverError) as exc:
            evidence = {f"valid PVD/VTU ({exc})": False}
        return classify_run(backend=self.name, log=log, returncode=returncode,
                            converged=self.converged_markers, divergence=self.divergence_markers,
                            artefacts=evidence, version=self._known_version(), elapsed_s=handle.elapsed_s)

    def _results(self):
        xyz, fields, cells = self._last
        return SolverResults(backend=self.name, version=self._known_version(), fields=fields,
                             coords=dict(zip("xyz", xyz.T)),
                             scalars={"nodes": len(xyz), "cells": cells, "last_time": self._series[-1][0]},
                             provenance={"deck": str(self.deck),
                                         "steps": [(t, str(file)) for t, file in self._series]})


class PyFEMBackend(_DeckBackend):
    name = kind = "pyfem"
    version_pattern = r"(?im)^PyFEM\s+(\d{4}\.\d+)"
    converged_markers = (r"(?i)PyFem analysis terminated successfully",)


class DawnBackend(_DeckBackend):
    name = kind = "dawn"
    version_pattern = r"(?im)^Dawn\s*:\s*(\d{4}\.\d+)"
    converged_markers = (r"Shutdown phase completed successfully",)
