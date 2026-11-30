"""The one Julia session PINNeAPPle starts, and the environment it runs in (#506).

Every Julia-backed feature in this package goes through here -- the SciML ODE back-end
(:mod:`pinneapple_simulation.julia.ode`), the ModelingToolkit models
(:mod:`pinneapple_simulation.julia.modelingtoolkit`) and the CFD solvers that follow (#484) -- so Julia is started
once per process, in one pinned environment, instead of each integration setting up its own.

**Lazy.** Importing this module imports nothing heavy and starts nothing: `juliacall` (and with it Julia) is imported
on the first call that needs it, in :func:`session`.

**Pinned.** :data:`SHIPPED_PROJECT` (``pinneapple_simulation/julia/Project.toml``, shipped in the wheel) pins the
Julia packages and their versions. On first use it is copied to a cache directory and ``Pkg.instantiate`` installs
exactly what it names; the resolved ``Manifest.toml`` stays in that cache directory, never in the package: a manifest
resolved on one Julia version and platform is not portable, so the pin that travels with PINNeAPPle is the
``Project.toml`` and the manifest is the record of what this machine actually installed
(:attr:`JuliaSession.manifest`).

**Where.** ``$PINNEAPPLE_JULIA_ENV`` if set (a directory holding a ``Project.toml`` -- point CI's cache there), else
``$XDG_CACHE_HOME/pinneapple/julia-env-<fingerprint>``, else ``~/.cache/pinneapple/julia-env-<fingerprint>``. The
fingerprint is the hash of the shipped ``Project.toml``, so editing the pin gives a fresh environment instead of
silently reusing the old one.

    from pinneapple_simulation.julia import session, julia_available

    julia_available()                       # False, with no side effects, when juliacall is not installed
    jl = session("DifferentialEquations")    # starts Julia, installs the pinned environment on first use
    jl.version                              # "1.13.4"
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pinneapple_core.errors import MissingExtra, install_hint

__all__ = [
    "JuliaNotAvailable",
    "JuliaSession",
    "SHIPPED_PROJECT",
    "environment_dir",
    "julia_available",
    "julia_version",
    "manifest_path",
    "project_requirements",
    "reset_session",
    "session",
]

HERE = Path(__file__).resolve().parent
SHIPPED_PROJECT = HERE / "Project.toml"
"""The pinned Julia environment shipped with PINNeAPPle (``[deps]`` + ``[compat]``)."""

_SESSION: JuliaSession | None = None
_LOCK = threading.RLock()


class JuliaNotAvailable(MissingExtra):
    """Julia cannot be used here (juliacall absent, the runtime missing, or a pinned package unloadable).

    ``missing_extra.MissingExtra``: caught by ``except ImportError``, and the message carries the ``Fix:`` line with
    the command (or the path) that makes Julia available.
    """


# ---------------------------------------------------------------------------------------------- the pinned environment
def project_requirements(project: Path | str | None = None) -> dict[str, str]:
    """``{package: version requirement}`` from the shipped ``Project.toml`` (Python's own ``tomllib``).

    This is what the bridge pins, read without starting Julia, so the tests and ``pinneapple doctor`` can report it.
    """
    import tomllib

    path = Path(project or SHIPPED_PROJECT)
    with open(path, "rb") as f:
        data = tomllib.load(f)
    deps = data.get("deps", {})
    compat = data.get("compat", {})
    return {name: compat.get(name, "") for name in deps}


def _cache_root() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return Path(base) / "pinneapple"


def environment_dir(project: Path | str | None = None) -> Path:
    """Where the instantiated environment lives: ``$PINNEAPPLE_JULIA_ENV``, else the cache directory for this pin."""
    override = os.environ.get("PINNEAPPLE_JULIA_ENV")
    if override:
        return Path(override).expanduser()
    path = Path(project or SHIPPED_PROJECT)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    return _cache_root() / f"julia-env-{digest}"


def manifest_path(project: Path | str | None = None) -> Path:
    """The ``Manifest.toml`` Pkg resolved in :func:`environment_dir` (it exists after the first successful start)."""
    return environment_dir(project) / "Manifest.toml"


# ---------------------------------------------------------------------------------------------- availability
def julia_available(*packages: str) -> bool:
    """True when ``juliacall`` imports, Julia starts and every name in ``packages`` can be loaded.

    Answers False instead of raising, and starts nothing until the first question needs splitting: an absent
    ``juliacall`` is answered without importing Julia, and a package question is answered by loading it (which
    installs nothing -- a package that is not in the pinned environment is reported as missing).
    """
    try:
        import juliacall  # noqa: F401
    except Exception:                                             # noqa: BLE001 - availability probe
        return False
    if not packages:
        return True
    try:
        jl = session()
        return all(jl.loaded(name) for name in packages)
    except JuliaNotAvailable:
        return False
    except Exception:                                             # noqa: BLE001 - a Julia that crashes is not available
        return False


def julia_version() -> str:
    """The Julia version the session runs (starts Julia), or :class:`JuliaNotAvailable` with the fix."""
    return session().version


# ---------------------------------------------------------------------------------------------- the session
@dataclass
class JuliaSession:
    """One Julia process, reached through ``juliacall``, with PINNeAPPle's pinned environment on its load path."""

    jl: Any
    environment: Path
    version: str
    _loaded: dict[str, Any] = field(default_factory=dict, repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    # -- packages ---------------------------------------------------------------------------------
    def loaded(self, name: str) -> bool:
        """True when ``name`` is a package of the pinned environment (imported here if it was not yet)."""
        return self.load(name) is not None

    def load(self, name: str) -> Any:
        """``using <name>`` in the pinned environment and return the Julia module (idempotent)."""
        with self._lock:
            if name in self._loaded:
                return self._loaded[name]
            from juliacall import JuliaError

            try:
                module = self.jl.seval(f"import {name}; {name}")
            except JuliaError as exc:
                raise JuliaNotAvailable(
                    f"Julia package {name!r} is not installed in {self.environment}: {exc}",
                    fix=f"add it to pinneapple_simulation/julia/Project.toml (or run `julia "
                        f"--project={self.environment} -e 'using Pkg; Pkg.add({json.dumps(name)})'`), then call "
                        f"pinneapple_simulation.julia.reset_session()",
                ) from None
            self._loaded[name] = module
            return module

    # -- code --------------------------------------------------------------------------------------
    def eval(self, code: str) -> Any:
        """Evaluate Julia source in ``Main`` and return the result (converted by PythonCall)."""
        return self.jl.seval(code)

    def call(self, function: Any, *args: Any, **kwargs: Any) -> Any:
        """Call a Julia function (as returned by :meth:`eval` or :meth:`load`) and return its Python value."""
        return function(*args, **kwargs)

    # -- what got installed --------------------------------------------------------------------------
    @property
    def manifest(self) -> Path:
        """The ``Manifest.toml`` of the environment this session instantiated."""
        return self.environment / "Manifest.toml"

    def resolved_versions(self) -> dict[str, str]:
        """``{package: version}`` the environment resolved, read from its ``Manifest.toml`` (empty before it exists).

        A manifest writes each entry as ``[[deps.X]]``, which TOML reads as a one-element list of tables, and an older
        ``pkg`` wrote ``[deps.X]``, a table: both forms are read, so the report does not depend on the manifest version.
        """
        import tomllib

        path = self.manifest
        if not path.is_file():
            return {}
        with open(path, "rb") as f:
            manifest = tomllib.load(f)
        out: dict[str, str] = {}
        for name, entry in manifest.get("deps", {}).items():
            if isinstance(entry, list):                             # [[deps.X]]: the entry is the first table
                entry = entry[0] if entry else {}
            if isinstance(entry, dict):
                out[name] = str(entry.get("version", ""))
        return out

    def __repr__(self) -> str:                                    # pragma: no cover - display only
        return f"JuliaSession(version={self.version!r}, environment={str(self.environment)!r})"


def _prepare_environment(jl: Any, project: Path, environment: Path, *, progress: bool = True) -> None:
    """Copy the shipped pin into ``environment`` and let ``Pkg`` install exactly what it names."""
    import shutil

    environment.mkdir(parents=True, exist_ok=True)
    target = environment / "Project.toml"
    if not target.is_file() or target.read_bytes() != project.read_bytes():
        shutil.copyfile(project, target)
    requirements = project_requirements(project)
    if progress:
        pinned = ", ".join(f"{name} {req}" if req else name for name, req in requirements.items())
        print(f"pinneapple: Julia environment {environment} (pinned: {pinned}); installing what is missing, "
              f"this is a one-time download", flush=True)
    # `using X` must find the packages of this environment while PythonCall's own project stays active: the
    # environment is instantiated and then goes on the load path -- it does not stay the active project, or the
    # bridge's own `using PythonCall` would fail (juliacall's project is what provides it).
    jl.seval(f"import Pkg; _prev = Base.active_project(); Pkg.activate({json.dumps(str(environment))}); "
             "Pkg.instantiate(); Pkg.activate(_prev)")
    jl.seval(f"e = {json.dumps(str(environment))}; e in LOAD_PATH || pushfirst!(LOAD_PATH, e)")


def _start(*, progress: bool = True) -> JuliaSession:
    try:
        from juliacall import Main as jl
    except ImportError as exc:
        raise JuliaNotAvailable(
            f"the Julia bridge needs the juliacall package, which is not installed ({exc}).",
            fix=f"{install_hint('julia', 'juliacall')} -- juliacall downloads Julia itself on first use; set "
                f"JULIA_DEPOT_PATH to choose where its packages live",
        ) from None
    except Exception as exc:                                      # noqa: BLE001 - Julia itself failed to start
        raise JuliaNotAvailable(
            f"Julia could not be started through juliacall: {type(exc).__name__}: {exc}",
            fix="juliacall downloads Julia on first use; on a machine without network access install Julia >= 1.10 "
                "and point juliapkg at it (PYTHON_JULIACALL_EXE / PYTHON_JULIACALL_PROJECT, or `python -m juliapkg "
                "status`), then retry",
        ) from None

    environment = environment_dir()
    _prepare_environment(jl, SHIPPED_PROJECT, environment, progress=progress)
    version = str(jl.seval("string(VERSION)"))
    return JuliaSession(jl=jl, environment=environment, version=version)


def session(*packages: str) -> JuliaSession:
    """The process-wide Julia session, started on the first call; ``packages`` are loaded before returning.

        jl = session("DifferentialEquations")     # starts Julia once, then `using DifferentialEquations`
    """
    global _SESSION
    with _LOCK:
        if _SESSION is None:
            _SESSION = _start()
        current = _SESSION
    for name in packages:
        current.load(name)
    return current


def reset_session() -> None:
    """Forget the session (the next :func:`session` starts a fresh check). Julia itself stays loaded in the process."""
    global _SESSION
    with _LOCK:
        _SESSION = None
