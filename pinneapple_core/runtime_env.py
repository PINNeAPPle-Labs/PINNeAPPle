"""Which shared libraries this process has loaded, and the conflicts that kill it.

The one that matters in practice is OpenMP. A wheel that bundles its own
``libomp`` (PyTorch ships one on macOS) and a wheel that links the system one
(XGBoost's macOS wheel links Homebrew's) can both be loaded into the same
process and stay quiet. The first time each one is asked for a thread team,
the process dies with ``Fatal Python error: Segmentation fault`` -- no Python
frame, no exception, and the message names neither library. Measured here::

    import torch
    import xgboost, numpy as np
    xgboost.XGBRegressor().fit(X, y)        # segfault, exit 139
    # reversed order (xgboost first, torch after) runs fine
    # same order with OMP_NUM_THREADS=1 in the environment runs fine

There is nothing to catch, so the check has to run *before* the call that
dies. :func:`check_openmp` does that and raises :class:`OpenMPConflict`
naming the runtimes the process is holding::

    from pinneapple_core.runtime_env import check_openmp

    import xgboost
    check_openmp("xgboost")     # raises before the fit, instead of a bare crash

:func:`loaded_libraries` and :func:`openmp_runtimes` are the same information
for a log line or a bug report.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import os
import re
import sys

__all__ = ["OpenMPConflict", "check_openmp", "loaded_libraries", "openmp_runtimes"]

# libomp (LLVM, and PyTorch's bundled copy), libiomp5 (Intel), libgomp (GCC),
# libompd (the debug build). Matched on the file name, not the whole path.
_OPENMP_NAME = re.compile(r"^lib(?:omp|ompd|iomp5|gomp)\b", re.IGNORECASE)

_DYLD_SYMBOLS = None


def _dyld() -> tuple:
    """The two dyld functions that enumerate loaded images, bound once."""
    global _DYLD_SYMBOLS
    if _DYLD_SYMBOLS is None:
        path = ctypes.util.find_library("System") or "/usr/lib/libSystem.dylib"
        lib = ctypes.CDLL(path)
        count = lib._dyld_image_count
        count.restype = ctypes.c_uint32
        count.argtypes = []
        name = lib._dyld_get_image_name
        name.restype = ctypes.c_char_p
        name.argtypes = [ctypes.c_uint32]
        _DYLD_SYMBOLS = (count, name)
    return _DYLD_SYMBOLS


def _darwin_images() -> list[str]:
    count, name = _dyld()
    out = []
    for index in range(count()):
        raw = name(index)
        if raw:
            out.append(raw.decode("utf-8", "replace"))
    return out


def _linux_shared_objects(maps_path: str = "/proc/self/maps") -> list[str]:
    paths: dict[str, None] = {}
    try:
        with open(maps_path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                for token in line.split():
                    if token.startswith("/") and ".so" in token:
                        paths[token] = None
    except OSError:
        return []
    return list(paths)


def loaded_libraries(pattern: str | None = None) -> list[str]:
    """The shared libraries this process has mapped, in load order.

    ``pattern`` keeps only the paths containing it, case-insensitively.
    Empty on platforms without a readable image list (Windows); this is a
    diagnostic, so an empty answer means "cannot tell", never "none loaded".
    """
    if sys.platform == "darwin":
        images = _darwin_images()
    elif sys.platform.startswith("linux"):
        images = _linux_shared_objects()
    else:
        images = []
    if pattern is not None:
        needle = pattern.lower()
        images = [path for path in images if needle in path.lower()]
    return images


def openmp_runtimes() -> list[str]:
    """The distinct OpenMP runtime libraries mapped into this process.

    Symlinks and ``@rpath`` copies of the same file count once (compared by
    resolved path): two paths to one runtime is not a conflict.
    """
    seen: dict[str, str] = {}
    for path in loaded_libraries():
        if _OPENMP_NAME.match(os.path.basename(path)):
            seen.setdefault(os.path.realpath(path), path)
    return list(seen.values())


class OpenMPConflict(RuntimeError):
    """Two OpenMP runtimes are loaded; the next parallel region aborts the process.

    Raised instead of letting the library crash the interpreter, because the
    crash carries no information: it arrives as a bare segmentation fault in
    whichever thread touches OpenMP first.
    """

    def __init__(self, runtimes: list[str], context: str = ""):
        self.runtimes = list(runtimes)
        self.context = context
        who = context or "this call"
        listing = "\n".join(f"  - {path}" for path in self.runtimes)
        super().__init__(
            f"{who} would run in a process holding {len(self.runtimes)} OpenMP runtimes:\n"
            f"{listing}\n"
            "The first parallel region in such a process segfaults the interpreter, with no "
            "Python traceback. Do the work in a process that loads only one of them, or set "
            "OMP_NUM_THREADS=1 so libomp never creates a thread team. "
            "See pinneapple_core.runtime_env."
        )


#: Platforms on which two OpenMP runtimes abort the process. Only macOS is
#: listed because that is where it was measured. On Linux the copies usually
#: coexist -- gcc's ``libgomp`` is loaded by both torch and the XGBoost wheel --
#: so refusing there would break setups that work. The count is still reported
#: by :func:`openmp_runtimes` for a log line.
_CONFLICT_PLATFORMS = ("darwin",)


def _runtimes_inside(module_name: str, runtimes: list[str]) -> list[str]:
    """The runtimes shipped *inside* an installed distribution (torch's own)."""
    module = sys.modules.get(module_name)
    location = getattr(module, "__file__", None)
    if not location:
        return []
    root = os.path.realpath(os.path.dirname(location)) + os.sep
    return [path for path in runtimes if os.path.realpath(path).startswith(root)]


def check_openmp(context: str = "") -> None:
    """Raise :class:`OpenMPConflict` where two OpenMP runtimes would crash the process.

    Call it after importing the library that brings the second runtime and
    before the call that would start a parallel region.

    The rule is narrower than "two runtimes", because two is not itself the
    problem, and narrower still than "torch's runtime plus one", because the
    order they are loaded in decides it. Measured on this machine (CPython
    3.11, torch 2.15, xgboost 3.2, sklearn 1.9, macOS arm64)::

        torch's libomp loaded first, the Homebrew one after   segfault, exit 139
        the Homebrew one first, torch's after                 fits normally
        sklearn's libomp plus the same Homebrew one           fits normally

    So the case worth refusing is torch's *bundled* runtime already in the
    process when a second one arrives -- which is exactly what
    :func:`openmp_runtimes` order (the loader's own) can tell. On platforms
    where the copies are harmless the call returns without raising.
    """
    if sys.platform not in _CONFLICT_PLATFORMS:
        return
    runtimes = openmp_runtimes()
    if len(runtimes) < 2 or not _runtimes_inside("torch", runtimes):
        return
    # Already sorted by load order: the crash needs torch's runtime to have been the first one.
    order = {path: index for index, path in enumerate(runtimes)}
    first_of_others = min((order[path] for path in runtimes if path not in _runtimes_inside("torch", runtimes)),
                          default=len(runtimes))
    earliest_torch = min(order[path] for path in _runtimes_inside("torch", runtimes))
    if earliest_torch < first_of_others:
        raise OpenMPConflict(runtimes, context)
