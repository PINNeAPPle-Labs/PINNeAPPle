"""Experimental LS-DYNA interoperability; no solver binaries distributed."""
from pathlib import Path
import subprocess
import math
from numbers import Integral, Real
import shutil
import hashlib
import json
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
