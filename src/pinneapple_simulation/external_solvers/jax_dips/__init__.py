"""Optional JAX-DIPS passive mathematical interface reference.

The optional scientific worker runs in a separate CPU interpreter. No
installation, download, surrogate fallback or core dependency changes.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


class JAXDIPSUnavailable(RuntimeError):
    """The pinned native runtime did not produce the required evidence."""


def _verification(rows):
    from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

    def check(name, value, tolerance):
        return SurrogateGateResult(
            name, bool(np.isfinite(value) and value <= tolerance), float(value), float(tolerance)
        )

    gates = []
    for row in rows:
        prefix = f"grid{row['n']}"
        gates.append(check(prefix + ".interior_narrowband_rms", max(row["band_rms"]), 0.025))
        gates.append(check(prefix + ".area_relative_error", row["max_relative_area_error"], 0.15))
        gates.append(
            check(prefix + ".volume_relative_error", row["max_relative_volume_error"], 0.15)
        )
        gates.append(check(prefix + ".volume_drift", row["relative_volume_drift"], 0.05))
        gates.append(
            check(
                prefix + ".prescribed_radial_flux_identity",
                row["analytic_flux_identity_relative"],
                0.10,
            )
        )
    gates.append(check("fine.area_relative_error", rows[-1]["max_relative_area_error"], 0.05))
    gates.append(check("fine.volume_relative_error", rows[-1]["max_relative_volume_error"], 0.05))
    gates.append(
        check(
            "space_time.band_error_ratio",
            rows[-1]["band_rms"][-1] / max(rows[0]["band_rms"][-1], 1e-15),
            0.7,
        )
    )
    gates.append(
        SurrogateGateResult("physical_experiment", None, detail="Mathematical transport only")
    )
    gates.append(
        SurrogateGateResult(
            "poisson_or_fluid_momentum", None, detail="No elliptic or Navier-Stokes solve"
        )
    )
    gates.append(SurrogateGateResult("learned_surrogate", None, detail="No training"))
    return {
        "status": "REJECT" if any(g.passed is False for g in gates) else "REVIEW",
        "gates": [g.to_dict() for g in gates],
    }


def run_jax_dips_reference(output_dir, *, checkout, python=sys.executable, timeout=600):
    """Run pinned upstream JAX-DIPS passive 3D interface and actual native quadrature."""
    if checkout is None or timeout <= 0 or timeout > 1800:
        raise ValueError("exact source checkout and bounded positive timeout are required")
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    executable = os.fspath(python)
    if os.sep in executable:
        executable = os.path.abspath(executable)
    worker = Path(__file__).with_name("_worker.py")
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.update(
        JAX_PLATFORMS="cpu",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        XLA_FLAGS="--xla_cpu_multi_thread_eigen=false",
    )
    try:
        result = subprocess.run(
            [
                executable,
                str(worker),
                "--out",
                str(out),
                "--checkout",
                str(Path(checkout).resolve()),
            ],
            cwd=out,
            env=env,
            timeout=timeout,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        (out / "worker.log").write_text(str(exc))
        raise JAXDIPSUnavailable(f"runtime unavailable; see {out / 'worker.log'}") from exc
    (out / "worker.log").write_text(result.stdout + "\n" + result.stderr)
    if result.returncode:
        raise JAXDIPSUnavailable(f"native worker failed; see {out / 'worker.log'}")
    report_path = out / "report.json"
    try:
        report = json.loads(report_path.read_text())
        rows = report["levels"]
        if (
            report["backend"] != "JAX-DIPS"
            or report["native"] is not True
            or [r["n"] for r in rows] != [17, 25, 33]
        ):
            raise ValueError("incomplete native result")
        for row in rows:
            n = row["n"]
            with np.load(out / f"interface_{n}.npz", allow_pickle=False) as a:
                if a["coordinates"].shape != (n**3, 3) or a["phi"].shape != (3, n**3):
                    raise ValueError("native shape mismatch")
                for k in ("coordinates", "phi", "exact_phi", "cell_area", "cell_volume"):
                    if not np.isfinite(a[k]).all():
                        raise ValueError("nonfinite native arrays")
                if not np.allclose(a["cell_volume"].sum(axis=1), row["volume"]) or not np.allclose(
                    a["cell_area"].sum(axis=1), row["area"]
                ):
                    raise ValueError("native quadrature ledger mismatch")
        report["verification"] = _verification(rows)
        report["artifacts"] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(out.glob("*"))
            if p.is_file() and p != report_path
        }
    except (KeyError, ValueError, TypeError, OSError) as exc:
        raise JAXDIPSUnavailable("missing or invalid native result") from exc
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


__all__ = ["JAXDIPSUnavailable", "run_jax_dips_reference"]
