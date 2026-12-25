"""Optional isolated JAX particle reference bridges.

No JAX import in the host process; no automatic installation, data download,
fallback solver, accelerator/hardware or GPU performance claims.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


class JAXParticleUnavailable(RuntimeError):
    """The requested upstream runtime or case did not execute."""


def _gate(name, value, threshold):
    from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

    return SurrogateGateResult(
        name, bool(np.isfinite(value) and value <= threshold), float(value), float(threshold)
    )


def _verify(report, backend):
    from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

    rows = report["levels"]
    if len(rows) != 3 or report.get("native") is not True:
        raise ValueError("incomplete native result")
    gates = []
    if backend == "md":
        for row in rows:
            prefix = f"md.{row['steps']}"
            for metric, tol in (
                ("max_position_error", 1e-3),
                ("max_force_error", 1e-11),
                ("energy_relative_drift", 1e-3),
                ("max_momentum", 1e-11),
                ("max_center_of_mass", 1e-11),
            ):
                gates.append(_gate(f"{prefix}.{metric}", row[metric], tol))
        for i in (0, 1):
            gates.append(
                _gate(
                    f"md.position_refinement.{i}",
                    rows[i + 1]["max_position_error"] / rows[i]["max_position_error"],
                    0.35,
                )
            )
    else:
        for row in rows:
            prefix = f"sph.{row['n']}"
            gates.append(_gate(prefix + ".mass", row["mass_relative_change"], 1e-12))
            gates.append(_gate(prefix + ".momentum", row["maximum_momentum_norm"], 1e-8))
            gates.append(
                _gate(prefix + ".periodic_bounds", row["max_periodic_coordinate_violation"], 1e-12)
            )
            gates.append(
                _gate(
                    prefix + ".density_variation",
                    max(abs(row["density_min"] - 1), abs(row["density_max"] - 1)),
                    0.1,
                )
            )
            gates.append(
                _gate(
                    prefix + ".velocity_l2_vs_incompressible",
                    max(row["relative_velocity_l2"]),
                    0.25,
                )
            )
    gates.append(
        SurrogateGateResult(
            "measured_experiment", None, detail="Mathematical reference, no experimental data"
        )
    )
    gates.append(SurrogateGateResult("learned_surrogate", None, detail="No model training"))
    return {
        "status": "REJECT" if any(g.passed is False for g in gates) else "REVIEW",
        "gates": [g.to_dict() for g in gates],
    }


def _run(backend, output_dir, python, checkout=None, timeout=600):
    out = Path(output_dir).resolve()
    if backend == "sph" and checkout is None:
        raise ValueError("an exact official JAX-SPH checkout is required")
    if timeout <= 0 or timeout > 1800:
        raise ValueError("timeout must be in (0,1800]")
    out.mkdir(parents=True, exist_ok=False)
    worker = Path(__file__).with_name("_worker.py")
    executable = os.fspath(python)
    if os.sep in executable:
        executable = os.path.abspath(executable)
    argv = [executable, str(worker), backend, str(out)]
    if checkout is not None:
        argv += ["--checkout", str(Path(checkout).resolve())]
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.update(
        JAX_PLATFORMS="cpu",
        JAX_ENABLE_X64="true",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        XLA_FLAGS="--xla_cpu_multi_thread_eigen=false",
    )
    try:
        # Preserve the venv symlink path: resolving the binary itself may bypass venv activation.
        result = subprocess.run(
            argv, capture_output=True, text=True, env=env, timeout=timeout, cwd=out
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        (out / "worker.log").write_text(str(exc))
        raise JAXParticleUnavailable(
            f"{backend} runtime unavailable; see {out / 'worker.log'}"
        ) from exc
    (out / "worker.log").write_text(result.stdout + "\n" + result.stderr)
    if result.returncode != 0:
        raise JAXParticleUnavailable(f"{backend} native worker failed; see {out / 'worker.log'}")
    report_path = out / "report.json"
    if not report_path.is_file():
        raise JAXParticleUnavailable("native worker reported no result")
    try:
        report = json.loads(report_path.read_text())
        if report.get("backend") != {"md": "JAX-MD", "sph": "JAX-SPH"}[backend]:
            raise ValueError("backend mismatch")
        fields = sorted(out.rglob("*.npz"))
        if len(fields) != 3:
            raise ValueError("incomplete native artifact set")
        for field in fields:
            with np.load(field, allow_pickle=False) as arrays:
                if not arrays.files or not all(np.isfinite(arrays[k]).all() for k in arrays.files):
                    raise ValueError("nonfinite or empty field archive")
        report["verification"] = _verify(report, backend)
        report["artifacts"] = {
            str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(out.rglob("*"))
            if p.is_file() and p != report_path
        }
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise JAXParticleUnavailable(
            "invalid native report; see preserved artifact directory"
        ) from exc
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def run_jax_md_reference(output_dir, *, python=sys.executable, timeout=600):
    """Run upstream JAX-MD velocity-Verlet on the inert mathematical spring pair."""
    return _run("md", output_dir, python, timeout=timeout)


def run_jax_sph_reference(output_dir, *, checkout, python=sys.executable, timeout=600):
    """Run pinned JAX-SPH's actual native periodic Taylor-Green example."""
    return _run("sph", output_dir, python, checkout=checkout, timeout=timeout)


__all__ = ["JAXParticleUnavailable", "run_jax_md_reference", "run_jax_sph_reference"]
