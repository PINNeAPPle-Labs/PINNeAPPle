"""Micro-macro consistency: the energy a representative volume passes to the macro scale, and the bounds it must obey.

Two-scale models fail in ways a single-scale check cannot see. A surrogate for a representative volume element (RVE)
can be accurate on every micro-point it was trained on and still hand the macro solver an effective stiffness that
breaks the energy balance between the scales, or that falls outside the range any mixture of the phases can produce.
Both are cheap to check and neither needs the RVE model to be opened up.

* :func:`hill_mandel` -- the Hill--Mandel condition, ``<sigma : eps> = <sigma> : <eps>``. It says the average of the
  micro-scale work equals the work of the macro-scale averages. A model that homogenises stress and strain separately
  and inconsistently breaks it, and the residual is the size of the inconsistency.
* :func:`bounds` -- an effective property has to sit between the Reuss (equal stress) and Voigt (equal strain)
  averages of the phases. Anything outside is not a stiff composite, it is an arithmetic error or a model that
  invents stiffness.
* :func:`multiscale_report` -- both, in one report, for a homogenised result.

Scalars for the bounds, because "the effective modulus" is what an engineer signs; the tensor version would need a
definite-ordering test that is a different, larger check.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .check_record import CheckReport, CheckResult
from .findings import FAIL, NOT_RUN, PASS
from .thermodynamics import DEFAULT_TOL, double_dot

__all__ = ["hill_mandel", "voigt_reuss", "bounds", "multiscale_report"]


def _weights(n: int, weights: Sequence[float] | None) -> np.ndarray:
    w = np.ones(n) / n if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (n,):
        raise ValueError(f"weights must have {n} entries, got {w.shape}")
    if np.any(w < 0) or not np.isclose(float(np.sum(w)), 1.0, atol=1e-9):
        raise ValueError("weights must be non-negative and sum to 1 (they are volume fractions)")
    return w


def hill_mandel(micro_strain: object, micro_stress: object, macro_strain: object, macro_stress: object, *,
                weights: Sequence[float] | None = None, tol: float = DEFAULT_TOL) -> CheckResult:
    """``<sigma : eps> = <sigma> : <eps>`` over the micro states of the volume.

    Both sides in the same units and per unit volume. The residual is reported relative to the mean magnitude of the
    micro-scale work, so it reads as a fraction of the quantity being balanced.
    """
    strain = np.asarray(micro_strain, dtype=float)
    stress = np.asarray(micro_stress, dtype=float)
    if strain.shape != stress.shape or strain.ndim != 3 or strain.shape[1:] != (3, 3):
        raise ValueError(f"micro states must both be (n, 3, 3), got {strain.shape} and {stress.shape}")
    w = _weights(len(strain), weights)
    macro_e = np.asarray(macro_strain, dtype=float)
    macro_s = np.asarray(macro_stress, dtype=float)
    if macro_e.shape != (3, 3) or macro_s.shape != (3, 3):
        raise ValueError("macro strain and stress must both be (3, 3)")

    micro_work = float(np.sum(w * double_dot(strain, stress)))
    macro_work = float(double_dot(macro_e[None], macro_s[None])[0])
    scale = max(abs(micro_work), abs(macro_work), 1e-30)
    error = abs(micro_work - macro_work) / scale
    if scale <= 1e-30:
        return CheckResult("Hill-Mandel energy consistency", NOT_RUN,
                           message="the micro and macro work are both zero: nothing to balance")
    homogenised_e = np.einsum("n,nij->ij", w, strain)
    homogenised_s = np.einsum("n,nij->ij", w, stress)
    mismatch = max(float(np.max(np.abs(homogenised_e - macro_e))), float(np.max(np.abs(homogenised_s - macro_s))))
    status = PASS if error <= tol else FAIL
    return CheckResult("Hill-Mandel energy consistency", status, value=error, threshold=tol,
                       message=(f"micro work {micro_work:.6g} against macro work {macro_work:.6g}; the declared macro "
                                f"averages differ from the weighted micro averages by up to {mismatch:.3g}"))


def voigt_reuss(phase_values: Sequence[float], volumes: Sequence[float]) -> tuple[float, float]:
    """The Voigt (arithmetic, equal strain) and Reuss (harmonic, equal stress) averages of a scalar property."""
    values = np.asarray(phase_values, dtype=float)
    volume = np.asarray(volumes, dtype=float)
    if values.shape != volume.shape or values.ndim != 1 or values.size == 0:
        raise ValueError("phase values and volumes must be one-dimensional and of equal length")
    if np.any(volume <= 0) or np.any(values <= 0):
        raise ValueError("volumes and properties must be positive")
    fractions = volume / np.sum(volume)
    voigt = float(np.sum(fractions * values))
    reuss = float(1.0 / np.sum(fractions / values))
    return voigt, reuss


def bounds(effective: float, *, phases: Sequence[float], volumes: Sequence[float],
           tol: float = DEFAULT_TOL) -> CheckResult:
    """The effective property sits between Reuss and Voigt, up to ``tol`` (relative to the Voigt value)."""
    voigt, reuss = voigt_reuss(phases, volumes)
    width = max(voigt, 1e-30)
    below = (reuss - effective) / width
    above = (effective - voigt) / width
    worst = max(below, above, 0.0)
    status = PASS if worst <= tol else FAIL
    return CheckResult("effective property within Voigt-Reuss bounds", status, value=worst, threshold=tol,
                       message=(f"effective {effective:.6g} against Reuss {reuss:.6g} and Voigt {voigt:.6g} "
                                f"(outside by {worst:.2%} of the Voigt value)"))


def multiscale_report(*, micro_strain: object, micro_stress: object, macro_strain: object, macro_stress: object,
                      weights: Sequence[float] | None = None, effective: float | None = None,
                      phases: Sequence[float] | None = None, volumes: Sequence[float] | None = None,
                      tol: float = DEFAULT_TOL) -> CheckReport:
    """Energy consistency, and the bounds when the phase data was supplied."""
    results = [hill_mandel(micro_strain, micro_stress, macro_strain, macro_stress, weights=weights, tol=tol)]
    if effective is not None and phases is not None and volumes is not None:
        results.append(bounds(effective, phases=phases, volumes=volumes, tol=tol))
    else:
        results.append(CheckResult("effective property within Voigt-Reuss bounds", NOT_RUN,
                                   message="no effective property or phase data was supplied"))
    return CheckReport.of("Multiscale verification", results,
                          notes=("Hill-Mandel is necessary, not sufficient: it can hold for a volume that is not "
                                 "representative. Nothing here checks that the RVE is large enough.",))
