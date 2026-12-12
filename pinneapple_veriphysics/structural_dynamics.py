"""Structural-dynamics verification: is this response a solution of its equation of motion, and how far from the references?

The question a vibration result has to answer before anyone quotes it is not "did the network converge" but *is this
displacement, velocity and acceleration triple consistent with* ``M u'' + C u' + K u = F(t)``, *and how far is it from a
method that is not the one that produced it*. This module asks that, in the vocabulary the rest of VeriPhysics already
uses (:class:`~.check_record.CheckResult` / :class:`~.check_record.CheckReport`), and it runs the same checks on a PINN,
a surrogate, a Newmark integration or a measured signal -- the entity's type decides which checks can run, not the
question.

The checks, and what each one can and cannot see
------------------------------------------------
=================================  ==================================================================================
equation of motion                 ``max|M a + C v + K u - F|`` over the largest force term: the one check that needs all
                                   three channels, and the one a network with a good loss can still fail on held-out time
energy balance                     ``dE/dt - (F v - C v^2)``, in watts. **Not independent evidence**: for this equation it
                                   is the residual weighted by the velocity (see the derivation in
                                   :mod:`pinneapple_physics.mechanical.mass_spring_damper`), and it vanishes where the
                                   velocity does. It is reported because it is what an engineer reads, and the report says
                                   so instead of counting two checks where there is one
passivity                          the mechanical energy of a passive system must not grow; a response whose energy
                                   rises is wrong whatever its residual says
reference agreement                relative L2 against an independent method (Runge-Kutta, Newmark-beta, modal
                                   superposition, a measurement): the only check that measures the *solution*, not the
                                   equation
frequency agreement                the damped frequency read from the zero crossings of both signals
amplitude and phase                peak ratio, and the phase lag from the cross-correlation, resolved only to one grid
                                   step (the report says when the grid cannot resolve the criterion)
identification                     whether the parameters the inverse problem recovered are identifiable at all, when an
                                   identification result is handed over -- the check that would have caught "three
                                   confident intervals for a pair the data only see as a ratio"

What this module does not do
----------------------------
It does not decide that a model is correct, and it does not invent a threshold: every criterion comes from
:class:`StructuralCriteria`, whose defaults are the ones written down here as examples of a development policy, not
universal engineering limits. A check whose input is missing is ``not run``, never a pass, and it lowers the coverage of
the report -- which is the number a reviewer should read first.

References
----------
* ASME V&V 20-2009, *Standard for Verification and Validation in Computational Fluid Dynamics and Heat Transfer* -- the
  comparison-error and validation-uncertainty convention this report follows in spirit.
* Roache, P.J., *Verification and Validation in Computational Science and Engineering*, Hermosa, 1998 -- why a numerical
  result is compared with a *different* method and not with itself.
* Oberkampf, W.L. and Roy, C.J., *Verification and Validation in Scientific Computing*, Cambridge University Press, 2010,
  ch. 8 -- the reading of a validation comparison as evidence, with its scope.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from pinneapple_physics.metrics import relative_l2

from .check_record import CheckReport, CheckResult
from .evidence_graph import VERDICT_TO_STATUS, Evidence, entity_reference, register_verifier
from .findings import FAIL, NOT_RUN, PASS, WARNING

__all__ = ["StructuralCriteria", "equation_of_motion", "energy_balance", "passivity", "reference_agreement",
           "frequency_agreement", "amplitude_and_phase", "identification_agreement", "verify",
           "evidence_for_component", "evidence_for_chain"]


@dataclass(frozen=True)
class StructuralCriteria:
    """The limits a structural-dynamics response is read against. Defaults are examples of a development policy."""

    residual: float = 1e-3
    """Relative equation-of-motion residual, ``max|M a + C v + K u - F| / scale``."""

    energy_balance: float = 1e-3
    """Relative energy-balance defect, ``max|dE/dt - (F v - C v^2)| / scale`` [dimensionless]."""

    passivity: float = 1e-6
    """Allowed fractional growth of the mechanical energy of a passive system over the window."""

    reference: float = 1e-2
    """Relative L2 of the displacement against the independent reference."""

    frequency: float = 1e-2
    """Relative error of the damped frequency against the reference."""

    amplitude: float = 1e-2
    """Relative error of the peak displacement against the reference."""

    phase_degrees: float = 5.0
    """Phase error against the reference, in degrees, at the reference's dominant frequency."""

    identifiability: float = 0.1
    """Largest relative standard deviation, from the Cramer-Rao bound, accepted for an identified parameter."""

    coupling: float = 1e-6
    """Relative imbalance accepted at a junction between two elements (see :class:`~pinneapple_physics.mechanical.
    multi_dof.NodeCoupling`). Tight because a junction balance is an algebraic identity for an exact response, not a
    discretisation of one."""

    def describe(self) -> dict[str, float]:
        return {"residual": self.residual, "energy_balance": self.energy_balance, "passivity": self.passivity,
                "reference": self.reference, "frequency": self.frequency, "amplitude": self.amplitude,
                "phase_degrees": self.phase_degrees, "identifiability": self.identifiability,
                "coupling": self.coupling}


# --------------------------------------------------------------------------- shape helpers
def _channels(response: Any) -> dict[str, np.ndarray]:
    """``{"displacement"|"velocity"|"acceleration": array (n_t, n_dof)}`` for a Response or an IntegrationResult."""
    out: dict[str, np.ndarray] = {}
    for name in ("displacement", "velocity", "acceleration"):
        a = getattr(response, name, None)
        if a is None:
            continue
        a = np.asarray(a, dtype=float)
        out[name] = a[:, None] if a.ndim == 1 else a
    if "displacement" not in out:
        raise TypeError(f"{type(response).__name__} carries no displacement")
    return out


def _first(response: Any) -> Any:
    """The first degree of freedom as a :class:`~.response.Response`, whatever the container."""
    if hasattr(response, "channel"):
        return response.channel(0)
    return response


def _grid(response: Any) -> np.ndarray:
    return np.asarray(response.t, dtype=float)


def _aligned(a: Any, b: Any) -> bool:
    ta, tb = _grid(a), _grid(b)
    return ta.shape == tb.shape and bool(np.allclose(ta, tb, rtol=0.0, atol=1e-12))


# --------------------------------------------------------------------------- the checks
def equation_of_motion(response: Any, system: Any, *, criterion: float = 1e-3,
                       force: Callable[[Any], Any] | np.ndarray | None = None) -> CheckResult:
    """``max|M a + C v + K u - F(t)|`` divided by the largest force term of the response.

    The response must carry velocity and acceleration as well as displacement: a residual rebuilt from a finite
    difference of ``u`` measures the difference scheme instead, so the check says ``not run`` rather than substituting.
    """
    chans = _channels(response)
    missing = [c for c in ("velocity", "acceleration") if c not in chans]
    if missing:
        return CheckResult("equation of motion", NOT_RUN,
                           message=f"the response carries no {', '.join(missing)}: the residual would have to be "
                                   "rebuilt from a finite difference of the displacement, which measures the "
                                   "difference scheme and not the solution")
    if not hasattr(system, "relative_residual"):
        return CheckResult("equation of motion", NOT_RUN,
                           message=f"{type(system).__name__} cannot produce a residual (expected MassSpringDamper "
                                   "or ChainSystem)")
    value = float(system.relative_residual(response, force=force))
    status = PASS if value <= criterion else FAIL
    return CheckResult("equation of motion", status, value=value, threshold=criterion,
                       message=f"max |M a + C v + K u - F| is {value:.3g} of the largest force term")


def energy_balance(response: Any, system: Any, *, criterion: float = 1e-3,
                   force: Callable[[Any], Any] | np.ndarray | None = None) -> CheckResult:
    """``max|dE/dt - (F v - C v^2)|`` divided by its own scale -- reported, but **not counted as independent**.

    The message says it: the defect is the equation-of-motion residual weighted by the velocity. A reviewer who sees
    both checks pass should read them as one piece of evidence read twice.
    """
    chans = _channels(response)
    missing = [c for c in ("velocity", "acceleration") if c not in chans]
    if missing:
        return CheckResult("energy balance", NOT_RUN,
                           message=f"the response carries no {', '.join(missing)}: dE/dt needs both")
    if not hasattr(system, "relative_energy_defect"):
        return CheckResult("energy balance", NOT_RUN,
                           message=f"{type(system).__name__} cannot produce an energy balance")
    value = float(system.relative_energy_defect(response, force=force))
    status = PASS if value <= criterion else FAIL
    return CheckResult("energy balance", status, value=value, threshold=criterion,
                       message=(f"max |dE/dt - (F v - C v^2)| is {value:.3g} of the largest power term; this is the "
                                "equation-of-motion residual times the velocity, not independent evidence"))


def passivity(response: Any, system: Any, *, criterion: float = 1e-6, forced: bool = False) -> CheckResult:
    """The mechanical energy of a passive system must not grow by more than ``criterion`` over the window.

    ``forced=True`` (a load present) makes the check meaningless -- work is being put into the system on purpose -- and
    it is then ``not run`` instead of passed. The baseline is the energy at the first sample and the growth is the
    largest energy after it, so a response that starts at rest is not compared with a later, smaller value.
    """
    if forced:
        return CheckResult("passivity", NOT_RUN,
                           message="the system is loaded: its energy is supposed to change, so growth is not a defect")
    if not hasattr(system, "energy"):
        return CheckResult("passivity", NOT_RUN, message=f"{type(system).__name__} has no energy")
    e = np.asarray(system.energy(response), dtype=float)
    if e.size < 3 or not np.all(np.isfinite(e)):
        return CheckResult("passivity", NOT_RUN, message="the energy series is too short or not finite")
    start = float(e[0])
    if start <= 0:
        return CheckResult("passivity", NOT_RUN,
                           message="the system starts at rest: a relative growth cannot be formed")
    peak = float(np.max(e[1:]))
    growth = peak / start - 1.0
    status = PASS if growth <= criterion else FAIL
    return CheckResult("passivity", status, value=growth, threshold=criterion,
                       message=(f"the mechanical energy moves by {growth:+.3g} of its value at the start "
                                f"({start:.6g} J -> {peak:.6g} J); a passive system cannot gain, so a positive "
                                "value is a defect"))


def reference_agreement(response: Any, reference: Any, *, criterion: float = 1e-2) -> CheckResult:
    """Relative L2 of the displacement (every degree of freedom together) against an independent method."""
    if not _aligned(response, reference):
        return CheckResult("reference agreement", NOT_RUN,
                           message="the two responses are not on the same time grid; resample before comparing")
    pred = _channels(response)["displacement"].ravel()
    truth = _channels(reference)["displacement"].ravel()
    value = float(relative_l2(pred, truth))
    if not math.isfinite(value):
        return CheckResult("reference agreement", NOT_RUN, message="the reference displacement is identically zero")
    status = PASS if value <= criterion else FAIL
    return CheckResult("reference agreement", status, value=value, threshold=criterion,
                       message=f"relative L2 of the displacement against {getattr(reference, 'label', 'reference')!r}")


def frequency_agreement(response: Any, reference: Any, *, criterion: float = 1e-2) -> CheckResult:
    """The damped frequency read from the zero crossings of both signals, compared relatively.

    The number measured is ``omega_d`` and not ``omega_n``: for a lightly damped system the difference is
    ``zeta^2/2``, which is far below any sensible criterion, but at ``zeta = 0.3`` it is 4.6 % and the check would
    report a frequency error where the model is right. The message says which frequency was read.
    """
    f_pred = _first(response).frequency_estimate()
    f_ref = _first(reference).frequency_estimate()
    if not (math.isfinite(f_pred) and math.isfinite(f_ref)):
        return CheckResult("frequency agreement", NOT_RUN,
                           message=f"a non-oscillatory signal has no zero crossings (candidate {f_pred:.4g} Hz, "
                                   f"reference {f_ref:.4g} Hz)")
    if f_ref == 0:
        return CheckResult("frequency agreement", NOT_RUN, message="the reference frequency is zero")
    value = abs(f_pred - f_ref) / f_ref
    status = PASS if value <= criterion else FAIL
    return CheckResult("frequency agreement", status, value=value, threshold=criterion,
                       message=f"damped frequency {f_pred:.6g} Hz against {f_ref:.6g} Hz")


def amplitude_and_phase(response: Any, reference: Any, *, amplitude_criterion: float = 1e-2,
                        phase_criterion_degrees: float = 2.0) -> tuple[CheckResult, CheckResult]:
    """Peak ratio, and the phase lag from the cross-correlation at the reference's dominant frequency.

    The phase is read on the degree of freedom with the largest peak of the reference, by the lag that maximises the
    cross-correlation, converted with the reference frequency. Its resolution is one grid step: when one step is worth
    more degrees than the criterion, the phase check is ``not run`` -- a number coarser than the limit it is compared
    with is not a measurement of that limit.
    """
    ref = _channels(reference)["displacement"]
    pred = _channels(response)["displacement"]
    if pred.shape != ref.shape:
        return (CheckResult("amplitude", NOT_RUN, message="the two responses have different numbers of degrees of freedom"),
                CheckResult("phase", NOT_RUN, message="the two responses have different numbers of degrees of freedom"))
    dof = int(np.argmax(np.max(np.abs(ref), axis=0)))
    a_ref = float(np.max(np.abs(ref[:, dof])))
    a_pred = float(np.max(np.abs(pred[:, dof])))
    if a_ref <= 0:
        amp = CheckResult("amplitude", NOT_RUN, message="the reference displacement is identically zero")
    else:
        err = abs(a_pred - a_ref) / a_ref
        amp = CheckResult("amplitude", PASS if err <= amplitude_criterion else FAIL, value=err,
                          threshold=amplitude_criterion,
                          message=f"peak {a_pred:.6g} m against {a_ref:.6g} m at DOF {dof + 1}")
    t = _grid(reference)
    dt = float(np.median(np.diff(t)))
    f = _first(reference).frequency_estimate()
    if not math.isfinite(f) or f <= 0:
        return amp, CheckResult("phase", NOT_RUN, message="the reference does not oscillate: no phase to read")
    resolution = 360.0 * f * dt
    if resolution > phase_criterion_degrees:
        return amp, CheckResult("phase", NOT_RUN,
                                message=f"one grid step is worth {resolution:.3g} degrees at {f:.4g} Hz, coarser "
                                        f"than the {phase_criterion_degrees:g} degree criterion: refine the grid "
                                        "before reading a phase")
    x = pred[:, dof] - np.mean(pred[:, dof])
    y = ref[:, dof] - np.mean(ref[:, dof])
    if not (np.any(x) and np.any(y)):
        return amp, CheckResult("phase", NOT_RUN, message="a constant signal has no phase")
    lags = np.arange(-min(50, x.size // 3), min(50, x.size // 3) + 1)
    score = [float(np.corrcoef(x[np.clip(np.arange(x.size) - lag, 0, x.size - 1)], y)[0, 1])
             if lag else float(np.corrcoef(x, y)[0, 1]) for lag in lags]
    shift = float(lags[int(np.nanargmax(score))]) * dt
    phase = abs(360.0 * f * shift)
    phase = min(phase, 180.0)
    return amp, CheckResult("phase", PASS if phase <= phase_criterion_degrees else FAIL, value=phase,
                            threshold=phase_criterion_degrees, unit="degrees",
                            message=f"lag {shift * 1e3:.4g} ms at {f:.4g} Hz on DOF {dof + 1}")


def identification_agreement(result: Any, *, criterion: float = 0.1) -> CheckResult:
    """Are the recovered parameters identifiable at all? Reads the Cramer-Rao bound an identification result carries.

    ``result`` is a :class:`pinneapple_analysis.inverse_problems.recovery.RecoveryResult`. The value read is the widest
    ``relative_std`` among the intervals it carries; a parameter the analysis reported as part of a dead direction (a
    combination the data cannot tell apart) fails the check whatever its own interval says, because that interval was
    computed on a direction that does not exist.
    """
    intervals = list(getattr(result, "intervals", None) or [])
    if not intervals:
        return CheckResult("identification", NOT_RUN, message="the result carries no parameter intervals")
    worst = max(intervals, key=lambda p: float(p.relative_std))
    dead = list(getattr(result, "unidentifiable", None) or [])
    if dead:
        return CheckResult("identification", FAIL, value=float(worst.relative_std), threshold=criterion,
                           message=f"{', '.join(dead)} are not identifiable from these measurements: the data fix a "
                                   "combination of them, not each one")
    value = float(worst.relative_std)
    status = PASS if math.isfinite(value) and value <= criterion else FAIL
    return CheckResult("identification", status, value=value, threshold=criterion,
                       message=f"the widest relative standard deviation is {value:.3g} ({worst.name})")


# --------------------------------------------------------------------------- the report
def verify(response: Any, *, system: Any = None, reference: Any = None,
           criteria: StructuralCriteria | Mapping[str, float] | None = None,
           force: Callable[[Any], Any] | np.ndarray | None = None, identification: Any = None,
           title: str = "Structural dynamics") -> CheckReport:
    """Every check that can run, as one report. Nothing here turns a missing input into a pass.

    ``system`` (a :class:`~pinneapple_physics.mechanical.MassSpringDamper` or ``ChainSystem``) enables the residual,
    the energy balance and passivity; ``reference`` (a response from a method that is not the one being verified)
    enables the three comparison checks; ``identification`` (a ``RecoveryResult``) enables the identifiability check.
    Omit any of them and the corresponding checks appear as ``not run`` with the reason.
    """
    crit = criteria if isinstance(criteria, StructuralCriteria) else StructuralCriteria(**(criteria or {}))
    forced = force is not None or getattr(system, "force", None) is not None
    results: list[CheckResult] = []

    if system is None:
        for name in ("equation of motion", "energy balance", "passivity"):
            results.append(CheckResult(name, NOT_RUN,
                                       message="no system was given: the checks of the equation of motion need its "
                                               "M, C and K"))
    else:
        results.append(equation_of_motion(response, system, criterion=crit.residual, force=force))
        results.append(energy_balance(response, system, criterion=crit.energy_balance, force=force))
        results.append(passivity(response, system, criterion=crit.passivity, forced=forced))

    if reference is None:
        for name in ("reference agreement", "frequency agreement", "amplitude", "phase"):
            results.append(CheckResult(name, NOT_RUN,
                                       message="no independent reference was given: a response cannot be its own "
                                               "reference"))
    else:
        results.append(reference_agreement(response, reference, criterion=crit.reference))
        results.append(frequency_agreement(response, reference, criterion=crit.frequency))
        amp, phase = amplitude_and_phase(response, reference, amplitude_criterion=crit.amplitude,
                                         phase_criterion_degrees=crit.phase_degrees)
        results.extend([amp, phase])

    if identification is None:
        results.append(CheckResult("identification", NOT_RUN,
                                   message="no identification result was given; pass the RecoveryResult of the inverse "
                                           "problem to have it read"))
    else:
        results.append(identification_agreement(identification, criterion=crit.identifiability))

    notes = [
        "the energy balance is the equation-of-motion residual weighted by the velocity: two checks, one piece of "
        "evidence",
        "every criterion is this policy's, not a universal engineering limit: " + ", ".join(
            f"{k}={v:g}" for k, v in crit.describe().items()),
    ]
    if getattr(response, "label", ""):
        notes.append(f"verified response: {response.label}")
    return CheckReport.of(title, results, subject=getattr(system, "name", "") if system is not None else "",
                          notes=notes)


# --------------------------------------------------------------------------- evidence for the graph
@register_verifier("pinneapple_physics.mechanical.mass_spring_damper.MassSpringDamper")
def evidence_for_component(system: Any, *, periods: float = 5.0, n: int = 2001) -> Evidence:
    """The component as a graph entity: its closed form verified against RK4 over ``periods`` of its own period.

    The evidence holds for the free response of *this* parameter set over that window, and it declares no validity
    domain -- so :meth:`~.evidence_graph.Evidence.covers` refuses every input until someone measures one. That is the
    honest default: a component is not a validated model until a domain has been tested.
    """
    t = np.linspace(0.0, float(periods) * system.undamped_period(), int(n))
    exact = system.free_response(t)
    numeric = system.response(t, method="rk4")
    report = verify(numeric, system=system, reference=exact)
    entity_id, kind, content_hash = entity_reference(system)
    return Evidence(
        entity_id=entity_id, kind=kind, content_hash=content_hash,
        status=VERDICT_TO_STATUS.get(report.status, "not run"),
        reference="closed form against RK4 on the same grid",
        metrics={r.name: float(r.value) for r in report.ran if r.value is not None},
        thresholds={r.name: float(r.threshold) for r in report.ran if r.threshold is not None},
        assumptions=tuple(report.notes) + (f"the free response on [0, {t[-1]:.6g}] s, {system.regime}",),
        provenance={"regime": system.regime, "damping_ratio": system.damping_ratio, "n_points": int(n)},
        message=f"{report.status} at {system.natural_frequency_hz:.4g} Hz, zeta={system.damping_ratio:.3g}")


@register_verifier("pinneapple_physics.mechanical.multi_dof.ChainSystem")
def evidence_for_chain(chain: Any, *, n: int = 801, n_modes: int = 2) -> Evidence:
    """The chain as a graph entity: modal superposition (exact for proportional damping) against Newmark-beta."""
    t = np.linspace(0.0, float(n_modes) * 2.0 * math.pi / chain.omega_n()[0], int(n))
    u0 = np.zeros(chain.n_dof)
    u0[0] = 1.0
    exact = chain.modal_response(t, u0=u0)
    numeric = chain.integrate(t, method="newmark", u0=u0)
    report = verify(numeric, system=chain, reference=exact)
    entity_id, kind, content_hash = entity_reference(chain)
    return Evidence(
        entity_id=entity_id, kind=kind, content_hash=content_hash,
        status=VERDICT_TO_STATUS.get(report.status, "not run"),
        reference="modal superposition against Newmark-beta on the same grid",
        metrics={r.name: float(r.value) for r in report.ran if r.value is not None},
        thresholds={r.name: float(r.threshold) for r in report.ran if r.threshold is not None},
        assumptions=tuple(report.notes) + ("proportional (Rayleigh) damping, which is what makes modal superposition "
                                           "exact",),
        provenance={"n_dof": chain.n_dof, "rayleigh": list(chain.rayleigh()), "damage":
                    None if chain.damage is None else chain.damage.describe()},
        message=f"{report.status} for {chain.n_dof} DOF, {n_modes} modes, {t[-1]:.4g} s")


# --------------------------------------------------------------------------- a junction between two elements
def junction_balance(coupling: Any, *, response: Any = None, criterion: float = 1e-6, n: int = 801,
                     periods: float = 2.0) -> CheckResult:
    """The balance at one junction: the node's inertia and ground damper against the two elements' forces.

    It is row ``i`` of the assembled residual, so it is **not** independent evidence about the chain -- what it adds is
    *where*. A junction is the entity a substructure model or a coupling scheme exchanges, and a stiffness lost in one
    element shows at the two junctions that element touches.
    """
    chain = coupling.chain
    given = response is not None
    if not given:
        t = np.linspace(0.0, float(periods) * 2.0 * math.pi / chain.omega_n()[0], int(n))
        u0 = np.zeros(chain.n_dof)
        u0[0] = 1.0
        response = chain.modal_response(t, u0=u0)
    defect = float(coupling.relative_residual(response))
    return CheckResult("junction balance", PASS if defect <= criterion else FAIL, value=defect, threshold=criterion,
                       unit="-",
                       message=f"{coupling.name}: elements {coupling.elements[0]}|{coupling.elements[1]}, "
                               + ("a response given by the caller" if given else "the chain's own modal response"))


def verify_coupling(coupling: Any, *, response: Any = None,
                    criteria: StructuralCriteria | Mapping[str, float] | None = None,
                    n: int = 801, periods: float = 2.0) -> CheckReport:
    """The report for one junction. One check, and the note that says what it is and is not.

    ``response`` defaults to the chain's own exact modal response, which asks whether the junction is *consistent*;
    handing in a response from another system asks the sharper question -- does this junction balance *that* motion --
    which is how a stiffness lost in one element is traced to the junctions it touches.
    """
    crit = criteria if isinstance(criteria, StructuralCriteria) else StructuralCriteria(**(criteria or {}))
    results = [junction_balance(coupling, response=response, criterion=crit.coupling, n=n, periods=periods)]
    return CheckReport.of("Junction", results, subject=coupling.name,
                          notes=("the junction balance is row i of the assembled residual: it locates where an "
                                 "assembly or a response is wrong, and it is not a second opinion on the chain",))


@register_verifier("pinneapple_physics.mechanical.multi_dof.NodeCoupling", interface=True)
def evidence_for_coupling(coupling: Any, *, n: int = 801, periods: float = 2.0) -> Evidence:
    """The junction as a graph entity, depending on the chain it belongs to."""
    report = verify_coupling(coupling, n=n, periods=periods)
    entity_id, kind, content_hash = entity_reference(coupling)
    chain = coupling.chain
    return Evidence(
        entity_id=entity_id, kind=kind, content_hash=content_hash,
        status=VERDICT_TO_STATUS.get(report.status, "not run"),
        reference="the chain's exact modal response, balanced at the junction",
        metrics={r.name: float(r.value) for r in report.ran if r.value is not None},
        thresholds={r.name: float(r.threshold) for r in report.ran if r.threshold is not None},
        assumptions=tuple(report.notes),
        provenance={"node": int(coupling.node), "elements": list(coupling.elements), "n_dof": chain.n_dof},
        message=f"{report.status} at {coupling.name}")


# --------------------------------------------------------------------------- a time-history dataset
@dataclass(frozen=True)
class DatasetCriteria:
    """What a time history has to bring before an inverse problem is worth running on it.

    These are policy, not physics: the one constant that is physics is the aliasing floor (four samples per period,
    twice the Nyquist rate, is where a sinusoid stops being recoverable at all).
    """

    samples_per_period: float = 10.0
    """Samples per oscillation period accepted; below four the record cannot represent what it is measuring."""

    min_cycles: float = 2.0
    """Oscillation periods the record must span, so that the decay it is meant to show is in it."""

    max_noise: float = 0.1
    """Relative noise above which the fit is asked to recover a signal it can barely see."""

    sigma_agreement: float = 0.05
    """How far the sigma column may sit from the noise level the dataset declares, relative."""

    def describe(self) -> dict[str, float]:
        return {"samples_per_period": self.samples_per_period, "min_cycles": self.min_cycles,
                "max_noise": self.max_noise, "sigma_agreement": self.sigma_agreement}


def _first_channel(data: Any) -> tuple[np.ndarray, np.ndarray]:
    """``(t, values)`` of the first observable in the record, or two empty arrays when there is nothing to read."""
    values = getattr(data, "values", None)
    t = (getattr(data, "inputs", {}) or {}).get("t")
    if values is None or t is None:
        return np.empty(0), np.empty(0)
    labels = np.asarray(getattr(data, "observable", []), dtype=object)
    mask = labels == labels[0] if labels.size else np.ones(np.size(t), dtype=bool)
    return np.asarray(t, dtype=float)[mask], np.asarray(values, dtype=float)[mask]


def _record_frequency(t: np.ndarray, values: np.ndarray) -> float:
    """The frequency of a record, read from its zero crossings -- not from the model that produced it [Hz]."""
    if t.size < 3 or float(t[-1] - t[0]) <= 0.0:
        return float("nan")
    x = values - float(np.mean(values))
    crossings = int(np.count_nonzero(np.signbit(x[1:]) != np.signbit(x[:-1])))
    return crossings / (2.0 * float(t[-1] - t[0]))


def sampling_resolves_oscillation(data: Any, *, criteria: DatasetCriteria | None = None) -> CheckResult:
    """Samples per period against the criteria; below four the record aliases what it is meant to show."""
    crit = criteria or DatasetCriteria()
    t, values = _first_channel(data)
    frequency = _record_frequency(t, values) if t.size else float("nan")
    if not math.isfinite(frequency) or frequency <= 0.0:
        return CheckResult("sampling resolves the oscillation", NOT_RUN,
                           message="the record shows no oscillation to resolve (no time column, or a flat signal)")
    dt = float(np.median(np.diff(t)))
    per_period = 1.0 / (frequency * dt) if dt > 0 else float("inf")
    status = FAIL if per_period < 4.0 else (PASS if per_period >= crit.samples_per_period else WARNING)
    return CheckResult("sampling resolves the oscillation", status, value=per_period, threshold=crit.samples_per_period,
                       unit="samples/period",
                       message=f"dt={dt:.3g} s at {frequency:.4g} Hz")


def record_spans_cycles(data: Any, *, criteria: DatasetCriteria | None = None) -> CheckResult:
    """How many periods the record spans: a decay cannot be measured over less than one."""
    crit = criteria or DatasetCriteria()
    t, values = _first_channel(data)
    frequency = _record_frequency(t, values) if t.size else float("nan")
    if not math.isfinite(frequency) or frequency <= 0.0:
        return CheckResult("record spans the decay", NOT_RUN, message="the record shows no oscillation to count")
    cycles = frequency * float(t[-1] - t[0])
    status = FAIL if cycles < 1.0 else (PASS if cycles >= crit.min_cycles else WARNING)
    return CheckResult("record spans the decay", status, value=cycles, threshold=crit.min_cycles, unit="periods",
                       message=f"{t[-1] - t[0]:.4g} s at {frequency:.4g} Hz")


def noise_leaves_room(data: Any, *, criteria: DatasetCriteria | None = None) -> CheckResult:
    """The noise level the dataset declares, against the one the criteria allow."""
    crit = criteria or DatasetCriteria()
    declared = (getattr(data, "meta", {}) or {}).get("noise")
    if declared is None:
        return CheckResult("noise leaves room", NOT_RUN,
                           message="the dataset does not declare a noise level, so nothing can be said about it")
    noise = abs(float(declared))
    status = PASS if noise <= crit.max_noise else WARNING
    return CheckResult("noise leaves room", status, value=noise, threshold=crit.max_noise, unit="-",
                       message="relative to the peak of each channel")


def declared_noise_matches_sigma(data: Any, *, criteria: DatasetCriteria | None = None) -> CheckResult:
    """Does the sigma column carry the noise the dataset declares? A mismatch means one of the two was overwritten.

    Read per observable, because each channel has its own peak and a single ratio over the whole record would flag a
    perfectly consistent dataset whose channels differ in amplitude.
    """
    crit = criteria or DatasetCriteria()
    declared = (getattr(data, "meta", {}) or {}).get("noise")
    values = getattr(data, "values", None)
    if declared is None or values is None or float(declared) == 0.0:
        return CheckResult("declared noise matches sigma", NOT_RUN,
                           message="needs both a declared noise level and a sigma column")
    values = np.asarray(values, dtype=float)
    sigma = np.asarray(data.sigma, dtype=float)
    labels = np.asarray(getattr(data, "observable", []), dtype=object)
    if labels.size != values.size:
        labels = np.array([""] * values.size, dtype=object)
    reference = abs(float(declared))
    worst, ratios = 0.0, []
    for label in dict.fromkeys(labels.tolist()):
        mask = labels == label
        peak = float(np.max(np.abs(values[mask] - np.mean(values[mask]))))
        if peak <= 0.0:
            continue
        ratio = float(np.median(sigma[mask])) / peak
        ratios.append(ratio)
        worst = max(worst, abs(ratio - reference) / reference)
    if not ratios:
        return CheckResult("declared noise matches sigma", NOT_RUN, message="the signal is identically zero")
    status = PASS if worst <= crit.sigma_agreement else WARNING
    return CheckResult("declared noise matches sigma", status, value=worst, threshold=crit.sigma_agreement,
                       unit="-", message=f"sigma/peak = {', '.join(f'{r:.4g}' for r in ratios)}")


def verify_observations(data: Any, *, criteria: DatasetCriteria | Mapping[str, float] | None = None,
                        title: str = "Dataset") -> CheckReport:
    """Every dataset check that can run. A check whose input is missing is ``not run``, never a pass."""
    crit = criteria if isinstance(criteria, DatasetCriteria) else DatasetCriteria(**(criteria or {}))
    results = [
        sampling_resolves_oscillation(data, criteria=crit),
        record_spans_cycles(data, criteria=crit),
        noise_leaves_room(data, criteria=crit),
        declared_noise_matches_sigma(data, criteria=crit),
    ]
    notes = ("the frequency is read from the record's own zero crossings, not from the model that generated it",
             "every criterion is this policy's: " + ", ".join(f"{k}={v:g}" for k, v in crit.describe().items()))
    columns = sorted(getattr(data, "inputs", {}) or {})
    return CheckReport.of(title, results, subject=", ".join(columns), notes=notes)


@register_verifier("pinneapple_analysis.inverse_problems.forward.Observations")
def evidence_for_observations(data: Any, *, criteria: DatasetCriteria | Mapping[str, float] | None = None) -> Evidence:
    """A time history as a graph entity: is it sampled, long enough and quiet enough for the fit it will feed?

    The validity domain it declares is the time window it actually covers, and nothing else: a dataset says nothing
    about a parameter range, so it cannot vouch for one.
    """
    report = verify_observations(data, criteria=criteria)
    entity_id, kind, content_hash = entity_reference(data)
    t = (getattr(data, "inputs", {}) or {}).get("t")
    domain: dict[str, tuple[float, float]] = {}
    if t is not None and np.size(t) > 1:
        domain["time"] = (float(np.min(t)), float(np.max(t)))
    return Evidence(
        entity_id=entity_id, kind=kind, content_hash=content_hash,
        status=VERDICT_TO_STATUS.get(report.status, "not run"),
        reference="the record's own sampling and noise, read against the policy",
        metrics={r.name: float(r.value) for r in report.ran if r.value is not None},
        thresholds={r.name: float(r.threshold) for r in report.ran if r.threshold is not None},
        validity_domain=domain,
        assumptions=tuple(report.notes),
        provenance={"n": int(getattr(data, "n", 0)), "observables": report.subject},
        message=f"{report.status} on {int(getattr(data, 'n', 0))} readings")
