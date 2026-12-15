"""Constitutive verification from the outside: where the elastic domain ends, which way it flows, and when it does.

A constitutive model inside a solver is called at every integration point of every increment and has to answer three
questions consistently: **is this state on the surface** (yield), **which way does the inelastic part go** (flow
rule), and **does the inelastic part run at all inside the surface** (complementarity). None of the three needs the
architecture: they can be asked by probing the model with strain paths and reading its answers, which is what this
module does.

What is measured, in the order the checks run:

* ``yield_surface_consistency``: from the same state, load along several deviatoric directions and find where the
  response stops being linear. The deviatoric stress at the onset is the only thing a von Mises-type surface says
  about every direction, so its spread across directions measures whether the model has *one* surface;
* ``flow_rule_normality``: at a plastic state, the direction of the inelastic strain against the direction of the
  deviatoric stress. Associated flow requires them to be collinear, and the angle between them is the measurement;
* ``kuhn_tucker``: no inelastic strain on a path that stays inside the surface, and some on a path that leaves it.

The checks need to see the inelastic strain to run the last two, so a model has to declare a state variable for it
(``plastic_state``). A stateless model gets ``not run`` on those and a real answer on the yield surface, which is a
property of its response and needs no state.

Two things these checks cannot do, said here rather than discovered later: they are **empirical** -- they see the
directions and amplitudes that were probed, and a model that is wrong only between them is not caught; and they say
nothing about whether the surface is the *right* surface for the material, only whether the model has one.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .check_record import CheckReport, CheckResult
from .findings import FAIL, NOT_RUN, PASS
from .thermodynamics import deviator

__all__ = ["probe_path", "yield_surface", "flow_rule", "kuhn_tucker", "constitutive_report",
           "deviatoric_directions", "DEFAULT_PROTOCOL"]

#: Amplitude, number of steps and tolerance of the probing protocol. The amplitude is a strain, so it is the
#: caller's to choose for the material: these defaults sit around 0.1 % and suit metals at small strain.
DEFAULT_PROTOCOL = {"amplitude": 2e-3, "steps": 40, "tol": 0.02}


@dataclass(frozen=True)
class Probe:
    """The strain path applied and the response read back, kept so a verdict can be reproduced."""

    strain: np.ndarray          # (n, 3, 3)
    stress: np.ndarray          # (n, 3, 3)
    states: tuple[Mapping[str, np.ndarray], ...]

    def deviatoric_stress_norm(self) -> np.ndarray:
        dev = deviator(self.stress)
        return np.sqrt(np.sum(dev * dev, axis=(1, 2)))


def deviatoric_directions(n: int = 6, *, seed: int = 0) -> list[np.ndarray]:
    """``n`` unit deviatoric second-order tensors, spread over the hyperplane ``tr = 0``.

    Deterministic for a given seed, so a verdict can be reproduced; the set includes uniaxial tension, pure shear
    and biaxial states rather than six random tensors that could all be nearly the same direction.
    """
    base = [np.diag([1.0, -0.5, -0.5]) / np.sqrt(1.5),
            np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]) / np.sqrt(2.0),
            np.diag([1.0, 0.0, -1.0]) / np.sqrt(2.0),
            np.diag([-0.5, 1.0, -0.5]) / np.sqrt(1.5),
            np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]) / np.sqrt(2.0),
            np.diag([-0.5, -0.5, 1.0]) / np.sqrt(1.5)]
    rng = np.random.default_rng(seed)
    out = list(base[:n])
    while len(out) < n:
        raw = rng.normal(size=(3, 3))
        raw = 0.5 * (raw + raw.T)
        raw = raw - np.trace(raw) / 3.0 * np.eye(3)
        out.append(raw / np.sqrt(np.sum(raw * raw)))
    return out


def probe_path(model: object, strains: np.ndarray, *, state: Mapping[str, np.ndarray] | None = None) -> Probe:
    """Run a strain path through an adapter, keeping the stress and the state at every point.

    A stateful model is stepped in order; a stateless one is evaluated. Unlike
    :func:`pinneapple_veriphysics.thermodynamics.scan_path` every state is kept, because the onset of plasticity is
    read from the first points of the path.
    """
    s = np.asarray(strains, dtype=float)
    if s.ndim != 3 or s.shape[1:] != (3, 3):
        raise ValueError(f"strains must be (n, 3, 3), got {s.shape}")
    flat = s.reshape(len(s), 9)
    if getattr(model, "can_predict", False):
        out = np.asarray(model.predict(flat), dtype=float).reshape(-1, 3, 3)
        return Probe(strain=s, stress=out, states=tuple(dict(state or {}) for _ in range(len(s))))
    current = dict(state or {})
    stresses, states = [], []
    for i in range(len(s)):
        current, out = model.step(current, flat[i:i + 1])
        stresses.append(np.asarray(out, dtype=float).reshape(3, 3))
        states.append(dict(current))
    return Probe(strain=s, stress=np.array(stresses), states=tuple(states))


def _onset_index(amplitude: np.ndarray, norm: np.ndarray, tol: float) -> int | None:
    """First point where the deviatoric stress stops following the elastic line of the first quarter.

    The line is fitted on the leading part of the path, which is where the material is elastic by construction of the
    protocol; a model that is not linear anywhere in that window has no elastic domain to find, and returns None.
    """
    lead = max(3, len(amplitude) // 4)
    if len(amplitude) < lead + 2:
        return None
    slope, intercept = np.polyfit(amplitude[:lead], norm[:lead], 1)
    residual = norm - (slope * amplitude + intercept)
    scale = np.max(np.abs(norm))
    if scale <= 0:
        return None
    over = np.nonzero(np.abs(residual) > tol * scale)[0]
    over = over[over >= lead]
    return int(over[0]) if over.size else None


def yield_surface(model: object, *, directions: Sequence[np.ndarray] | None = None, amplitude: float = 2e-3,
                  steps: int = 40, state: Mapping[str, np.ndarray] | None = None, strain0: np.ndarray | None = None,
                  tol: float = 0.02, spread_tol: float = 0.05) -> CheckResult:
    """Do the different loading directions reach their elastic limit at the same deviatoric stress?

    ``spread_tol`` is the coefficient of variation of that stress across the directions that yielded. It is a
    property of the *orientation* of the surface only: kinematic hardening, for instance, moves the surface without
    changing the spread measured from a common origin state.
    """
    directions = list(directions) if directions is not None else deviatoric_directions(6)
    origin = np.zeros((3, 3)) if strain0 is None else np.asarray(strain0, dtype=float)
    a = np.linspace(0.0, amplitude, steps)
    onsets, skipped = [], []
    for i, d in enumerate(directions):
        probe = probe_path(model, np.array([origin + ak * d for ak in a]), state=state)
        norm = probe.deviatoric_stress_norm()
        index = _onset_index(a, norm, tol)
        if index is None:
            skipped.append(i)
            continue
        onsets.append((i, float(norm[index]), float(a[index])))
    if len(onsets) < 2:
        return CheckResult("Yield surface consistency", NOT_RUN,
                           message=f"only {len(onsets)} of {len(directions)} direction(s) left the elastic domain "
                                   "within the probed amplitude: there is no surface to compare")
    values = np.array([v for _, v, _ in onsets])
    spread = float(np.std(values) / np.mean(values))
    worst = max(onsets, key=lambda x: abs(x[1] - float(np.mean(values))))
    status = PASS if spread <= spread_tol else FAIL
    return CheckResult("Yield surface consistency", status, value=spread, threshold=spread_tol,
                       message=(f"{len(onsets)} direction(s) yielded, {len(skipped)} stayed elastic; deviatoric "
                                f"stress at onset {np.mean(values):.6g} +/- {np.std(values):.3g} "
                                f"({spread:.1%}); direction {worst[0]} deviates most ({worst[1]:.6g})"))


def flow_rule(model: object, direction: np.ndarray | None = None, *, plastic_state: str = "eps_p",
              amplitude: float = 2e-3, steps: int = 40, state: Mapping[str, np.ndarray] | None = None,
              tol_degrees: float = 5.0) -> CheckResult:
    """Is the inelastic strain collinear with the deviatoric stress, as associated flow requires?

    Needs the model to declare its inelastic strain in the state; a stateless model is reported ``not run`` rather
    than judged on a quantity it does not expose.
    """
    if not getattr(model, "contract", None) or not model.contract.stateful:
        return CheckResult("Flow rule normality", NOT_RUN,
                           message="the model declares no state: its inelastic strain cannot be read")
    initial = dict(state or {})
    if state is None:
        raise ValueError("a stateful model needs its initial state to probe the flow rule")
    if plastic_state not in model.contract.state_names:
        return CheckResult("Flow rule normality", NOT_RUN,
                           message=f"the model does not declare {plastic_state!r} among its state variables "
                                   f"({', '.join(model.contract.state_names)})")
    d = deviatoric_directions(1)[0] if direction is None else np.asarray(direction, dtype=float)
    a = np.linspace(0.0, amplitude, steps)
    probe = probe_path(model, np.array([ak * d for ak in a]), state=initial)
    eps_p = np.asarray(probe.states[-1][plastic_state], dtype=float) - np.asarray(initial[plastic_state],
                                                                                  dtype=float)
    norm_p = float(np.sqrt(np.sum(eps_p * eps_p)))
    if norm_p <= 0.0:
        return CheckResult("Flow rule normality", NOT_RUN,
                           message="the probed path did not produce inelastic strain to compare")
    n = deviator(probe.stress[-1][None])[0] / np.linalg.norm(deviator(probe.stress[-1][None])[0])
    m = deviator(eps_p[None])[0] / np.linalg.norm(deviator(eps_p[None])[0])
    angle = float(np.degrees(np.arccos(np.clip(float(np.sum(n * m)), -1.0, 1.0))))
    status = PASS if angle <= tol_degrees else FAIL
    return CheckResult("Flow rule normality", status, value=angle, threshold=tol_degrees, unit="degrees",
                       message=f"angle between the inelastic strain and the deviatoric stress at the end of the "
                               f"probed path ({np.max(a):.3g} strain, {norm_p:.3g} inelastic strain)")


def kuhn_tucker(model: object, *, plastic_state: str = "eps_p", elastic_amplitude: float = 1e-4,
                plastic_amplitude: float = 2e-3, steps: int = 30, state: Mapping[str, np.ndarray] | None = None,
                tol: float = 0.02) -> CheckResult:
    """No inelastic strain on a path that stays inside the surface, and some on a path that leaves it.

    ``tol`` is the share of the amplitude that counts as "no inelastic strain"; a model that flows a little at every
    step fails it, which is the point.
    """
    if not getattr(model, "contract", None) or not model.contract.stateful:
        return CheckResult("Kuhn-Tucker complementarity", NOT_RUN,
                           message="the model declares no state: its inelastic strain cannot be read")
    if state is None:
        raise ValueError("a stateful model needs its initial state to probe complementarity")
    if plastic_state not in model.contract.state_names:
        return CheckResult("Kuhn-Tucker complementarity", NOT_RUN,
                           message=f"the model does not declare {plastic_state!r} among its state variables")
    d = deviatoric_directions(1)[0]
    inside = probe_path(model, np.array([ak * d for ak in np.linspace(0, elastic_amplitude, steps)]), state=state)
    outside = probe_path(model, np.array([ak * d for ak in np.linspace(0, plastic_amplitude, steps)]), state=state)
    p0 = np.asarray(state[plastic_state], dtype=float)
    inside_flow = float(np.linalg.norm(np.asarray(inside.states[-1][plastic_state], dtype=float) - p0))
    outside_flow = float(np.linalg.norm(np.asarray(outside.states[-1][plastic_state], dtype=float) - p0))
    inside_ratio = inside_flow / elastic_amplitude
    status = PASS if (inside_ratio <= tol and outside_flow > 0.0) else FAIL
    return CheckResult("Kuhn-Tucker complementarity", status, value=inside_ratio, threshold=tol,
                       message=(f"inelastic strain {inside_flow:.3g} on a path that stays inside the surface "
                                f"({inside_ratio:.1%} of the amplitude) and {outside_flow:.3g} on one that leaves it"))


def constitutive_report(model: object, *, state: Mapping[str, np.ndarray] | None = None,
                        directions: Sequence[np.ndarray] | None = None, amplitude: float = 2e-3,
                        steps: int = 40, plastic_state: str = "eps_p", tol: float = 0.02,
                        spread_tol: float = 0.05, tol_degrees: float = 5.0) -> CheckReport:
    """The three constitutive checks on one model, in one report."""
    results = [
        yield_surface(model, directions=directions, amplitude=amplitude, steps=steps, state=state, tol=tol,
                      spread_tol=spread_tol),
        flow_rule(model, plastic_state=plastic_state, amplitude=amplitude, steps=steps, state=state,
                  tol_degrees=tol_degrees),
        kuhn_tucker(model, plastic_state=plastic_state, plastic_amplitude=amplitude, steps=steps, state=state,
                    tol=tol),
    ]
    return CheckReport.of("Constitutive verification", results,
                          subject=getattr(getattr(model, "contract", None), "framework", "model"),
                          notes=("Probing sees the directions and amplitudes that were run. Passing is evidence "
                                 "about this protocol, not a proof that the surface is the right one for the "
                                 "material.",))
