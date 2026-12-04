"""Axial crushing of thin-walled square tubes: the Abramowicz-Jones mean force and the curve around it.

Reference: Abramowicz, W. and Jones, N. (1984), "Dynamic axial crushing of square tubes", *International Journal
of Impact Engineering* 2(2), 179-208. Two equivalent statements of the mean (average) crushing force are used in
the literature and both are what this module computes:

``P_m = 13.06 * sigma_0 * b**(1/3) * t**(5/3)``

``P_m = 13.06 * sigma_0 * (b / t)**(1/3) * t**2``

with ``sigma_0`` the flow stress of the material [Pa], ``b`` the side of the square section [m] and ``t`` the wall
thickness [m]; the result is a force [N]. The second form is the one that makes the scaling readable: the force
grows with the *square* of the thickness and only with the *cube root* of the section size, so halving the wall is
a much larger change than halving the side.

The constant 13.06 is the coefficient the paper fits to square steel tubes. It is an input, not a physical
constant: :func:`abramowicz_jones_mean_crush_force` takes it as ``constant`` so a caller working with a different
fitting can state its own and cite it.

What is *not* here
------------------
This is the *mean* force of the progressive folding mode, valid for a tube long enough to fold several times and
loaded axially. It does not give the peak force at the start of the crush (the initial buckling), the Euler/
splitting-mode boundary, or the response of a tube filled with foam or a tube under bending. None of those is in
the 1984 mean-force result, so none of them is invented here.

Example
-------
>>> from pinneapple_physics.closed_form.crush import abramowicz_jones_mean_crush_force
>>> round(abramowicz_jones_mean_crush_force(sigma0=300e6, b=0.060, t=0.002) / 1e3, 1)   # kN
48.7
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "ABRAMOWICZ_JONES_SQUARE",
    "CrushCurve",
    "abramowicz_jones_crush_curve",
    "abramowicz_jones_mean_crush_force",
]

#: The coefficient the 1984 paper fits to square steel tubes, used when the caller states no other.
ABRAMOWICZ_JONES_SQUARE = 13.06


def _positive(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive, finite number, got {value!r}")
    return value


def abramowicz_jones_mean_crush_force(
    sigma0: float,
    b: float,
    t: float,
    *,
    constant: float = ABRAMOWICZ_JONES_SQUARE,
) -> float:
    """Mean axial crushing force of a thin-walled square tube [N].

    Parameters
    ----------
    sigma0 : float
        Flow stress of the material [Pa]. For a material without a stated flow stress, the paper's own choice is
        the average of the yield and ultimate stresses, ``(sigma_y + sigma_u) / 2``; using the yield stress alone
        under-predicts the force.
    b : float
        Side of the square section [m]. Outer side: the wall is thin, so ``b`` and ``b - 2 t`` differ by a term
        the expression does not resolve.
    t : float
        Wall thickness [m].
    constant : float, optional
        The empirical coefficient, 13.06 for square tubes by default.

    Returns
    -------
    float
        ``P_m`` [N], computed in the ``(b / t)**(1/3) * t**2`` form so the value is a force by construction
        rather than by the units of the inputs.

    Raises
    ------
    ValueError
        Any of ``sigma0``, ``b``, ``t``, ``constant`` is not a positive, finite number.

    Example
    -------
    >>> abramowicz_jones_mean_crush_force(300e6, 0.060, 0.002) > 0
    True
    """
    sigma0 = _positive("sigma0", sigma0)
    b = _positive("b", b)
    t = _positive("t", t)
    constant = _positive("constant", constant)
    return constant * sigma0 * (b / t) ** (1.0 / 3.0) * t**2


@dataclass(frozen=True)
class CrushCurve:
    """The crush response over a stroke: displacement, force, absorbed energy and specific energy absorption.

    Attributes
    ----------
    x : numpy.ndarray, shape (n,)
        Crush stroke [m], ascending from 0.
    force : numpy.ndarray, shape (n,)
        Axial force [N] at each stroke.
    energy : numpy.ndarray, shape (n,)
        Energy absorbed up to that stroke [J], the cumulative trapezoid of ``force`` over ``x``.
    sea : numpy.ndarray, shape (n,)
        Specific energy absorption [J/kg] up to that stroke: ``energy`` divided by the mass the tube had before
        the crush (``rho * wall_volume``).
    mean_force : float
        The mean force [N] the curve oscillates about.
    mass : float
        Mass of the tube wall [kg] the ``sea`` is referred to.
    """

    x: np.ndarray
    force: np.ndarray
    energy: np.ndarray
    sea: np.ndarray
    mean_force: float
    mass: float

    @property
    def final_energy(self) -> float:
        """Energy absorbed at the end of the stroke [J]."""
        return float(self.energy[-1])

    @property
    def final_sea(self) -> float:
        """Specific energy absorption at the end of the stroke [J/kg]."""
        return float(self.sea[-1])


def abramowicz_jones_crush_curve(
    sigma0: float,
    b: float,
    t: float,
    length: float,
    *,
    rho: float = 7850.0,
    crush_fraction: float = 0.70,
    amplitude: float = 0.30,
    n: int = 200,
    constant: float = ABRAMOWICZ_JONES_SQUARE,
) -> CrushCurve:
    """The crush response of a square tube over the part of its length it actually folds [J, N, m].

    The force is the mean force modulated by the folding wave, ``P(x) = P_m (1 + amplitude sin(pi x / H))`` with
    ``H = 2 pi t`` the fold half-wavelength of the progressive folding mode. That is a *shape* statement (the
    force oscillates once per fold, between ``P_m (1 - amplitude)`` and ``P_m (1 + amplitude)``), not a second
    result from the paper: the paper gives the mean, and the curve here is the mean plus a stated oscillation.

    Parameters
    ----------
    sigma0, b, t : float
        As in :func:`abramowicz_jones_mean_crush_force` [Pa, m, m].
    length : float
        Tube length [m]; the stroke is ``crush_fraction * length``.
    rho : float, optional
        Density of the wall material [kg/m^3], 7850 for steel.
    crush_fraction : float, optional
        Fraction of the length that folds, 0.70 by default. A tube crushed further than this has densified and
        the mean-force expression no longer applies.
    amplitude : float, optional
        Relative size of the folding oscillation, 0.30 by default. Kept below 1 so the force stays positive.
    n : int, optional
        Number of stroke stations, 200 by default.
    constant : float, optional
        The empirical coefficient of the mean force.

    Returns
    -------
    CrushCurve
        The stroke, the force, the absorbed energy and the specific energy absorption.

    Raises
    ------
    ValueError
        A non-positive dimension, a ``crush_fraction`` outside ``(0, 1]``, an ``amplitude`` outside ``[0, 1)``,
        or fewer than two stations.

    Example
    -------
    >>> curve = abramowicz_jones_crush_curve(300e6, 0.060, 0.002, 0.400)
    >>> float(curve.final_energy) > 0 and float(curve.final_sea) > 0
    True
    """
    length = _positive("length", length)
    rho = _positive("rho", rho)
    if not 0.0 < float(crush_fraction) <= 1.0:
        raise ValueError(f"crush_fraction must be in (0, 1], got {crush_fraction!r}")
    if not 0.0 <= float(amplitude) < 1.0:
        raise ValueError(f"amplitude must be in [0, 1), got {amplitude!r}")
    if int(n) < 2:
        raise ValueError(f"n must be at least 2 stations, got {n!r}")

    p_mean = abramowicz_jones_mean_crush_force(sigma0, b, t, constant=constant)
    stroke = float(crush_fraction) * length
    fold_half_wave = 2.0 * math.pi * t                  # [m], one fold of the progressive mode

    x = np.linspace(0.0, stroke, int(n))
    force = p_mean * (1.0 + float(amplitude) * np.sin(math.pi * x / fold_half_wave))
    force = np.maximum(force, 0.0)

    # Cumulative trapezoid, so the last station's energy is the integral of the sampled curve exactly.
    energy = np.concatenate([[0.0], np.cumsum(0.5 * (force[1:] + force[:-1]) * np.diff(x))])

    wall_volume = 4.0 * b * t * length                   # [m^3]: four sides, thickness t, length L
    mass = rho * wall_volume                            # [kg]
    sea = energy / mass                                 # [J/kg]

    return CrushCurve(x=x, force=force, energy=energy, sea=sea, mean_force=p_mean, mass=mass)
