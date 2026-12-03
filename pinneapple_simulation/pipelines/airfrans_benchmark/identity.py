"""The identity of an AirfRANS case: which section it is, at which incidence, and what the release measured.

The public AirfRANS release names every simulation after its own inputs, and the name is the whole case:

``airFoil2D_SST_<speed>_<aoa>_<camber digits…>_<thickness>``

``speed`` is the freestream in m/s, ``aoa`` the geometric incidence in degrees, the digits between them are the
camber-line parameters in the units the NACA designation uses (``m`` in percent of chord, ``p`` in tenths of chord,
and for the five-digit family ``l``, ``p``, ``q``), and the last field is the maximum thickness in percent of chord.
A four-digit name therefore carries two digits and a five-digit name three. The section itself is the standard NACA
formula of :func:`pinneapple_simulation.numerical_solvers.airfoil2d.naca4_surfaces`, closed at the trailing edge, with
unit chord.

The flow is air at 298.15 K, which fixes the density and the kinematic viscosity the release itself uses; together with
the speed that gives the Reynolds number of the case, so nothing about the case has to be guessed or fitted.

This module is the bridge between a *name* and a *runnable case*: :class:`CaseIdentity` decodes the name into geometry
and freestream, :meth:`CaseIdentity.loop` returns the closed loop the mesher takes, and :func:`truth_forces` /
:func:`truth_profiles` read the ground truth the release publishes for that case — the integrated force coefficients and
the boundary-layer profiles at four chordwise stations — from a checkout of the FluidsBench scoring support
(``airfrans-native-support-v1``) or from an AirfRANS ``Dataset`` tree.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

__all__ = ["CaseIdentity", "AIR_TEMPERATURE_K", "air_properties", "truth_forces", "truth_profiles",
           "truncated_five_digit"]

#: the temperature the release solves at, in kelvin (``airfrans.Simulation`` default)
AIR_TEMPERATURE_K = 298.15


def air_properties(temperature_k: float = AIR_TEMPERATURE_K) -> tuple[float, float]:
    """Density and kinematic viscosity of air at ``temperature_k``, as the AirfRANS release computes them.

    The two fits are the ones the release ships (ideal gas at the reference pressure, and a cubic through the tabulated
    viscosity of air); using anything else would put a case at a Reynolds number the release never solved.
    """
    molar_mass = 28.965338e-3                      # kg/mol
    p_ref = 1.01325e5                              # Pa
    t = float(temperature_k)
    rho = p_ref * molar_mass / (8.3144621 * t)
    nu = -3.400747e-6 + 3.452139e-8 * t + 1.00881778e-10 * t ** 2 - 1.363528e-14 * t ** 3
    return float(rho), float(nu)


@dataclass(frozen=True)
class CaseIdentity:
    """One AirfRANS case, decoded: the section, the freestream and the Reynolds number behind a case name."""

    case_id: str
    speed_ms: float
    aoa_deg: float
    camber: float               # maximum camber, fraction of chord
    camber_position: float      # chordwise position of maximum camber, fraction of chord
    thickness: float            # maximum thickness, fraction of chord
    reflex: float | None = None  # ``q`` of the five-digit family; ``None`` for a four-digit section

    @classmethod
    def from_name(cls, case_id: str) -> CaseIdentity:
        """Decode ``airFoil2D_SST_<speed>_<aoa>_<digits…>_<thickness>``.

        Raises ``ValueError`` on anything else: a name that does not parse is a case whose geometry would have to be
        invented, and an invented geometry is a different case.
        """
        fields = str(case_id).strip().split("_")
        if len(fields) < 6 or fields[0] != "airFoil2D":
            raise ValueError(f"{case_id!r} is not an AirfRANS case name (airFoil2D_SST_<speed>_<aoa>_<digits>_<t>)")
        digits = [float(value) for value in fields[4:-1]]
        thickness = float(fields[-1])
        if len(digits) == 2:
            camber, position, reflex = digits[0] / 100.0, digits[1] / 10.0, None
        elif len(digits) == 3:
            # five-digit: (l, p, q) — the design lift coefficient in tenths, p in twentieths of chord, q the reflex flag
            camber, position, reflex = digits[0] / 100.0, digits[1] / 20.0, digits[2]
        else:
            raise ValueError(f"{case_id!r} carries {len(digits)} camber digits, which is neither the four- nor the "
                             "five-digit family")
        return cls(case_id=fields[0] + "_" + fields[1] + "_" + fields[2] + "_" + fields[3] + "_" + "_".join(fields[4:]),
                   speed_ms=float(fields[2]), aoa_deg=float(fields[3]), camber=camber,
                   camber_position=position, thickness=thickness / 100.0, reflex=reflex)

    # ------------------------------------------------------------------ the flow
    @property
    def temperature_k(self) -> float:
        return AIR_TEMPERATURE_K

    def air(self) -> tuple[float, float]:
        """``(rho, nu)`` of the case."""
        return air_properties(self.temperature_k)

    @property
    def chord_m(self) -> float:
        return 1.0

    @property
    def reynolds(self) -> float:
        _, nu = self.air()
        return self.speed_ms * self.chord_m / nu

    # ------------------------------------------------------------------ the section
    def loop(self, n: int = 200, te_radius: float = 0.002) -> np.ndarray:
        """The closed section as a loop (upper trailing edge -> leading edge -> lower trailing edge).

        ``te_radius`` closes the cusp: a NACA section meets itself at the trailing edge within a few ten-thousandths of
        a chord, which is where a fan of cells around the section folds. The cap is a meshing device of the study, not a
        change to the section, and it is two tenths of a percent of the chord.
        """
        from pinneapple_simulation.numerical_solvers.airfoil2d import closed_loop

        return closed_loop(self.camber, self.camber_position, self.thickness, n=n, te_radius=te_radius)

    @property
    def family(self) -> str:
        return "NACA 5-digit" if self.reflex is not None else "NACA 4-digit"

    @property
    def designation(self) -> str:
        """The section in the NACA vocabulary: ``9414`` for camber 9 %, at 40 % of the chord, 14 % thick."""
        camber = int(round(self.camber * 100))
        position = int(round(self.camber_position * 10))
        thickness = int(round(self.thickness * 100))
        return f"{camber}{position}{thickness:02d}"

    def to_dict(self) -> dict:
        rho, nu = self.air()
        return {"case_id": self.case_id, "speed_ms": self.speed_ms, "aoa_deg": self.aoa_deg,
                "camber": self.camber, "camber_position": self.camber_position, "thickness": self.thickness,
                "reflex": self.reflex, "family": self.family, "designation": self.designation,
                "chord_m": self.chord_m, "rho_kg_m3": rho, "nu_m2_s": nu, "reynolds": self.reynolds,
                "temperature_k": self.temperature_k}


def truncated_five_digit(case_id: str) -> bool:
    """Whether the case belongs to the five-digit family, which the four-digit formula cannot build."""
    return len(str(case_id).split("_")) == 8


# ---------------------------------------------------------------------- the truth
def _support_table(support_root: str, case_id: str) -> str:
    path = os.path.join(support_root, "installed", "native", "tables", f"{case_id}-forces.json")
    if not os.path.exists(path):
        path = os.path.join(support_root, "native", "tables", f"{case_id}-forces.json")
    return path


def truth_forces(support_root: str, case_id: str) -> dict[str, float]:
    """The force coefficients the release measured for ``case_id``.

    ``support_root`` is a FluidsBench AirfRANS support release — ``…/support/airfrans`` — or its ``installed`` folder.
    Returns the freestream-aligned coefficients with their pressure and viscous parts, in the release's own frame.
    """
    path = _support_table(support_root, case_id)
    if not os.path.exists(path):
        raise FileNotFoundError(f"no AirfRANS truth table for {case_id} under {support_root}")
    columns = json.loads(open(path).read())["columns"]
    out = {}
    for name, values in columns.items():
        if name in ("support_id", "case_ordinal"):
            continue
        out[name] = float(values[0])
    return out


def truth_profiles(support_root: str, case_id: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The boundary-layer profiles the release extracted for ``case_id``.

    The scoring support stores, per case, two velocity components on the wall-normal line that leaves the upper
    surface at 25, 50, 75 and 95 % of the chord. Each of the eight series comes back as
    ``{"<station>:<quantity>": (coordinate, value)}``: the coordinate is the distance off the wall over the chord and
    the value the component over the freestream speed, which is how the release normalises both.
    """
    base = support_root if os.path.basename(support_root) == "installed" else os.path.join(support_root, "installed")
    path = os.path.join(base, "profiles", "cases", f"{case_id}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"no AirfRANS profile truth for {case_id} under {support_root}")
    raw = json.loads(open(path).read())
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for case in raw.get("cases", []):
        for series in case.get("series", []):
            key = f"{series['station_id']}:{series['quantity_id']}"
            out[key] = (np.asarray(series["coordinate"], float), np.asarray(series["prediction"], float))
    return out
