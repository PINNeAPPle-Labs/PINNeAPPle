"""Heat conduction through a wall, with convection on the cold side.

The study answers one question — how hot does the far face run — and answers it three times: by the series
resistance of one-dimensional steady conduction (exact when the wall is thin against its width and the edges are
insulated, which is the assumption the family states), by the immersed finite-cell solver on the real two-dimensional
wall, and by the same solver on a second grid so the discretisation error is visible rather than assumed.

Reference: Incropera & DeWitt, *Fundamentals of Heat and Mass Transfer*, the one-dimensional plane wall with a
convection boundary (the series-resistance result ``q'' = (T_h - T_inf) / (L/k + 1/h)``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pinneapple_design.intent.spec import Slot

from ..contract import SURROGATE_FIELD, StudyContract
from ..family import (
    ANALYTIC,
    CONVERGENCE,
    NUMERICAL,
    SURROGATE,
    Measurement,
    StudyFamily,
    check,
    numeric,
)

KELVIN = 273.15
STEFAN_BOLTZMANN = 5.670374419e-8


def closed_form(
    thickness: float, conductivity: float, hot_side: float, ambient: float, h_conv: float
) -> dict[str, float]:
    """One-dimensional steady conduction through the wall with convection on the far face.

    ``q'' = (T_hot - T_ambient) / (L/k + 1/h)`` and the far face sits at ``T_ambient + q''/h``. The wall's own
    resistance and the film resistance add in series, which is the whole physics of this study.
    """
    if not all(
        np.isfinite(v) for v in (thickness, conductivity, hot_side, ambient, h_conv)
    ) or not (thickness > 0 and conductivity > 0 and h_conv > 0 and hot_side > 0 and ambient > 0):
        raise ValueError(
            "thickness, conductivity and the convection coefficient must all be positive"
        )
    resistance = thickness / conductivity + 1.0 / h_conv
    flux = (hot_side - ambient) / resistance
    return {
        "cold_face_temperature": ambient + flux / h_conv,
        "heat_flux": flux,
        "wall_temperature_drop": flux * thickness / conductivity,
        "film_temperature_drop": flux / h_conv,
        "thermal_resistance": resistance,
    }


class HeatWall(StudyFamily):
    name = "heat_wall"
    title = "Steady heat conduction through a wall, cooled by convection"
    domain = "heat transfer"
    objective = "the steady temperature of the wall and its far face"
    qoi = "cold_face_temperature"
    qoi_unit = "K"
    qoi_label = "cold-face temperature"
    keywords = {"heat": 1.0, "thermal": 1.0, "temperature": 0.8, "conduction": 1.2, "conductivity": 1.2,
                "insulat": 0.8, "wall": 0.8, "cooling": 0.6, "convection": 1.0, "steel": 0.6, "furnace": 0.8,
                "oven": 0.8, "hot face": 1.0, "far face": 1.0, "cold face": 0.8, "slab": 0.8, "panel": 0.6,
                # português: a mesma parede, com os termos de quem trabalha com forno
                "calor": 1.0, "térmica": 1.0, "termica": 1.0, "temperatura": 0.8, "condução": 1.2,
                "conducao": 1.2, "condutividade": 1.2, "isolamento": 0.8, "parede": 0.8, "resfriamento": 0.6,
                "convecção": 1.0, "conveccao": 1.0, "aço": 0.6, "aco": 0.6, "forno": 0.8, "estufa": 0.8,
                "face quente": 1.0, "face fria": 0.8, "refratário": 0.8, "refratario": 0.8}
    equations = (
        "d/dx (k dT/dx) = 0   (one-dimensional steady conduction, no source)",
        "q'' = h (T_cold - T_inf)   (convection on the far face)",
        "T_cold = T_inf + q'' / h,  q'' = (T_hot - T_inf) / (L/k + 1/h)   (series resistance)",
    )
    assumptions = (
        "Steady state and no volumetric source.",
        "Conduction across the wall is one-dimensional: the wall is long and wide against its thickness and its "
        "edges are insulated, so the two-dimensional solve should agree with the closed form.",
        "The supplied conductivity is treated as constant (temperature-independent), and a single "
        "convection coefficient over the whole face.",
    )
    limitations = (
        "No radiation is solved. The cold-face exchange may be substantial; a Stefan-Boltzmann screening bound "
        "does not replace a radiative boundary model, emissivity and surrounding temperature data.",
        "No contact resistance, no layered wall, no transient: the answer is the steady state of one homogeneous "
        "slab.",
        "The convection coefficient is an input, not a prediction: this study does not compute h from a flow.",
    )
    references = (
        "Incropera & DeWitt, Fundamentals of Heat and Mass Transfer, ch. 3 (one-dimensional steady conduction, "
        "thermal resistance network).",
        "NIST Reference Tables for selected metals at 295 K: https://www.nist.gov/ncnr/neutron-instruments/sample-environment/sample-mounting/reference-tables (material consistency screen, not a property database).",
    )
    slots = (
        Slot(
            "thickness",
            "wall thickness",
            unit="m",
            display_unit="mm",
            keywords=("thickness", "thick", "wall", "espessura", "parede"),
            critical=True,
            bounds=(1e-6, 10.0),
            role="scale",
            question="How thick is the wall?",
        ),
        Slot(
            "conductivity",
            "thermal conductivity",
            unit="W/(m*K)",
            keywords=("conductivity", "k", "w/mk", "condutividade", "térmica", "termica"),
            critical=True,
            bounds=(1e-3, 1e4),
            role="material",
            question="What is the thermal conductivity of the wall?",
        ),
        Slot(
            "hot_side",
            "hot-face temperature",
            unit="K",
            display_unit="degC",
            keywords=(
                "hot",
                "inside",
                "inner",
                "temperature",
                "°c",
                "celsius",
                "source",
                "quente",
                "interna",
                "interno",
                "fonte",
            ),
            critical=True,
            bounds=(1.0, 5000.0),
            role="load",
            question="What is the temperature of the hot face?",
        ),
        Slot(
            "ambient",
            "ambient temperature",
            unit="K",
            display_unit="degC",
            keywords=(
                "ambient",
                "air",
                "environment",
                "surroundings",
                "ambiente",
                "ar",
                "externa",
                "externo",
            ),
            default=293.15,
            default_source="20 °C, the usual laboratory ambient; change it if the air is different",
            bounds=(1.0, 2000.0),
            role="environment",
            question="What is the ambient temperature?",
        ),
        Slot(
            "h_conv",
            "convection coefficient",
            unit="W/(m2*K)",
            keywords=(
                "convection",
                "film",
                "h",
                "w/m2k",
                "convecção",
                "conveccao",
                "película",
                "pelicula",
            ),
            critical=True,
            bounds=(0.1, 1e5),
            role="environment",
            question="What is the convection coefficient on the cold face?",
        ),
        Slot(
            "emissivity",
            "cold-face emissivity for omitted-radiation screening",
            unit="",
            keywords=("emissivity", "emissividade"),
            bounds=(0.0, 1.0),
            role="environment",
            question="What is the cold-face emissivity? Used only to screen omitted radiation.",
        ),
        Slot(
            "width",
            "wall width",
            unit="m",
            display_unit="mm",
            keywords=("width", "wide", "largura"),
            default=0.04,
            default_source="40 mm, the width of the two-dimensional model; the closed form does not "
            "depend on it",
            bounds=(1e-4, 10.0),
            role="scale",
            question="How wide is the wall?",
        ),
    )
    hints = (
        (
            "thickness",
            r"(?i)\b(?P<v>\d+(?:[.,]\d+)?)\s*(?P<u>mm|cm|m|in)\s+(?:thick|thickness|wall)\b",
        ),
        # português: "12 mm de espessura", "espessura de 12 mm", "parede de 12 mm"
        (
            "thickness",
            r"(?i)\b(?P<v>\d+(?:[.,]\d+)?)\s*(?P<u>mm|cm|m)\s*(?:de\s+)?(?:espessura|parede)\b",
        ),
        ("thickness", r"(?i)\bespessura\s*(?:de|:)?\s*(?P<v>\d+(?:[.,]\d+)?)\s*(?P<u>mm|cm|m)\b"),
        ("conductivity", r"(?i)\bk\s*=\s*(?P<v>\d+(?:[.,]\d+)?)\s*(?P<u>w/m\*k|w/mk|w/\(m\*k\))\b"),
        (
            "h_conv",
            r"(?i)\bh\s*=\s*(?P<v>\d+(?:[.,]\d+)?)\s*(?P<u>w/m\^2\*k|w/m2k|w/\(m\^2\*k\))\b",
        ),
        (
            "emissivity",
            r"(?i)\b(?:emissivity|emissividade)\s*(?:=|de|:)?\s*(?P<v>\d+(?:[.,]\d+)?)\b(?P<u>)",
        ),
    )
    validation = ("the solver against the closed form on the same inputs",
                  "the quantity of interest under grid refinement")

    # ------------------------------------------------------------------ labels
    def length_scale(self, contract: StudyContract) -> float:
        """The wall's own thickness: a grid coarser than that cannot show the gradient through it."""
        return numeric(contract.get("thickness"), 0.04)

    # os mesmos rótulos em português, para a tela mostrar o método no idioma do pedido
    def analytic_label_pt(self) -> str:
        return "resistências em série, forma fechada"

    def analytic_method_pt(self) -> str:
        return "condução estacionária unidimensional com a película convectiva em série"

    def numerical_label_pt(self) -> str:
        return "célula finita imersa, bidimensional"

    def numerical_method_pt(self) -> str:
        return "pinneapple_simulation.immersed.solve_heat numa caixa da parede: face quente fixada na temperatura, convecção na face fria, bordas isoladas"

    def analytic_label(self) -> str:
        return "series-resistance closed form"

    def analytic_method(self) -> str:
        return "one-dimensional steady conduction with a convective film resistance in series"

    def numerical_label(self) -> str:
        return "immersed finite cell, two-dimensional"

    def numerical_method(self) -> str:
        return ("pinneapple_simulation.immersed.solve_heat on a box of the wall: the hot face fixed at its "
                "temperature, a convection boundary on the cold face, the edges insulated")

    #: What the field rung costs, in the family's own units: how many walls are solved, how finely, and the budget
    #: every candidate gets. The defaults are what a study run uses; a caller (or a test) can shrink them with the
    #: ``field_*`` keys of ``evaluate(options=...)``, which is how the test suite stays fast without a different code
    #: path for the test.
    FIELD_BUDGET: dict[str, Any] = {
        "designs": 40,          # wall thicknesses solved, 0.4x to 1.6x the requested one
        "points": 24,           # points across each thickness, in the normalised coordinate
        "cells": 16,            # cells across each wall
        "steps": 150,           # optimiser steps per iterative candidate (the equal budget)
        "seeds": 2,
        "methods": ("ridge", "mlp", "fno", "pinn"),
        "tolerance": None,          # None: the family's own tolerance
        "residual_tolerance": 0.1,
        "residual_floor_factor": 2.0,
    }

    def field_budget(self) -> dict[str, Any]:
        """A copy of :data:`FIELD_BUDGET` -- a `None` tolerance means the family's own."""
        return dict(self.FIELD_BUDGET)

    # ------------------------------------------------------------------ the rungs
    def evaluate(
        self,
        rung: str,
        contract: StudyContract,
        *,
        workdir: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> Measurement:
        options = options or {}
        thickness = numeric(contract.get("thickness"))
        conductivity = numeric(contract.get("conductivity"))
        hot_side = numeric(contract.get("hot_side"))
        ambient = numeric(contract.get("ambient"), 293.15)
        h_conv = numeric(contract.get("h_conv"))
        width = numeric(contract.get("width"), 0.04)
        closed = closed_form(thickness, conductivity, hot_side, ambient, h_conv)
        if rung == ANALYTIC:
            result = Measurement(
                rung=ANALYTIC,
                outputs=closed,
                units=self._wall_units(),
                checks=[
                    check(
                        "analytic wall temperature drop reported",
                        True,
                        value=closed["wall_temperature_drop"],
                        limit="K",
                    ),
                    check(
                        "analytic heat flux reported", True, value=closed["heat_flux"], limit="W/m2"
                    ),
                ],
            )
        elif rung == NUMERICAL:
            spacing = float(options.get("h") or self.spacing(contract, NUMERICAL))
            result = self._immersed(
                rung, thickness, conductivity, hot_side, ambient, h_conv, width, spacing
            )
        elif rung == CONVERGENCE:
            result = self._convergence(
                thickness,
                conductivity,
                hot_side,
                ambient,
                h_conv,
                width,
                float(options.get("h") or self.spacing(contract, CONVERGENCE)),
            )
        elif rung == SURROGATE:
            result = self._surrogate(
                contract, thickness, conductivity, hot_side, ambient, h_conv, width, options
            )
        else:
            raise ValueError(f"unknown rung {rung!r}")
        # Attach model adequacy checks even when only a single rung was requested.
        result.checks.extend(self._model_checks(contract, conductivity, closed, ambient))
        return result

    @staticmethod
    def _wall_units():
        return {
            "cold_face_temperature": "K",
            "heat_flux": "W/m2",
            "wall_temperature_drop": "K",
            "film_temperature_drop": "K",
            "thermal_resistance": "m2*K/W",
        }

    @staticmethod
    def _model_checks(contract, conductivity, closed, ambient):
        import re

        checks = []
        steel = bool(re.search(r"(?i)\b(?:steel|aço|aco)\b", contract.provenance.text))
        if steel and conductivity >= 100:
            checks.append(
                check(
                    "material conductivity consistency requires review",
                    False,
                    value=conductivity,
                    limit="confirm steel grade and conductivity at working temperature",
                    detail="The stated conductivity is unusually high for common steels. NIST selected-metal reference "
                    "values at 295 K include stainless steel 304 about 15 and aluminium about 235 W/m K; "
                    "this is a review screen, not a universal steel property limit. The supplied value was not replaced.",
                )
            )
        emissivity = numeric(contract.get("emissivity"))
        supplied = np.isfinite(emissivity)
        epsilon = emissivity if supplied else 1.0
        q_rad_bound = (
            epsilon * STEFAN_BOLTZMANN * abs(closed["cold_face_temperature"] ** 4 - ambient**4)
        )
        ratio = q_rad_bound / max(abs(closed["heat_flux"]), 1e-12)
        checks.append(
            check(
                "omitted radiation significance screen",
                ratio <= 0.05,
                value=ratio,
                limit=0.05,
                detail=f"Radiation is NOT solved. Estimated cold-face radiation/convection magnitude is {ratio:.2%} "
                f"using {'stated emissivity' if supplied else 'unit-emissivity upper bound'} and ambient as "
                "surroundings temperature. A different radiative environment or substantial ratio requires "
                "emissivity, radiative surroundings and coupled radiation boundary data; not an industrial approval.",
            )
        )
        return checks

    @staticmethod
    def _scaled_error(value, reference, floor=1e-12):
        return abs(value - reference) / max(abs(reference), floor)

    def compare(self, measured):
        """Replace absolute-temperature relative checks with physical drop and flux checks."""
        checks = []
        analytic, numerical = measured.get(ANALYTIC), measured.get(NUMERICAL)
        if analytic is not None and numerical is not None and analytic.ran and numerical.ran:
            for key in ("wall_temperature_drop", "heat_flux"):
                got, ref = numerical.outputs.get(key), analytic.outputs.get(key)
                if got is None or ref is None:
                    checks.append(
                        check(
                            f"{key} against the closed form",
                            False,
                            detail="missing numerical or reference field",
                        )
                    )
                else:
                    err = self._scaled_error(got, ref)
                    checks.append(
                        check(
                            f"{key} against the closed form",
                            err <= self.tolerance,
                            value=err,
                            limit=self.tolerance,
                            detail=f"computed {got:.9g}, reference {ref:.9g}",
                        )
                    )
        convergence = measured.get(CONVERGENCE)
        if convergence is not None and convergence.ran:
            for key in ("wall_temperature_drop", "heat_flux"):
                got, ref = convergence.outputs.get(key), convergence.outputs.get("coarse_" + key)
                if got is None or ref is None:
                    checks.append(
                        check(
                            f"{key}: change under refinement",
                            False,
                            detail="missing physical coarse or fine evidence",
                        )
                    )
                else:
                    err = self._scaled_error(got, ref)
                    checks.append(
                        check(
                            f"{key}: change under refinement",
                            err <= self.convergence_tolerance,
                            value=err,
                            limit=self.convergence_tolerance,
                        )
                    )
        surrogate = measured.get(SURROGATE)
        if surrogate is not None and surrogate.ran:
            err = surrogate.outputs.get("held_out_relative_error")
            if err is not None:
                checks.append(
                    check(
                        "the surrogate on designs held out of its fit",
                        err <= self.tolerance,
                        value=err,
                        limit=self.tolerance,
                    )
                )
        return checks

    def _convergence(
        self,
        thickness: float,
        conductivity: float,
        hot_side: float,
        ambient: float,
        h_conv: float,
        width: float,
        fine_spacing: float,
    ) -> Measurement:
        """The same solve twice: the coarse spacing and the fine one, so the change is measured, not assumed."""
        coarse_spacing = 2.0 * fine_spacing
        coarse = self._immersed(
            CONVERGENCE, thickness, conductivity, hot_side, ambient, h_conv, width, coarse_spacing
        )
        fine = self._immersed(
            CONVERGENCE, thickness, conductivity, hot_side, ambient, h_conv, width, fine_spacing
        )
        coarse_value = coarse.outputs["cold_face_temperature"]
        fine_value = fine.outputs["cold_face_temperature"]
        return Measurement(
            rung=CONVERGENCE,
            outputs={
                **fine.outputs,
                "coarse_cold_face_temperature": coarse_value,
                "coarse_wall_temperature_drop": coarse.outputs["wall_temperature_drop"],
                "coarse_heat_flux": coarse.outputs["heat_flux"],
                "grid_spacing": fine_spacing,
                "coarse_grid_spacing": coarse_spacing,
            },
            units={
                **fine.units,
                "coarse_cold_face_temperature": "K",
                "coarse_wall_temperature_drop": "K",
                "coarse_heat_flux": "W/m2",
                "coarse_grid_spacing": "m",
            },
            checks=coarse.checks + fine.checks,
            wall_s=coarse.wall_s + fine.wall_s,
            notes=[
                f"coarse {coarse_spacing * 1e3:.2f} mm and fine {fine_spacing * 1e3:.2f} mm; "
                f"{coarse_value:.6g} K then {fine_value:.6g} K"
            ],
        )

    def _solve(self, thickness: float, conductivity: float, hot_side: float, ambient: float, h_conv: float,
               width: float, spacing: float):
        """The immersed solve of the wall, once, returned with the time it took -- probed by both surrogate rungs."""
        from pinneapple_simulation.immersed import (
            Convection,
            Dirichlet,
            Discretization,
            box,
            solve_heat,
        )

        geometry = box((0.0, 0.0), (thickness, width))
        discretization = Discretization(geometry, spacing)
        hot = lambda P: np.abs(P[:, 0]) < 1e-12                                  # noqa: E731 - face selector
        cold = lambda P: np.abs(P[:, 0] - thickness) < 1e-12                     # noqa: E731 - face selector
        solution, seconds = self.timed(lambda: solve_heat(
            discretization, conductivity=conductivity, source=0.0,
            bcs=[Dirichlet(hot_side, where=hot), Convection(h_conv, ambient, where=cold)]))
        return solution, seconds, discretization

    def _immersed(
        self,
        rung: str,
        thickness: float,
        conductivity: float,
        hot_side: float,
        ambient: float,
        h_conv: float,
        width: float,
        spacing: float,
    ) -> Measurement:
        solution, seconds, discretization = self._solve(
            thickness, conductivity, hot_side, ambient, h_conv, width, spacing
        )

        pts = np.array([[0.0, width / 2], [thickness, width / 2]])
        hot_measured, cold_face = map(float, solution(pts))
        ref = closed_form(thickness, conductivity, hot_side, ambient, h_conv)
        gradient = np.asarray(
            solution.gradient(np.array([[thickness * f, width / 2] for f in (0.2, 0.5, 0.8)]))
        )
        fluxes = -conductivity * gradient[:, 0]
        q_cond = float(np.mean(fluxes))
        q_conv = h_conv * (cold_face - ambient)
        drop = hot_measured - cold_face
        finite = bool(np.isfinite([hot_measured, cold_face, q_cond, q_conv, drop, *fluxes]).all())
        balance = solution.balance or {}
        energy = balance.get("imbalance")
        checks = [
            check("the solution is finite", finite, limit="finite"),
            check(
                "energy balance of the discrete system",
                energy is not None and float(energy) <= 1e-8,
                value=energy,
                limit=1e-8,
            ),
            check("wall temperature drop computed", finite, value=drop, limit="K"),
            check("conductive heat flux computed", finite, value=q_cond, limit="W/m2"),
            check("convective heat flux computed", finite, value=q_conv, limit="W/m2"),
        ]
        for name, value, expected in (
            (
                "wall temperature drop against the analytical reference",
                drop,
                ref["wall_temperature_drop"],
            ),
            ("conductive heat flux against the analytical reference", q_cond, ref["heat_flux"]),
            ("convective heat flux against the analytical reference", q_conv, ref["heat_flux"]),
            (
                "conductive and convective flux balance against the reference flux",
                q_cond - q_conv,
                0.0,
            ),
        ):
            scale = max(
                abs(ref["heat_flux"] if "flux" in name else ref["wall_temperature_drop"]), 1e-12
            )
            err = abs(value - expected) / scale
            checks.append(
                check(
                    name,
                    finite and err <= self.tolerance,
                    value=err,
                    limit=self.tolerance,
                    detail=f"measured {value:.9g}, expected {expected:.9g}, physical scale {scale:.9g}",
                )
            )
        hot_error = abs(hot_measured - hot_side) / max(abs(ref["wall_temperature_drop"]), 1e-12)
        checks.append(
            check(
                "hot Dirichlet temperature against the wall drop",
                hot_error <= self.tolerance,
                value=hot_error,
                limit=self.tolerance,
            )
        )
        return Measurement(
            rung=rung,
            outputs={
                "cold_face_temperature": cold_face,
                "hot_face_temperature": hot_measured,
                "wall_temperature_drop": drop,
                "heat_flux": q_cond,
                "conductive_heat_flux": q_cond,
                "convective_heat_flux": q_conv,
                "grid_spacing": spacing,
            },
            units={
                **self._wall_units(),
                "hot_face_temperature": "K",
                "conductive_heat_flux": "W/m2",
                "convective_heat_flux": "W/m2",
                "grid_spacing": "m",
            },
            checks=checks,
            wall_s=seconds,
            notes=[
                f"background grid {spacing * 1e3:.2f} mm, {discretization.n_dofs} DOFs; "
                f"through-wall drop={drop:.6g} K, conductive flux={q_cond:.6g} W/m2, convective flux={q_conv:.6g} W/m2"
            ],
        )

    def _surrogate(
        self,
        contract: StudyContract,
        thickness: float,
        conductivity: float,
        hot_side: float,
        ambient: float,
        h_conv: float,
        width: float,
        options: dict[str, Any] | None = None,
    ) -> Measurement:
        """The surrogate rung, in one of the two kinds the contract names.

        ``response_surface`` (the default) fits a regression to one swept input. ``field`` trains a model of the
        wall's own temperature profile, which is what "Physics AI" means in this product; see
        :meth:`_surrogate_field`.
        """
        options = options or {}
        if contract.surrogate_kind == SURROGATE_FIELD:
            return self._surrogate_field(
                contract, thickness, conductivity, hot_side, ambient, h_conv, width, options
            )

        import torch

        from pinneapple_design.surrogate_inverse.core import fit_surrogate

        n = 24
        rng = np.random.default_rng(contract.provenance.seed)
        low, high = 0.4 * thickness, 1.6 * thickness
        design = np.sort(rng.uniform(low, high, size=n))
        values = []
        for one in design:
            measurement = self._immersed(
                NUMERICAL,
                float(one),
                conductivity,
                hot_side,
                ambient,
                h_conv,
                width,
                self.spacing(contract, NUMERICAL) * 2.0,
            )
            if not measurement.passed:
                raise ValueError(
                    "surrogate training refused a nonconservative or inaccurate wall label"
                )
            values.append(measurement.outputs["wall_temperature_drop"])
        y = np.asarray(values)
        x = design.reshape(-1, 1)
        fit = fit_surrogate(
            torch.tensor(x, dtype=torch.float64),
            torch.tensor(y.reshape(-1, 1), dtype=torch.float64),
            bounds=[(float(low), float(high))],
            epochs=400,
            val_fraction=0.25,
            seed=contract.provenance.seed,
        )
        return Measurement(
            rung=SURROGATE,
            outputs={"held_out_relative_error": float(fit.val_mean_rel_err), "n_designs": float(n)},
            units={"held_out_relative_error": "1"},
            checks=[
                check(
                    "the surrogate was fitted and scored on held-out designs",
                    fit.n_val > 0,
                    value=fit.n_val,
                    limit=">= 1",
                )
            ],
            notes=[
                f"the wall thickness swept over {low * 1e3:.1f} to {high * 1e3:.1f} mm, {n} solver runs at the "
                f"coarse spacing; mean relative wall-drop error on the {fit.n_val} held-out designs "
                f"{fit.val_mean_rel_err:.3%} (p95 {fit.val_p95_rel_err:.3%})"
            ],
        )

    # ------------------------------------------------------------------ the field surrogate (physics_ai, kind=field)
    def _surrogate_field(self, contract: StudyContract, thickness: float, conductivity: float, hot_side: float,
                         ambient: float, h_conv: float, width: float, options: dict[str, Any]) -> Measurement:
        """A field model of the wall: the temperature drop through the thickness, one profile per design.

        The swept design is the wall thickness, as in the cheap rung, and the solver is the same immersed rung, so
        the model is scored against the code it replaces. The field it learns is the **temperature drop from the hot
        face**, ``T_hot - T``, on the normalised thickness ``xi = x / L``: with the hot face at a fixed temperature
        the absolute field is 573 K everywhere to four digits, and a relative error of the absolute field measures
        the offset, not the solution. The drop is what carries the gradient, it is zero at the hot face by
        definition, and its slope at the cold face is the flux that leaves through the film -- which is the family's
        own physics check (see :meth:`_wall_balance`).

        The comparison is the library's: every candidate is trained at the same budget on the same split
        (:func:`pinneapple_intent.field.compare`), scored on designs held out of its fit, and put through the
        residual, boundary and balance checks. The cheap rung is fitted on the same training designs and scored on
        the same held-out ones, so the table says what the field model is worth for the question this study asks.
        """
        from ..field import FieldSweep, compare

        budget = self.field_budget()
        budget.update({key[len("field_"):]: value for key, value in options.items()
                       if key.startswith("field_") and key[len("field_"):] in self.FIELD_BUDGET})
        tolerance = float(budget["tolerance"]) if budget["tolerance"] is not None else float(self.tolerance)
        n_designs = int(budget["designs"])
        n_points = int(budget["points"])
        cells = int(budget["cells"])
        rng = np.random.default_rng(contract.provenance.seed)
        low, high = 0.4 * thickness, 1.6 * thickness
        design = np.sort(rng.uniform(low, high, size=n_designs))
        xi = np.linspace(0.0, 1.0, n_points)
        probe = np.stack([xi[:, None] * design[None, :], np.full((n_points, n_designs), width / 2.0)], axis=-1)
        # probe[i, j] is (x = xi_i * L_j, y = width / 2): one column per design, one row per point across the wall
        fields, solver_s = [], 0.0
        for column in range(n_designs):
            # every wall carries the same number of cells across its own thickness: the field model is asked for the
            # profile in xi, so a grid that resolved the nominal wall and not the thin one would put its own error
            # into the data the model is scored against
            solution, seconds, _ = self._solve(float(design[column]), conductivity, hot_side, ambient, h_conv, width,
                                               float(design[column]) / cells)
            solver_s += seconds
            fields.append(hot_side - np.asarray(solution(probe[:, column]), dtype=float))
        sweep = FieldSweep(
            designs=design.reshape(-1, 1), design_names=["thickness"], values=np.asarray(fields),
            value_name="drop", value_unit="K", coords=xi, coord_name="x", qoi_name=self.qoi,
            qoi_unit=self.qoi_unit, qoi_of=lambda field: hot_side - np.asarray(field)[:, -1],
            governing=("steady conduction through the wall: d/dxi (d drop/dxi) = 0 across the thickness (no source, "
                       "k constant), drop = 0 at the hot face (xi = 0), and the conduction flux at the cold face "
                       "equals the convection flux it leaves with"),
            pde={"type": "poisson_1d", "coords": {"x": "x"}, "coefficients": {"k": 1.0, "f": 0.0}},
            equation="conduction", boundary={"region": "x_low", "value": 0.0},
            source=(f"pinneapple_simulation.immersed.solve_heat on {n_designs} wall thicknesses, {cells} cells "
                    f"across each, probed along the mid-width line at {n_points} points"),
            citation="Incropera & DeWitt, Fundamentals of Heat and Mass Transfer, ch. 3")

        def balance(predicted: np.ndarray, reference: np.ndarray, rows: np.ndarray) -> list[dict[str, Any]]:
            return self._wall_balance(predicted, reference, design[rows], conductivity, hot_side, ambient, h_conv,
                                      xi)

        comparison = compare(
            sweep, methods=tuple(budget["methods"]), steps=int(budget["steps"]), seeds=int(budget["seeds"]),
            split_seed=contract.provenance.seed, tolerance=tolerance,
            boundary_tolerance=tolerance, residual_tolerance=float(budget["residual_tolerance"]),
            residual_floor_factor=float(budget["residual_floor_factor"]), extra_checks=balance,
            scalar_baseline=self._response_surface_baseline(low, high, contract),
            scalar_baseline_name="response_surface")
        chosen = comparison.winner_row or self._smallest_error(comparison)
        return self._field_measurement(comparison, chosen, solver_s, n_designs, n_points, cells)

    @staticmethod
    def _response_surface_baseline(low: float, high: float, contract: StudyContract):
        """The cheap rung, fitted on whatever training designs the comparison hands it -- the same ones, so the
        comparison answers a question and not two."""
        def fit(designs: np.ndarray, qoi: np.ndarray, query: np.ndarray) -> np.ndarray:
            import torch

            from pinneapple_design.surrogate_inverse.core import fit_surrogate

            order = np.argsort(designs[:, 0])
            fit_ = fit_surrogate(torch.tensor(designs[order], dtype=torch.float64),
                                 torch.tensor(qoi[order].reshape(-1, 1), dtype=torch.float64),
                                 bounds=[(float(low), float(high))], epochs=400, val_fraction=1.0 / len(order),
                                 seed=contract.provenance.seed)
            with torch.no_grad():
                out = fit_.model(torch.tensor(query, dtype=torch.float32))
            return np.asarray(out, dtype=np.float64).reshape(-1)
        return fit

    @staticmethod
    def _smallest_error(comparison) -> Any:
        """The candidate with the smallest held-out error, when none of them kept the physics."""
        rows = [r for r in comparison.rows[1:] if r.rel_l2 is not None]
        return min(rows, key=lambda r: float(r.rel_l2)) if rows else None

    def _wall_balance(
        self,
        predicted: np.ndarray,
        reference: np.ndarray,
        thickness: np.ndarray,
        conductivity: float,
        hot_side: float,
        ambient: float,
        h_conv: float,
        xi: np.ndarray,
    ) -> list[dict[str, Any]]:
        """The series-resistance relation applied to a predicted profile, one design at a time.

        Fourier in the wall says ``k d(drop)/dx`` at the cold face leaves as ``h (T_cold - T_ambient)``; writing it in
        the normalised thickness, ``(k/L) d(drop)/dxi = h (T_hot - T_ambient - drop(1))``. The wall is a thousand
        times more conductive than the film it faces, so the left side is ``k/L`` large: this check reads the slope,
        which no L2 error over a 573 K field can see.
        """
        predicted = np.asarray(predicted, dtype=np.float64)
        slope = (3.0 * predicted[:, -1] - 4.0 * predicted[:, -2] + predicted[:, -3]) / (
            2.0 * (xi[-1] - xi[-2])
        )
        length = np.asarray(thickness, dtype=np.float64).reshape(-1)
        flux_conduction = conductivity / length * slope
        flux_convection = h_conv * (hot_side - ambient - predicted[:, -1])
        exact = (hot_side - ambient) / (length / conductivity + 1.0 / h_conv)
        worst = float(
            np.max(np.abs(flux_conduction - flux_convection) / np.maximum(np.abs(exact), 1e-12))
        )
        return [
            {
                "name": "the wall balances conduction and convection at the cold face",
                "value": worst,
                "limit": self.tolerance,
                "detail": f"worst |q''_conduction - q''_convection| / q'' over the {len(predicted)} designs; "
                f"q'' = {float(np.mean(exact)):.6g} W/m2",
            }
        ]

    def _field_measurement(self, comparison, chosen, solver_s: float, n_designs: int, n_points: int,
                           cells: int) -> Measurement:
        """Turn the comparison into the rung's numbers and checklines, so the decision follows from them."""

        gates = dict(chosen.gates) if chosen is not None else {}
        accuracy = gates.get("accuracy", {})
        residual = gates.get("residual", {})
        boundary = gates.get("boundary", {})
        balance = next((g for name, g in gates.items() if "balances conduction" in name), {})
        label = (chosen.title or chosen.method) if chosen is not None else "no candidate"
        checks = [
            check("the field model was selected by the stated rule", bool(comparison.winner),
                  value=(chosen.method if chosen is not None else None),
                  limit=comparison.winner or "none eligible",
                  detail=("the lowest held-out error among the candidates that passed every physics gate"
                          if comparison.winner else
                          "no candidate passed every physics gate: the numbers below are the best of them, and they "
                          "are why this study is not approved")),
            check("the field model on designs held out of its fit",
                  accuracy.get("passed") is True, value=accuracy.get("value"), limit=accuracy.get("limit"),
                  detail=f"{label}: {accuracy.get('detail', '')}"),
            check("the steady-conduction residual of the field model",
                  residual.get("passed") is True, value=residual.get("value"), limit=residual.get("limit"),
                  detail=f"{label}: {residual.get('detail', '')}"),
            check("the hot face of the field model", boundary.get("passed") is True,
                  value=boundary.get("value"), limit=boundary.get("limit"),
                  detail=f"{label}: {boundary.get('detail', '')}"),
            check("the wall balances conduction and convection at the cold face",
                  balance.get("passed") is True, value=balance.get("value"), limit=balance.get("limit"),
                  detail=f"{label}: {balance.get('detail', '')}"),
        ]
        baseline = comparison.row("response_surface")
        outputs: dict[str, float] = {"n_designs": float(n_designs), "n_held_out": float(comparison.held_out),
                                     "n_points": float(n_points), "cells_through_wall": float(cells),
                                     "optimiser_steps": float(comparison.steps), "seeds": float(comparison.seeds)}
        if accuracy.get("value") is not None:
            outputs["held_out_relative_l2"] = float(accuracy["value"])
        if residual.get("value") is not None:
            outputs["residual"] = float(residual["value"])
        if boundary.get("value") is not None:
            outputs["boundary"] = float(boundary["value"])
        if balance.get("value") is not None:
            outputs["energy_balance"] = float(balance["value"])
        reference_gates = comparison.rows[0].gates if comparison.rows else {}
        floor = (reference_gates.get("residual") or {}).get("value")
        if floor is not None:
            outputs["residual_floor"] = float(floor)
        if chosen is not None and chosen.qoi_error is not None:
            outputs["held_out_qoi_error"] = float(chosen.qoi_error)
        if baseline is not None and baseline.qoi_error is not None:
            outputs["response_surface_qoi_error"] = float(baseline.qoi_error)
        # the times are not among the outputs: a replay compares every output number, and a wall clock is not a
        # measurement of the physics
        units = {"n_designs": "1", "n_held_out": "1", "n_points": "1", "cells_through_wall": "1",
                 "optimiser_steps": "1", "seeds": "1", "held_out_relative_l2": "1", "residual": "1",
                 "residual_floor": "1", "boundary": "1", "energy_balance": "1", "held_out_qoi_error": "1",
                 "response_surface_qoi_error": "1"}
        notes = [
            f"{n_designs} walls solved ({cells} cells across each) in {solver_s:.2f} s, {n_points} points across the "
            f"thickness at mid-width; {comparison.held_out} designs held out of the fit, "
            f"{comparison.arena_wall_s:.2f} s of equal-budget training",
            comparison.rule,
            *comparison.notes,
        ]
        if chosen is not None:
            notes.append(f"selected: {label} -- held-out relative L2 {accuracy.get('value', float('nan')):.3g} on "
                         f"the temperature drop, and {chosen.title or chosen.method} at "
                         f"{chosen.train_s or float('nan'):.2f} s of training")
        notes += [f"{row.method}: " + (f"L2 {row.rel_l2:.3g}" if row.rel_l2 is not None else "no field error")
                  + (f", gates failed: {', '.join(row.failed_gates)}" if row.failed_gates else ", gates passed")
                  for row in comparison.rows[1:] if row.rel_l2 is not None or row.gates]
        return Measurement(rung=SURROGATE, outputs=outputs, units=units, checks=checks, notes=notes,
                           table=comparison.table(),
                           table_caption="The equal-budget table: every field candidate on the same split, the same "
                                         "optimiser budget and the same seeds",
                           wall_s=solver_s + comparison.arena_wall_s)


WALL = HeatWall()

__all__ = ["HeatWall", "WALL", "closed_form"]
