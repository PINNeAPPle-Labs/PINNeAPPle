"""Slender rectangular cantilever under a total transverse end load.

Analytical Euler-Bernoulli beam theory and cubic Hermite beam elements use
actual section width, depth and Young's modulus, without imposing plane strain.
Nominal section stress is not a three-dimensional clamp or contact stress.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pinneapple_design.intent.spec import Slot

from ..contract import StudyContract
from ..family import (
    ANALYTIC,
    CONVERGENCE,
    NUMERICAL,
    SURROGATE,
    Measurement,
    StudyFamily,
    check,
    numeric,
    relative_error,
)


def closed_form(
    length: float, height: float, depth: float, youngs_modulus: float, poisson: float, load: float
) -> dict[str, float]:
    """Closed-form slender rectangular beam: free lateral contraction, actual section inertia."""
    if not all(np.isfinite(v) for v in (length, height, depth, youngs_modulus, poisson, load)):
        raise ValueError("finite beam inputs required")
    if min(length, height, depth, youngs_modulus, load) <= 0 or not -1 < poisson < 0.5:
        raise ValueError(
            "positive beam dimensions, modulus and force; physically valid Poisson ratio required"
        )
    inertia = depth * height**3 / 12
    bending = load * length * (height / 2) / inertia
    shear = 1.5 * load / (depth * height)
    deflection = load * length**3 / (3 * youngs_modulus * inertia)
    return {
        "tip_deflection": float(deflection),
        "max_bending_stress": float(bending),
        "max_section_shear_stress": float(shear),
        "max_nominal_equivalent_stress": float(max(bending, np.sqrt(3) * shear)),
        "section_inertia": float(inertia),
        "section_width": float(depth),
        "slenderness": float(length / max(height, depth)),
        "relative_tip_deflection": float(deflection / length),
    }


class CantileverBeam(StudyFamily):
    name = "cantilever_beam"
    title = "Tip deflection of a cantilever beam under an end load"
    domain = "solid mechanics"
    objective = "how far the end of a cantilever moves under a load"
    qoi = "tip_deflection"
    qoi_unit = "m"
    qoi_label = "tip deflection"
    keywords = {"beam": 1.2, "cantilever": 1.4, "deflection": 1.2, "bending": 1.0, "bend": 0.8, "elasticity": 0.8,
                "structural": 0.6, "young": 1.2, "modulus": 1.0, "stress": 0.5, "bracket": 0.8, "load": 0.4,
                "stiffness": 1.0, "arm": 0.6, "strut": 0.8, "section": 0.4,
                # português: a mesma viga em balanço
                "viga": 1.2, "balanço": 1.4, "balanco": 1.4, "console": 1.2, "engastada": 1.2, "flecha": 1.2,
                "deflexão": 1.2, "deflexao": 1.2, "flexão": 1.0, "flexao": 1.0, "elástico": 0.8,
                "elastico": 0.8, "estrutural": 0.6, "módulo": 1.0, "modulo": 1.0, "tensão": 0.5, "tensao": 0.5,
                "suporte": 0.8, "braço": 0.6, "braco": 0.6, "rigidez": 1.0, "seção": 0.4, "secao": 0.4,
                "carga": 0.6}
    equations = (
        "E I d^2 w/dx^2 = M(x)   (Euler-Bernoulli beam, lateral contraction free)",
        "w(0) = 0, w'(0) = 0   (clamped root)",
        "delta = P L^3 / (3 E I),  I = b h^3 / 12   (total tip load, actual section width b)",
        "sigma_max = P L (h/2) / I   (outer fibre, bending only)",
    )
    assumptions = (
        "Small deflection, linear elasticity, and a beam slender enough for Euler-Bernoulli: the closed form has no "
        "shear deformation, which is why the family reports the slenderness L/h next to the answer.",
        "Both rungs model a slender free-sided beam using its actual rectangular section. This is not a 2-D plane-strain continuum.",
        "The root is fully clamped (both displacement components fixed) and the section is rectangular, "
        "homogeneous and isotropic.",
    )
    limitations = (
        "No plasticity, no buckling, no contact and no fatigue: the answer is the elastic response to one load.",
        "A conservative screen requires tip deflection below 5% of the span and span at least ten times both section dimensions.",
        "Reported bending and shear are nominal sectional stresses, not three-dimensional peaks at the clamp, "
        "where a real fillet and a real contact pressure change the number.",
    )
    references = (
        "Timoshenko, Strength of Materials, part I, ch. 5 (cantilever with an end load, and the shear correction "
        "this closed form omits).",
        "Przemieniecki, Theory of Matrix Structural Analysis (Hermite beam stiffness).",
    )
    slots = (
        Slot(
            "length",
            "beam length",
            unit="m",
            display_unit="mm",
            keywords=(
                "length",
                "long",
                "span",
                "comprimento",
                "extensão",
                "extensao",
                "vão",
                "vao",
            ),
            critical=True,
            bounds=(1e-3, 100.0),
            role="scale",
            question="How long is the beam?",
        ),
        Slot(
            "height",
            "section depth in the plane of bending",
            unit="m",
            display_unit="mm",
            keywords=(
                "height",
                "thickness",
                "depth in plane",
                "section",
                "altura",
                "espessura",
                "seção",
                "secao",
            ),
            critical=True,
            bounds=(1e-4, 10.0),
            role="scale",
            question="What is the beam's section depth in the plane of bending?",
        ),
        Slot(
            "depth",
            "out-of-plane depth",
            unit="m",
            display_unit="mm",
            keywords=("width", "wide", "out of plane", "out-of-plane", "largura"),
            critical=True,
            bounds=(1e-3, 100.0),
            role="scale",
            question="What is the out-of-plane section width (perpendicular to the bending plane)?",
        ),
        Slot(
            "youngs_modulus",
            "Young's modulus",
            unit="Pa",
            display_unit="GPa",
            keywords=(
                "young",
                "modulus",
                "gpa",
                "stiffness",
                "módulo",
                "modulo",
                "rigidez",
                "elasticidade",
            ),
            critical=True,
            bounds=(1e5, 1e13),
            role="material",
            question="What is the Young's modulus of the material?",
        ),
        Slot(
            "poisson",
            "Poisson's ratio",
            unit="",
            keywords=("poisson", "ratio", "coeficiente de poisson"),
            default=0.3,
            default_source="0.3, the usual value for steel and aluminium alloys",
            bounds=(-0.99, 0.49),
            role="material",
            question="What is the Poisson's ratio?",
        ),
        Slot(
            "yield_strength",
            "material yield strength",
            unit="Pa",
            display_unit="MPa",
            keywords=(
                "yield strength",
                "yield stress",
                "yield",
                "limite de escoamento",
                "tensão de escoamento",
            ),
            bounds=(1e3, 1e11),
            role="limit",
            question="What is the material yield strength at operating temperature?",
        ),
        Slot(
            "load",
            "tip load",
            unit="N",
            display_unit="kN",
            keywords=("load", "force", "n", "kn", "carga", "força", "forca"),
            critical=True,
            bounds=(1e-6, 1e9),
            role="load",
            question="What load acts at the tip?",
        ),
    )
    hints = (
        ("length", r"(?i)\b(?P<v>\d+(?:[.,]\d+)?)\s*(?P<u>mm|cm|m)\s+(?:long|span|beam)\b"),
        # português: "2 m de comprimento", "comprimento de 2 m", "vão de 2 m"
        (
            "length",
            r"(?i)\b(?P<v>\d+(?:[.,]\d+)?)\s*(?P<u>mm|cm|m)\s*(?:de\s+)?(?:comprimento|v[ãa]o)\b",
        ),
        (
            "length",
            r"(?i)\b(?:comprimento|v[ãa]o)\s*(?:de|:)?\s*(?P<v>\d+(?:[.,]\d+)?)\s*(?P<u>mm|cm|m)\b",
        ),
        (
            "length",
            r"(?i)\b(?:viga|barra|perfil|bra[çc]o)\s+(?:em\s+balan[çc]o\s+)?(?:engastad[ao]\s+)?"
            r"(?:de|com|:)\s*(?P<v>\d+(?:[.,]\d+)?)\s*(?P<u>mm|cm|m)\b",
        ),
        (
            "height",
            r"(?i)\b(?P<v>\d+(?:[.,]\d+)?)\s*(?P<u>mm|cm|m)\s+(?:deep|depth|high|tall|thick)\b",
        ),
        (
            "height",
            r"(?i)\b(?:altura|profundidade)\s*(?:de|:)?\s*(?P<v>\d+(?:[.,]\d+)?)\s*(?P<u>mm|cm|m)\b",
        ),
        (
            "height",
            r"(?i)\b(?P<v>\d+(?:[.,]\d+)?)\s*(?P<u>mm|cm|m)\s*(?:de\s+)?(?:altura|profundidade)\b",
        ),
        ("height", r"(?i)\bse[çc][ãa]o\s*(?:de|:)?\s*(?P<v>\d+(?:[.,]\d+)?)\s*(?P<u>mm|cm|m)\b"),
        ("load", r"(?i)\b(?P<v>\d+(?:[.,]\d+)?)\s*(?P<u>n|kn|mn)\s*(?:of\s+)?(?:load|force)\b"),
        (
            "load",
            r"(?i)\b(?:carga|for[çc]a)\s*(?:de|:)?\s*(?P<v>\d+(?:[.,]\d+)?)\s*(?P<u>n|kn|mn)\b",
        ),
        (
            "load",
            r"(?i)\b(?P<v>\d+(?:[.,]\d+)?)\s*(?P<u>kn|n)\s+(?:na\s+ponta|no\s+extremo|aplicad[ao]s?)\b",
        ),
        ("youngs_modulus", r"(?i)\be\s*=\s*(?P<v>\d+(?:[.,]\d+)?)\s*(?P<u>gpa|mpa|kpa|pa)\b"),
        (
            "depth",
            r"(?i)\b(?P<v>\d+(?:[.,]\d+)?)\s*(?P<u>mm|cm|m)\s*(?:de\s+)?(?:wide|width|largura)\b",
        ),
        (
            "depth",
            r"(?i)\b(?:width|largura|out[- ]of[- ]plane(?: width)?)\s*(?:de|=|:)?\s*(?P<v>\d+(?:[.,]\d+)?)\s*(?P<u>mm|cm|m)\b",
        ),
        (
            "yield_strength",
            r"(?i)\b(?:yield(?: strength| stress)?|limite de escoamento|tens[ãa]o de escoamento)\s*(?:de|=|:)?\s*(?P<v>\d+(?:[.,]\d+)?)\s*(?P<u>gpa|mpa|kpa|pa)\b",
        ),
    )
    # the bending gradient is across the section and the immersed stencil is wider than a beam element's, so the
    # section needs more cells than a heat wall does to show the same convergence
    cells_through_scale = 24
    validation = ("the solver against the closed form on the same inputs",
                  "the quantity of interest under grid refinement",
                  "the slenderness, against the range Euler-Bernoulli applies to")

    # ------------------------------------------------------------------ labels
    def length_scale(self, contract: StudyContract) -> float:
        """The section depth: the bending gradient is across it, so the grid has to resolve it, not the span."""
        return numeric(contract.get("height"), 0.02)

    # os mesmos rótulos em português, para a tela mostrar o método no idioma do pedido
    def analytic_label_pt(self) -> str:
        return "Euler-Bernoulli, forma fechada com seção real"

    def analytic_method_pt(self) -> str:
        return "linha elástica com carga total na ponta, módulo E e inércia retangular b h³/12"

    def numerical_label_pt(self) -> str:
        return "elementos finitos de viga de Hermite"

    def numerical_method_pt(self) -> str:
        return "elementos de viga Hermite com engaste na raiz e força transversal total na ponta; tensões nominais, não locais"

    def analytic_label(self) -> str:
        return "Euler-Bernoulli closed form (actual rectangular section)"

    def analytic_method(self) -> str:
        return "the elastic curve of a free-sided slender cantilever, using E and I=b*h^3/12"

    def numerical_label(self) -> str:
        return "Hermite finite-element beam bending"

    def numerical_method(self) -> str:
        return (
            "native cubic Hermite beam stiffness, clamped root and total transverse tip load; "
            "nominal section stress only"
        )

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
        length = numeric(contract.get("length"))
        height = numeric(contract.get("height"))
        depth_q = contract.values.get("depth")
        if depth_q is None or not depth_q.known or depth_q.provenance == "defaulted":
            raise ValueError(
                "explicit out-of-plane section width is required; legacy default width is not valid"
            )
        depth = numeric(contract.get("depth"))
        yield_strength = numeric(contract.get("yield_strength"))
        youngs = numeric(contract.get("youngs_modulus"))
        poisson = numeric(contract.get("poisson"), 0.3)
        load = numeric(contract.get("load"))

        if rung == ANALYTIC:
            closed = closed_form(length, height, depth, youngs, poisson, load)

            return Measurement(
                rung=ANALYTIC,
                outputs=closed,
                units=self._units(),
                checks=self._applicability(closed, yield_strength),
                notes=[
                    "Nominal section stresses; no local stress concentration or design factor is modeled.",
                    f"section width {depth:.6g} m; I={closed['section_inertia']:.6g} m4; "
                    f"nominal outer-fibre bending stress {closed['max_bending_stress'] / 1e6:.6g} MPa",
                ],
            )

        if rung == NUMERICAL:
            spacing = float(options.get("h") or self.spacing(contract, NUMERICAL))
            return self._immersed(
                rung, length, height, depth, youngs, poisson, load, spacing, yield_strength
            )

        if rung == CONVERGENCE:
            return self._convergence(
                length,
                height,
                depth,
                youngs,
                poisson,
                load,
                float(options.get("h") or self.spacing(contract, CONVERGENCE)),
                yield_strength,
            )

        if rung == SURROGATE:
            return self._surrogate(
                contract, length, height, depth, youngs, poisson, load, yield_strength
            )

        raise ValueError(f"unknown rung {rung!r}")

    @staticmethod
    def _units():
        return {
            "tip_deflection": "m",
            "max_bending_stress": "Pa",
            "max_section_shear_stress": "Pa",
            "max_nominal_equivalent_stress": "Pa",
            "section_inertia": "m4",
            "section_width": "m",
            "slenderness": "1",
            "relative_tip_deflection": "1",
        }

    @staticmethod
    def _applicability(values, yield_strength):
        checks = [
            check(
                "nominal outer-fibre bending stress reported",
                True,
                value=values["max_bending_stress"],
                limit="Pa (nominal only)",
            ),
            check(
                "nominal rectangular section shear stress reported",
                True,
                value=values["max_section_shear_stress"],
                limit="Pa (nominal only)",
            ),
            check(
                "the beam is slender enough for Euler-Bernoulli",
                values["slenderness"] >= 10,
                value=values["slenderness"],
                limit=10,
                detail="L / max(width,height) >= 10; otherwise use an appropriate continuum or shear model.",
            ),
            check(
                "small deflection screen against the linear beam model",
                values["relative_tip_deflection"] <= 0.05,
                value=values["relative_tip_deflection"],
                limit=0.05,
                detail="A research applicability screen, not a design allowable.",
            ),
        ]
        if not np.isfinite(yield_strength):
            checks.append(
                check(
                    "material yield limit supplied",
                    False,
                    value=values["max_nominal_equivalent_stress"],
                    limit="explicit material yield strength (Pa)",
                    detail="Nominal stress is available, but elastic applicability cannot be confirmed without yield data.",
                )
            )
        else:
            checks.append(
                check(
                    "nominal equivalent stress against the supplied yield limit",
                    values["max_nominal_equivalent_stress"] < yield_strength,
                    value=values["max_nominal_equivalent_stress"],
                    limit=yield_strength,
                    detail="Nominal section stress only; no safety factor, fatigue, clamp stress or code compliance inferred.",
                )
            )
        return checks

    def spacing(self, contract, rung):
        length = numeric(contract.get("length"))
        return (
            length / (32 if rung == CONVERGENCE else 16)
            if rung in (NUMERICAL, CONVERGENCE)
            else None
        )

    def _immersed(
        self,
        rung,
        length,
        height,
        depth,
        youngs,
        poisson,
        load,
        spacing,
        yield_strength=float("nan"),
    ):
        """Use the existing Hermite beam stiffness, not plane strain."""
        from pinneapple_simulation.numerical_solvers.beam_fe import beam_matrices

        reference = closed_form(length, height, depth, youngs, poisson, load)
        if reference["slenderness"] < 10 or reference["relative_tip_deflection"] > 0.05:
            raise ValueError(
                "linear slender beam model is outside applicability; a continuum/nonlinear model is needed"
            )
        if (
            np.isfinite(yield_strength)
            and reference["max_nominal_equivalent_stress"] >= yield_strength
        ):
            raise ValueError(
                "nominal yield limit exceeded; linear elastic numerical result would be misleading"
            )
        if not np.isfinite(spacing) or spacing <= 0:
            raise ValueError("positive mesh spacing required")
        n = max(2, min(128, int(np.ceil(length / spacing))))

        def solve():
            K, _, x = beam_matrices(length, youngs * reference["section_inertia"], 1.0, n)
            force = np.zeros(len(K))
            force[-2] = load
            u = np.zeros(len(K))
            u[2:] = np.linalg.solve(K[2:, 2:], force[2:])
            return x, u, K @ u - force

        (x, u, reaction), seconds = self.timed(solve)
        root_force = float(reaction[0])
        root_moment = float(reaction[1])
        stress = abs(root_moment) * (height / 2) / reference["section_inertia"]
        shear = 1.5 * abs(root_force) / (depth * height)
        deflection = float(abs(u[-2]))
        values = {
            **reference,
            "tip_deflection": deflection,
            "relative_tip_deflection": deflection / length,
            "max_bending_stress": stress,
            "max_section_shear_stress": shear,
            "max_nominal_equivalent_stress": max(stress, np.sqrt(3) * shear),
            "grid_spacing": length / n,
            "root_reaction": root_force,
            "root_reaction_moment": root_moment,
        }
        checks = self._applicability(values, yield_strength)
        checks.extend(
            [
                check(
                    "the root reaction balances the applied load",
                    abs(root_force + load) / load <= 1e-6,
                    value=root_force,
                    limit=-load,
                ),
                check(
                    "the root moment balances the applied tip moment",
                    abs(root_moment + load * length) / (load * length) <= 1e-6,
                    value=root_moment,
                    limit=-load * length,
                ),
                check(
                    "nominal bending stress against the analytical section equilibrium",
                    relative_error(stress, reference["max_bending_stress"]) <= self.tolerance,
                    value=relative_error(stress, reference["max_bending_stress"]),
                    limit=self.tolerance,
                ),
            ]
        )
        return Measurement(
            rung=rung,
            outputs=values,
            units={
                **self._units(),
                "grid_spacing": "m",
                "root_reaction": "N",
                "root_reaction_moment": "N*m",
            },
            checks=checks,
            wall_s=seconds,
            notes=[
                f"{n} Hermite beam elements; nominal sectional bending/shear, not 3D local stress"
            ],
        )

    def _convergence(
        self,
        length: float,
        height: float,
        depth: float,
        youngs: float,
        poisson: float,
        load: float,
        fine_spacing: float,
        yield_strength: float,
    ) -> Measurement:
        coarse_spacing = 2.0 * fine_spacing
        coarse = self._immersed(
            CONVERGENCE,
            length,
            height,
            depth,
            youngs,
            poisson,
            load,
            coarse_spacing,
            yield_strength,
        )
        fine = self._immersed(
            CONVERGENCE, length, height, depth, youngs, poisson, load, fine_spacing, yield_strength
        )
        coarse_value = coarse.outputs["tip_deflection"]
        fine_value = fine.outputs["tip_deflection"]
        return Measurement(
            rung=CONVERGENCE,
            outputs={
                **fine.outputs,
                "tip_deflection": fine_value,
                "coarse_tip_deflection": coarse_value,
                "grid_spacing": fine_spacing,
                "coarse_grid_spacing": coarse_spacing,
            },
            units={
                **fine.units,
                "tip_deflection": "m",
                "coarse_tip_deflection": "m",
                "grid_spacing": "m",
                "coarse_grid_spacing": "m",
            },
            checks=coarse.checks + fine.checks,
            wall_s=coarse.wall_s + fine.wall_s,
            notes=[
                f"coarse {coarse_spacing * 1e3:.2f} mm and fine {fine_spacing * 1e3:.2f} mm; "
                f"{coarse_value:.6g} m then {fine_value:.6g} m"
            ],
        )

    def _surrogate(
        self,
        contract: StudyContract,
        length: float,
        height: float,
        depth: float,
        youngs: float,
        poisson: float,
        load: float,
        yield_strength: float,
    ) -> Measurement:
        import torch

        from pinneapple_design.surrogate_inverse.core import fit_surrogate

        n = 24
        rng = np.random.default_rng(contract.provenance.seed)
        low, high = 0.5 * length, 1.5 * length
        design = np.sort(rng.uniform(low, high, size=n))
        values = []
        for one in design:
            measurement = self._immersed(
                NUMERICAL,
                float(one),
                height,
                depth,
                youngs,
                poisson,
                load,
                self.spacing(contract, NUMERICAL) * 2.0,
                yield_strength,
            )
            if not measurement.passed:
                raise ValueError(
                    "surrogate training requires admitted elastic beam labels and explicit yield evidence"
                )
            values.append(measurement.outputs["tip_deflection"])
        fit = fit_surrogate(
            torch.tensor(design.reshape(-1, 1), dtype=torch.float64),
            torch.tensor(np.asarray(values).reshape(-1, 1), dtype=torch.float64),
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
                f"the beam length swept over {low:.3g} to {high:.3g} m, {n} solver runs; mean relative error on "
                f"the {fit.n_val} held-out runs {fit.val_mean_rel_err:.3%} (p95 {fit.val_p95_rel_err:.3%})"
            ],
        )


BEAM = CantileverBeam()

__all__ = ["CantileverBeam", "BEAM", "closed_form"]
