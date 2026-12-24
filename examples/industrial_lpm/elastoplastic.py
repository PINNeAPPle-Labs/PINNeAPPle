"""Native CCX controlled elastoplastic coupon final-state LPM campaign.

No contact impact, fracture or crashworthiness claim. Targets are the final
freely unloaded axial displacement and equivalent plastic strain at FRD nodes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pinneapple as pp

from .structural import _new_run, _store, _surface_cloud

CASE_NAME = "elastoplastic_coupon"
CASE_NAMES = (CASE_NAME,)


def make(case_name: str, native_dir: Path):
    """Factory compatible with the common native industrial LPM runner."""
    if case_name != CASE_NAME:
        raise ValueError("unknown elastoplastic coupon case")
    problem = pp.lpm.problem(
        CASE_NAME, dim=3, title="Controlled implicit dynamic elastoplastic coupon, final free unloaded state",
        domain="civilian material characterization",
        geometry_params={"length": (.045, .055), "width": (.009, .011), "depth": (.009, .011)},
        operating_params={"young_modulus": (1.8e9, 2.2e9), "yield_stress": (9e6, 11e6),
                          "hardening_modulus": (80e6, 120e6), "peak_compression": (.014, .016)},
        fields={"ux": "m", "equivalent_plastic_strain": "1"},
        field_scale=(5e-4, .01), characteristic_length_m=.05, tolerance=.15,
        tolerance_note="Exploratory final-state per-field agreement, not material qualification.",
        reference={"name": "CalculiX native implicit nonlinear elastoplastic coupon", "implements": "solver",
                   "provenance": "Fresh checked run_elastoplastic_coupon calls; aligned FRD node ids and fields at the actual zero-load terminal state; independent work screen required; no external dataset.",
                   "licence": "Apache-2.0", "citation": "https://www.dhondt.de/ccx_2.20.pdf",
                   "assumptions": ("Synthetic bilinear isotropic hardening, density 1200 kg/m3 and Poisson ratio .3",
                                   "Slow .01 s displacement compression and .01 s free force-unloading; fixed 4x1x1 C3D8 mesh",
                                   "No contact, impact, damage, fracture, measured material or full vehicle validation")},
        equations=("rho u_tt = div(sigma); native implicit dynamics with J2 isotropic hardening",
                   "final equivalent plastic strain >= 0; time history retained but not a query coordinate"),
    )

    def simulate(spec):
        from pinneapple_simulation.external_solvers.calculix.elastoplastic_coupon import (
            ElastoplasticCoupon,
            run_elastoplastic_coupon,
        )
        problem.validate_parameters(spec)
        out = _new_run(Path(native_dir), spec)
        config = ElastoplasticCoupon(**spec.geometry, **spec.operating)
        run = run_elastoplastic_coupon(config, out/"ccx")
        if run.metrics["numerical_screen"] != "pass":
            raise ValueError("Native elastoplastic coupon did not pass its scoped numerical screen")
        native = run.native
        points, normals = _surface_cloud(native)
        target = np.column_stack((run.displacement_m[-1, :, 0], run.equivalent_plastic_strain[-1, :, 0]))
        if np.any(target[:, 1] < 0) or not np.isfinite(target).all():
            raise ValueError("Invalid native final-state fields")
        _store(out, spec, native, points, normals, native.frd.coordinates, native.frd.node_ids,
               target, problem.field_names, "slow controlled compression and free force unloading; not crash",
               run.metrics, snapshot_time_s=float(run.time_s[-1]))
        return pp.lpm.case(spec, points=points, normals=normals,
                           query=native.frd.coordinates, target=target)

    return problem, simulate


