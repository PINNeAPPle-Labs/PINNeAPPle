"""Reproduce configurable native DOLFINx benchmarks; no generated training labels."""
from __future__ import annotations

import json

import numpy as np

from pinneapple_simulation.external_solvers.fenics import (
    AffineConductivity,
    FenicsBoxMesh,
    FenicsElasticBoundary,
    FenicsElasticityProblem,
    FenicsLinearOptions,
    FenicsScalarBoundary,
    FenicsScalarProblem,
    FenicsTimeGrid,
    PolynomialTerm,
    ScalarPolynomial,
    solve_native,
)


def poly(*terms):
    return ScalarPolynomial(tuple(PolynomialTerm(*term) for term in terms))


def main():
    metrics = {}
    walls = tuple(FenicsScalarBoundary(side, "dirichlet", 0) for side in ("x-", "x+", "y-", "y+"))
    source = poly((2., (1, 0)), (-2., (2, 0)), (2., (0, 1)), (-2., (0, 2)))
    errors = []
    for n in (8, 16, 32):
        result = solve_native(FenicsScalarProblem(FenicsBoxMesh(subdivisions=(n, n)), walls, source=source))
        x, y = result.coordinates[result.connectivity].mean(axis=1).T
        value = result.values[0, result.connectivity, 0].mean(axis=1)
        errors.append({"n": n, "cells": len(result.connectivity),
                       "centroid_rmse": float(np.sqrt(np.mean((value-x*(1-x)*y*(1-y))**2)))})
    metrics["poisson_mesh_refinement"] = errors

    robin = FenicsScalarProblem(
        FenicsBoxMesh(subdivisions=(7, 4)),
        (FenicsScalarBoundary("x-", "dirichlet", 1.),
         FenicsScalarBoundary("x+", "robin", 3., transfer=2)),
        conductivity=AffineConductivity(1., (1., 0.)), source=-1.,
        options=FenicsLinearOptions(method="gmres", include_cell_fields=True),
        field_name="T", field_units="K", flux_units="W/m^2",
    )
    result = solve_native(robin)
    error = np.max(np.abs(result.values[0, :, 0] - (1+result.coordinates[:, 0])))
    flux_error = np.max(np.abs(result.cell_values[0, :, 0] + 1+result.cell_coordinates[:, 0]))
    metrics["affine_k_robin"] = {"max_abs_error_K": float(error),
                                 "max_abs_flux_error": float(flux_error),
                                 "ksp_iterations": result.diagnostics[0]["iterations"]}

    transient = FenicsScalarProblem(
        FenicsBoxMesh(subdivisions=(4, 3)),
        (FenicsScalarBoundary("x-", "dirichlet", poly((1., (0, 0), 1))),
         FenicsScalarBoundary("x+", "dirichlet", poly((2., (0, 0), 1)))),
        source=poly((2., (0, 0)), (2., (1, 0))), capacity=2,
        time=FenicsTimeGrid(.05, 10), field_name="T", field_units="K",
    )
    result = solve_native(transient)
    analytic = result.times[:, None]*(1+result.coordinates[:, 0])
    metrics["transient"] = {"frames": len(result.times),
                            "max_abs_error_K": float(np.max(np.abs(result.values[:, :, 0]-analytic)))}

    E, nu, traction = 1000., .3, 20.
    solid = FenicsElasticityProblem(
        FenicsBoxMesh(((0, 1),)*3, (3,)*3),
        (FenicsElasticBoundary("x-", "displacement", (
            0., poly((-nu*traction/E, (0, 1, 0))), poly((-nu*traction/E, (0, 0, 1))))),
         FenicsElasticBoundary("x+", "traction", (traction, 0., 0.))),
        E, nu, mode="solid_3d", options=FenicsLinearOptions(include_cell_fields=True),
    )
    result = solve_native(solid)
    expected = result.coordinates*np.array([traction/E, -nu*traction/E, -nu*traction/E])
    metrics["solid_3d"] = {"max_abs_displacement_error_m": float(np.max(np.abs(result.values[0]-expected))),
                           "max_abs_axial_stress_error_Pa": float(np.max(np.abs(result.cell_values[0, :, 0]-traction))),
                           "native_cells": len(result.connectivity)}
    metrics["native_runtime"] = {k: result.provenance[k] for k in ("backend", "dolfinx_version", "petsc_version")}
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
